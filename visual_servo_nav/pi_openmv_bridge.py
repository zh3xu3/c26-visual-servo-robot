"""Pi-side bridge between OpenMV dual-mode VCP stream and local HTTP (port 8092).

Exposes endpoints compatible with existing ``serve.py`` plus mode switching:
  GET  /status -> {"mode", "width", "height", "rotation_degrees",
                   "last_frame_age_s", "last_error", "switching"}
  GET  /frame  -> latest JPEG bytes (rotated to match ``rotation_degrees``)
  POST /mode   -> {"mode": "H" | "L"} sends mode byte to OpenMV VCP
"""
import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import struct
import threading
import time

import cv2
import numpy as np

SYNC_MAGIC = b'\xaa\x55'
HEADER_SIZE = 7  # 2B magic + 1B mode + 4B little-endian length
MIN_JPEG_BYTES = 100
MAX_JPEG_BYTES = 350_000
MAX_BUFFER_BYTES = 1_048_576
MODE_SIZES = {'H': (640, 480), 'L': (320, 240)}


def pack_frame(mode, jpeg_bytes):
    """Build a framed packet matching ``openmv_dual_mode_firmware.py``."""
    if mode not in MODE_SIZES:
        raise ValueError('mode must be H or L')
    if not isinstance(jpeg_bytes, (bytes, bytearray)):
        raise ValueError('jpeg_bytes required')
    return SYNC_MAGIC + mode.encode('ascii') + struct.pack('<I', len(jpeg_bytes)) + bytes(jpeg_bytes)


class FrameStreamParser:
    """Incremental parser for OpenMV dual-mode framed JPEG packets."""

    def __init__(self):
        self._buf = bytearray()

    def feed(self, chunk):
        if not chunk:
            return []
        self._buf.extend(chunk)
        if len(self._buf) > MAX_BUFFER_BYTES:
            del self._buf[:-MAX_BUFFER_BYTES // 2]

        frames = []
        while True:
            idx = self._buf.find(SYNC_MAGIC)
            if idx < 0:
                if len(self._buf) > 1:
                    del self._buf[:-1]
                break
            if idx > 0:
                del self._buf[:idx]
            if len(self._buf) < HEADER_SIZE:
                break
            mode_byte = bytes(self._buf[2:3])
            if mode_byte not in (b'H', b'L'):
                del self._buf[:2]
                continue
            length = struct.unpack('<I', self._buf[3:7])[0]
            if not (MIN_JPEG_BYTES <= length <= MAX_JPEG_BYTES):
                del self._buf[:2]
                continue
            total = HEADER_SIZE + length
            if len(self._buf) < total:
                break
            jpeg = bytes(self._buf[HEADER_SIZE:total])
            # Guard against false magic matches inside payload noise.
            if jpeg[:2] != b'\xff\xd8' or jpeg[-2:] != b'\xff\xd9':
                del self._buf[:2]
                continue
            del self._buf[:total]
            mode = mode_byte.decode('ascii')
            w, h = MODE_SIZES[mode]
            frames.append({'mode': mode, 'width': w, 'height': h, 'jpeg': jpeg})
        return frames


def _rotate_jpeg(jpeg_bytes, rotation_degrees):
    if rotation_degrees == 0:
        return jpeg_bytes
    if rotation_degrees != 180:
        raise ValueError('rotation_degrees must be 0 or 180')
    arr = np.frombuffer(jpeg_bytes, np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError('undecodable JPEG from OpenMV')
    rotated = cv2.rotate(bgr, cv2.ROTATE_180)
    ok, encoded = cv2.imencode('.jpg', rotated, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        raise ValueError('failed to re-encode rotated JPEG')
    return encoded.tobytes()


class OpenMVBridgeState:
    """Thread-safe shared state between the serial reader thread and HTTP server.

    Frame identity is generated from the device sequence when the firmware sends
    one, otherwise from a monotonic counter. ``/frame`` reports the identity of
    the exact JPEG it serves so a client can bind metadata to pixels; ``/status``
    reports the same snapshot fields.
    """

    def __init__(self, ser, *, rotation_degrees=180, fixed_vga=False):
        if rotation_degrees not in (0, 180):
            raise ValueError('rotation_degrees must be 0 or 180')
        self._ser = ser
        self._rotation = rotation_degrees
        self._fixed_vga = bool(fixed_vga)
        self._lock = threading.Lock()
        self._parser = FrameStreamParser()
        self._mode = 'H' if self._fixed_vga else 'L'
        self._target_mode = self._mode
        self._switching = False
        self._jpeg = None
        self._stamp = None
        self._frame_id = 0
        self._generation = 0
        self._error = 'waiting for first frame'
        self._stop = threading.Event()

    def request_mode(self, mode):
        if self._fixed_vga:
            raise ValueError('this bridge is fixed-VGA and has no mode switch')
        if mode not in MODE_SIZES:
            raise ValueError('mode must be H or L')
        with self._lock:
            self._target_mode = mode
            self._switching = True
            self._jpeg = None
            self._stamp = None
            self._error = None
            self._ser.write(mode.encode('ascii'))
            self._ser.flush()

    def status(self):
        with self._lock:
            age = None if self._stamp is None else max(0.0, time.monotonic() - self._stamp)
            w, h = MODE_SIZES[self._mode]
            return {
                'mode': self._mode,
                'target_mode': self._target_mode,
                'width': w,
                'height': h,
                'rotation_degrees': self._rotation,
                'last_frame_age_s': age,
                'last_error': self._error,
                'switching': self._switching,
                'frame_id': self._frame_id,
                'captured_at_monotonic': self._stamp,
                'time_source': 'bridge_receipt',
                'mode_generation': self._generation,
                'fixed_vga': self._fixed_vga,
            }

    def latest_jpeg(self):
        with self._lock:
            return self._jpeg, self._frame_id

    def pump(self):
        """Read and publish whatever is buffered right now. Returns frames published.

        ``run_reader`` calls this in a loop; tests call it directly so they never
        depend on a background thread or an unbounded loop.
        """
        published = 0
        waiting = getattr(self._ser, 'in_waiting', 0)
        chunk = self._ser.read(max(1, min(waiting, 8192)))
        if not chunk:
            return 0
        for pkt in self._parser.feed(chunk):
            if self._fixed_vga and pkt['mode'] != 'H':
                # A QVGA packet cannot be relabelled VGA: record and drop it.
                with self._lock:
                    self._error = (f"fixed-VGA bridge received a QVGA packet "
                                   f"(mode {pkt['mode']})")
                continue
            jpeg = _rotate_jpeg(pkt['jpeg'], self._rotation)
            with self._lock:
                if self._switching and pkt['mode'] != self._target_mode:
                    continue
                if pkt['mode'] != self._mode:
                    self._generation += 1
                self._mode = pkt['mode']
                self._switching = False
                self._jpeg = jpeg
                self._stamp = time.monotonic()
                self._frame_id += 1
                self._error = None
                published += 1
        return published

    def run_reader(self):
        while not self._stop.is_set():
            try:
                self.pump()
            except Exception as exc:
                with self._lock:
                    self._error = str(exc) or exc.__class__.__name__
                time.sleep(0.05)

    def close(self):
        self._stop.set()
        try:
            self._ser.close()
        except Exception:
            pass


def make_bridge_server(state, host='127.0.0.1', port=8092):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def _send_json(self, code, payload):
            body = json.dumps(payload, allow_nan=False).encode('utf-8')
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == '/status':
                self._send_json(200, state.status())
                return
            if self.path == '/frame':
                jpeg, frame_id = state.latest_jpeg()
                if jpeg is None:
                    self._send_json(503, {'error': 'no frame available'})
                    return
                self.send_response(200)
                self.send_header('Content-Type', 'image/jpeg')
                self.send_header('Content-Length', str(len(jpeg)))
                # Bind the pixels to the identity that served them.
                self.send_header('X-C26-Frame-Id', str(frame_id))
                self.end_headers()
                self.wfile.write(jpeg)
                return
            if self.path == '/snapshot':
                jpeg, frame_id = state.latest_jpeg()
                status = state.status()
                if jpeg is None:
                    self._send_json(503, {'error': 'no frame available'})
                    return
                body = base64.b64encode(jpeg).decode('ascii')
                self._send_json(200, dict(status, frame_id=frame_id, image_base64=body))
                return
            self._send_json(404, {'error': 'not found'})

        def do_POST(self):
            if self.path != '/mode':
                self._send_json(404, {'error': 'not found'})
                return
            length = int(self.headers.get('Content-Length', '0'))
            raw = self.rfile.read(min(length, 1024))
            try:
                body = json.loads(raw.decode('utf-8'))
                mode = body.get('mode')
                state.request_mode(mode)
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError, AttributeError) as exc:
                self._send_json(400, {'ok': False, 'error': str(exc)})
                return
            self._send_json(200, {'ok': True, 'mode': mode})

    return ThreadingHTTPServer((host, port), Handler)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', required=True, help='verified OpenMV /dev/serial/by-id path')
    parser.add_argument('--baud', type=int, default=921600)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--http-port', type=int, default=8092)
    parser.add_argument('--rotate', type=int, choices=(0, 180), default=180)
    parser.add_argument('--fixed-vga', action='store_true',
                        help='serve native 640x480 only; refuse mode switches and QVGA')
    args = parser.parse_args(argv)

    import serial
    ser = serial.Serial(args.port, args.baud, timeout=0.2)
    state = OpenMVBridgeState(ser, rotation_degrees=args.rotate,
                              fixed_vga=args.fixed_vga)
    reader = threading.Thread(target=state.run_reader, daemon=True, name='openmv-bridge')
    reader.start()
    server = make_bridge_server(state, host=args.host, port=args.http_port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        state.close()
        server.server_close()


if __name__ == '__main__':
    main()
