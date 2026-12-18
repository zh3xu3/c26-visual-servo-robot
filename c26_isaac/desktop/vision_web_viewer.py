#!/usr/bin/env python3
"""Web-based vision viewer for C26.

Connects to the LocateAnything detection server and provides a web interface
for viewing camera feed and controlling target selection.

Usage:
  # 合成测试图模式
  python vision_web_viewer.py --server localhost:5555 --port 8080

  # 直连 OpenMV 摄像头 (USB 串口)
  python vision_web_viewer.py --server localhost:5555 --port 8080 --openmv-port COM5
"""
import argparse
import base64
import io
import json
import socket
import struct
import threading
import time
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path

import numpy as np
import serial
from PIL import Image, ImageDraw


class DetectionClient:
    """Client to communicate with the detection server."""

    def __init__(self, host: str, port: int):
        self.host = host
        self.port = port
        self._sock = None
        self._lock = threading.Lock()

    def connect(self):
        """Connect to the detection server."""
        try:
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self._sock.settimeout(10.0)
            self._sock.connect((self.host, self.port))
            print(f"[Client] Connected to {self.host}:{self.port}")
            return True
        except Exception as e:
            print(f"[Client] Connection failed: {e}")
            self._sock = None
            return False

    def detect(self, image: Image.Image, target: str) -> dict:
        """Send image for detection."""
        with self._lock:
            if self._sock is None:
                if not self.connect():
                    return {"found": False, "error": "Not connected"}

            try:
                # Encode image
                buf = io.BytesIO()
                image.save(buf, format='JPEG', quality=80)
                img_b64 = base64.b64encode(buf.getvalue()).decode('ascii')

                # Send request
                req = {"target": target, "image_base64": img_b64}
                data = json.dumps(req).encode('utf-8')
                self._sock.sendall(struct.pack('>I', len(data)) + data)

                # Receive response
                len_bytes = self._recv_exact(4)
                length = struct.unpack('>I', len_bytes)[0]
                resp_bytes = self._recv_exact(length)
                return json.loads(resp_bytes.decode('utf-8'))

            except (ConnectionError, socket.timeout, OSError) as e:
                print(f"[Client] Error: {e}")
                self._sock = None
                return {"found": False, "error": str(e)}

    def _recv_exact(self, n: int) -> bytes:
        """Receive exactly n bytes."""
        data = b""
        while len(data) < n:
            chunk = self._sock.recv(n - len(data))
            if not chunk:
                raise ConnectionError("Socket closed")
            data += chunk
        return data

    def close(self):
        """Close the connection."""
        if self._sock:
            self._sock.close()
            self._sock = None


class OpenMVReader:
    """Read JPEG frames from OpenMV via USB serial.

    Protocol: [0xAA][4-byte LE length][JPEG data]
    """

    def __init__(self, port: str, baudrate: int = 115200):
        self.ser = serial.Serial(port, baudrate, timeout=2)
        self._buf = b''
        time.sleep(0.5)
        self.ser.read(self.ser.in_waiting)
        time.sleep(0.2)
        self._buf = self.ser.read(self.ser.in_waiting)
        print(f"[OpenMV] Connected: {port}")

    def read_frame(self) -> Image.Image | None:
        """Read one frame as PIL RGB Image."""
        if self.ser.in_waiting:
            self._buf += self.ser.read(self.ser.in_waiting)

        for _ in range(100):
            idx = self._buf.find(b'\xaa')
            if idx == -1:
                self._buf = b''
                time.sleep(0.1)
                if self.ser.in_waiting:
                    self._buf = self.ser.read(self.ser.in_waiting)
                continue

            while len(self._buf) < idx + 5:
                if self.ser.in_waiting:
                    self._buf += self.ser.read(self.ser.in_waiting)
                else:
                    time.sleep(0.02)
                    if self.ser.in_waiting:
                        self._buf += self.ser.read(self.ser.in_waiting)
                    else:
                        break

            if len(self._buf) < idx + 5:
                self._buf = self._buf[idx + 1:]
                continue

            length = struct.unpack('<I', self._buf[idx + 1:idx + 5])[0]
            if length < 500 or length > 50000:
                self._buf = self._buf[idx + 1:]
                continue

            frame_end = idx + 5 + length
            while len(self._buf) < frame_end:
                need = frame_end - len(self._buf)
                chunk = self.ser.read(need)
                if chunk:
                    self._buf += chunk
                else:
                    time.sleep(0.02)
                    chunk = self.ser.read(self.ser.in_waiting)
                    if chunk:
                        self._buf += chunk
                    else:
                        break

            if len(self._buf) < frame_end:
                self._buf = self._buf[idx + 1:]
                continue

            jpeg_data = self._buf[idx + 5:frame_end]
            self._buf = self._buf[frame_end:]

            img = Image.open(io.BytesIO(jpeg_data)).convert('RGB')
            return img

        return None

    def close(self):
        self.ser.close()


class VisionWebViewer:
    """Web-based viewer for camera feed and target control."""

    def __init__(self, server_host: str, server_port: int, web_port: int,
                 openmv_port: str = None):
        self.client = DetectionClient(server_host, server_port)
        self.web_port = web_port
        self._latest_frame = None
        self._latest_result = None
        self._target = "red cup"
        self._lock = threading.Lock()
        self._openmv = None
        if openmv_port:
            self._openmv = OpenMVReader(openmv_port)

    def _generate_test_image(self) -> Image.Image:
        """Generate a test image with colored objects."""
        img = Image.new('RGB', (640, 480), (200, 200, 200))
        draw = ImageDraw.Draw(img)

        # Red square
        draw.rectangle([100, 100, 250, 250], fill=(255, 0, 0))
        draw.text((110, 110), "RED", fill=(255, 255, 255))

        # Blue square
        draw.rectangle([400, 200, 550, 350], fill=(0, 0, 255))
        draw.text((410, 210), "BLUE", fill=(255, 255, 255))

        # Green circle
        draw.ellipse([250, 50, 400, 200], fill=(0, 255, 0))
        draw.text((280, 100), "GREEN", fill=(0, 0, 0))

        return img

    def _draw_result(self, image: Image.Image, result: dict) -> Image.Image:
        """Draw detection result on image."""
        display = image.copy()
        draw = ImageDraw.Draw(display)
        w, h = display.size

        if result and result.get("found") and result.get("bbox"):
            bbox = result["bbox"]
            x1 = int(bbox[0] * w)
            y1 = int(bbox[1] * h)
            x2 = int(bbox[2] * w)
            y2 = int(bbox[3] * h)

            # Draw bounding box
            draw.rectangle([x1, y1, x2, y2], outline="lime", width=3)

            # Draw center point
            cx, cy = result.get("center", [0.5, 0.5])
            cx_px = int(cx * w)
            cy_px = int(cy * h)
            draw.ellipse([cx_px - 5, cy_px - 5, cx_px + 5, cy_px + 5], fill="red")

            # Draw label
            target = result.get("target_used", self._target)
            label = f"{target} ({result.get('confidence', 0):.2f})"
            draw.text((x1, y1 - 20), label, fill="lime")
        else:
            draw.text((10, 10), "Target not found", fill="red")

        return display

    def _image_to_base64(self, image: Image.Image) -> str:
        """Convert PIL image to base64 string."""
        buf = io.BytesIO()
        image.save(buf, format='JPEG', quality=85)
        return base64.b64encode(buf.getvalue()).decode('ascii')

    def run_detection_cycle(self):
        """Run one detection cycle with OpenMV or test image."""
        # Get image from OpenMV or generate test image
        if self._openmv:
            image = self._openmv.read_frame()
            if image is None:
                return {"found": False, "error": "No frame from OpenMV"}
        else:
            image = self._generate_test_image()

        # Run detection
        result = self.client.detect(image, self._target)

        # Draw result
        display = self._draw_result(image, result)

        with self._lock:
            self._latest_frame = display
            self._latest_result = result

        return result

    def start_web_server(self):
        """Start the web server."""
        viewer = self

        class ViewerHandler(SimpleHTTPRequestHandler):
            def do_GET(self):
                if self.path == '/' or self.path == '/index.html':
                    self.send_response(200)
                    self.send_header('Content-type', 'text/html')
                    self.end_headers()
                    self.wfile.write(self._get_index_html().encode())
                elif self.path == '/image':
                    self.send_response(200)
                    self.send_header('Content-type', 'image/jpeg')
                    self.end_headers()

                    with viewer._lock:
                        if viewer._latest_frame:
                            buf = io.BytesIO()
                            viewer._latest_frame.save(buf, format='JPEG', quality=85)
                            self.wfile.write(buf.getvalue())
                        else:
                            # Send placeholder
                            img = Image.new('RGB', (640, 480), (100, 100, 100))
                            draw = ImageDraw.Draw(img)
                            draw.text((200, 220), "No image yet", fill=(255, 255, 255))
                            buf = io.BytesIO()
                            img.save(buf, format='JPEG', quality=85)
                            self.wfile.write(buf.getvalue())
                elif self.path == '/status':
                    self.send_response(200)
                    self.send_header('Content-type', 'application/json')
                    self.end_headers()

                    with viewer._lock:
                        status = {
                            "target": viewer._target,
                            "result": viewer._latest_result,
                        }
                    self.wfile.write(json.dumps(status).encode())
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self):
                if self.path == '/target':
                    content_length = int(self.headers['Content-Length'])
                    post_data = self.rfile.read(content_length)
                    data = json.loads(post_data.decode('utf-8'))

                    with viewer._lock:
                        viewer._target = data.get('target', viewer._target)

                    self.send_response(200)
                    self.send_header('Content-type', 'application/json')
                    self.end_headers()
                    self.wfile.write(json.dumps({"target": viewer._target}).encode())
                else:
                    self.send_response(404)
                    self.end_headers()

            def _get_index_html(self):
                return '''<!DOCTYPE html>
<html>
<head>
    <title>C26 Vision Viewer</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; background: #1a1a1a; color: #fff; }
        .container { max-width: 900px; margin: 0 auto; }
        h1 { color: #00ff88; }
        .viewer { background: #333; padding: 20px; border-radius: 10px; margin: 20px 0; }
        img { max-width: 100%; border: 2px solid #555; }
        .controls { background: #444; padding: 20px; border-radius: 10px; margin: 20px 0; }
        input[type="text"] { padding: 10px; font-size: 16px; width: 300px; }
        button { padding: 10px 20px; font-size: 16px; background: #00ff88; border: none; cursor: pointer; }
        button:hover { background: #00cc66; }
        .status { margin: 10px 0; padding: 10px; background: #333; border-radius: 5px; }
        .found { color: #00ff88; }
        .not-found { color: #ff4444; }
    </style>
</head>
<body>
    <div class="container">
        <h1>C26 Vision Viewer</h1>

        <div class="viewer">
            <h3>Camera Feed</h3>
            <img id="camera" src="/image" alt="Camera Feed">
        </div>

        <div class="controls">
            <h3>Target Control</h3>
            <input type="text" id="targetInput" placeholder="Enter target name..."
                   value="red cup">
            <button onclick="setTarget()">Set Target</button>

            <div class="status">
                <strong>Current Target:</strong> <span id="currentTarget">red cup</span><br>
                <strong>Status:</strong> <span id="status">Connecting...</span>
            </div>
        </div>
    </div>

    <script>
        // Auto-refresh image
        setInterval(() => {
            document.getElementById('camera').src = '/image?' + new Date().getTime();
        }, 500);

        // Auto-refresh status
        setInterval(async () => {
            try {
                const resp = await fetch('/status');
                const data = await resp.json();
                document.getElementById('currentTarget').textContent = data.target;

                const statusEl = document.getElementById('status');
                if (data.result && data.result.found) {
                    statusEl.textContent = `Found! Center: (${data.result.center[0].toFixed(2)}, ${data.result.center[1].toFixed(2)})`;
                    statusEl.className = 'found';
                } else {
                    statusEl.textContent = 'Not found';
                    statusEl.className = 'not-found';
                }
            } catch (e) {
                document.getElementById('status').textContent = 'Error: ' + e.message;
            }
        }, 1000);

        function setTarget() {
            const target = document.getElementById('targetInput').value.trim();
            if (target) {
                fetch('/target', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({target: target})
                }).then(resp => resp.json())
                  .then(data => {
                      document.getElementById('currentTarget').textContent = data.target;
                  });
            }
        }

        // Enter key to set target
        document.getElementById('targetInput').addEventListener('keypress', (e) => {
            if (e.key === 'Enter') setTarget();
        });
    </script>
</body>
</html>'''

            def log_message(self, format, *args):
                # Suppress HTTP logs
                pass

        server = HTTPServer(('0.0.0.0', self.web_port), ViewerHandler)
        print(f"[Web] Server started at http://localhost:{self.web_port}")
        print(f"[Web] Open in browser to view camera feed and control target")
        server.serve_forever()

    def run(self):
        """Run the viewer (detection loop + web server)."""
        if self._openmv:
            print(f"[Web] Using OpenMV camera")
        else:
            print(f"[Web] Using test images (no --openmv-port)")

        # Connect to detection server
        self.client.connect()

        # Start detection loop in background
        def detection_loop():
            while True:
                try:
                    result = self.run_detection_cycle()
                    status = "found" if result.get("found") else "not found"
                    print(f"[Detection] target='{self._target}' → {status}")
                except Exception as e:
                    print(f"[Detection] Error: {e}")
                time.sleep(1)  # 1 Hz detection rate

        det_thread = threading.Thread(target=detection_loop, daemon=True)
        det_thread.start()

        # Start web server in main thread
        self.start_web_server()


def main():
    parser = argparse.ArgumentParser(description="C26 Vision Web Viewer")
    parser.add_argument("--server", default="localhost:5555",
                        help="Detection server address (host:port)")
    parser.add_argument("--port", type=int, default=8080,
                        help="Web server port")
    parser.add_argument("--openmv-port", default=None,
                        help="OpenMV 串口 (如 COM5 或 /dev/ttyACM1)")
    args = parser.parse_args()

    # Parse server address
    if ':' in args.server:
        server_host, server_port = args.server.rsplit(':', 1)
        server_port = int(server_port)
    else:
        server_host = args.server
        server_port = 5555

    # Create and run viewer
    viewer = VisionWebViewer(server_host, server_port, args.port,
                             openmv_port=args.openmv_port)
    viewer.run()


if __name__ == "__main__":
    main()
