"""Supervised five-joint manual page. Default: camera and recording, no serial."""
import argparse
import base64
from datetime import datetime, timezone
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
from pathlib import Path
import secrets
import threading
import time
from urllib.request import urlopen
from urllib.parse import parse_qs, urlsplit

from PIL import Image


VISUAL_REFERENCES = {
    'blue': {'center_xy_px': [163.6773428896728, 163.72656177090914],
             'width_px': 153, 'colored_area_px': 8929.5,
             'image': '20261011T070316_764697Z_b937eb.jpg'},
    'red': {'center_xy_px': [162.048954696842, 165.8287388146543],
            'width_px': 145, 'colored_area_px': 8307.0,
            'image': '20261011T070352_057893Z_7294cf.jpg'},
}


def vision_preview(jpeg, age, color):
    """Color-region displacement only; same JPEG is returned for display."""
    if not isinstance(age, (int, float)) or not 0 <= age <= 1:
        raise ValueError('fresh frame required')
    if color not in VISUAL_REFERENCES:
        raise ValueError('target color must be red or blue')
    import numpy as np
    from visual_alignment.color_baseline import detect_colors
    with Image.open(io.BytesIO(jpeg)) as image:
        detections = detect_colors(np.asarray(image.convert('RGB')))
    candidates = [detections['detections'][i] for i in detections['foreground_candidates']
                  if detections['detections'][i]['color'] == color]
    reference = VISUAL_REFERENCES[color]
    hint, delta = 'unknown_target', None
    range_hint, ratios = 'unknown_range', None
    if len(candidates) > 1:
        hint = 'unknown_multiple'
    elif candidates:
        candidate = candidates[0]
        if candidate['touches_image_border']:
            hint = 'unknown_clipped'
        else:
            delta = [a - b for a, b in zip(candidate['center_xy_px'], reference['center_xy_px'])]
            hint = 'near_reference_x' if abs(delta[0]) <= 12 else ('image_left' if delta[0] < 0 else 'image_right')
            ratios = {'width': candidate['bbox_xywh'][2] / reference['width_px'],
                      'colored_area': candidate['colored_area_px'] / reference['colored_area_px']}
            # Fixed-installation appearance cue, not monocular metric ranging.
            if ratios['width'] < .75 and ratios['colored_area'] < .5 and delta[1] < -25:
                range_hint = 'far_appearance'
            elif ratios['width'] < .9 and ratios['colored_area'] < .8 and delta[1] < -20:
                range_hint = 'smaller_higher'
            elif .85 <= ratios['width'] <= 1.15 and .65 <= ratios['colored_area'] <= 1.35 and abs(delta[1]) <= 15:
                range_hint = 'reference_appearance'
    return {'jpeg_base64': base64.b64encode(jpeg).decode('ascii'),
            'jpeg_sha256': hashlib.sha256(jpeg).hexdigest(), 'frame_age_s': age,
            'rotation_degrees': 180, 'color': color, 'candidates': candidates,
            'reference': reference, 'hint': hint, 'delta_xy_px': delta,
            'range_hint': range_hint, 'scale_ratios': ratios, 'distance_mm': None,
            'grasp_ready': None, 'pose_available': False, 'hardware_io': False}


def validate_profile(profile):
    if not isinstance(profile, dict) or not profile.get('verified_by'):
        raise ValueError('operator-verified joint profile required')
    channels = profile.get('channels')
    if (not isinstance(channels, list) or len(channels) != 5 or
        any(type(x) is not int or not 0 <= x < 254 for x in channels) or len(set(channels)) != 5
        or type(profile.get('gripper')) is not int or profile['gripper'] in channels):
        raise ValueError('five unique channels excluding manual gripper required')
    limits, initial = profile.get('limits_us'), profile.get('initial_us')
    if not isinstance(limits, list) or len(limits) != 5 or not isinstance(initial, list) or len(initial) != 5:
        raise ValueError('measured limits and known initial commands required')
    for pair, value in zip(limits, initial):
        if (not isinstance(pair, list) or len(pair) != 2 or any(type(x) is not int for x in pair)
            or type(value) is not int or not 500 <= pair[0] <= value <= pair[1] <= 2500):
            raise ValueError('invalid measured limits or initial command')
    return json.loads(json.dumps(profile))


class ManualController:
    def __init__(self, profile=None, writer=None):
        self.profile = validate_profile(profile) if profile is not None else None
        self.writer = writer
        self.enabled = self.profile is not None and writer is not None
        self.commands = list(self.profile['initial_us']) if self.profile else None
        self.lock = threading.Lock()
        self.last_move = -math.inf
        self.last_ping = time.monotonic()

    def snapshot(self):
        with self.lock:
            return {'motion_enabled': self.enabled, 'commands_us': list(self.commands) if self.commands else None,
                    'channels': self.profile['channels'] if self.profile else None,
                    'limits_us': self.profile['limits_us'] if self.profile else None,
                    'position_source': 'commanded; not measured encoder position',
                    'reason': 'ready_for_supervised_manual_steps' if self.enabled else 'motion_disabled'}

    def move(self, channel, pwm, frame_age):
        with self.lock:
            if not self.enabled:
                raise ValueError('motion disabled; verified controller and safety profile required')
            if type(channel) is not int or channel not in self.profile['channels'] or type(pwm) is not int:
                raise ValueError('only configured movement channels are allowed')
            index = self.profile['channels'].index(channel)
            lo, hi = self.profile['limits_us'][index]
            if not lo <= pwm <= hi or abs(pwm - self.commands[index]) > 10:
                raise ValueError('outside measured limit or maximum 10-us manual step')
            if not isinstance(frame_age, (float, int)) or not 0 <= frame_age <= 1:
                raise ValueError('fresh camera frame required')
            if time.monotonic() - self.last_move < .35:
                raise ValueError('wait for previous step to finish')
            try:
                self.writer(f'#{channel:03d}P{pwm:04d}T0300!'.encode('ascii'))
            except Exception:
                self.enabled = False
                self.commands = None
                raise
            self.commands[index] = pwm
            self.last_move = time.monotonic()
        return self.snapshot()

    def stop(self):
        with self.lock:
            try:
                if self.writer:
                    self.writer(b'$DST!')
            finally:
                self.enabled = False
                self.commands = None


def save_sample(root, jpeg, snapshot, frame_age, label):
    if not isinstance(frame_age, (int, float)) or not 0 <= frame_age <= 1:
        raise ValueError('cannot save stale frame')
    if not isinstance(label, str) or len(label) > 100:
        raise ValueError('label must be text, maximum 100 characters')
    with Image.open(io.BytesIO(jpeg)) as image:
        if image.size != (320, 240):
            raise ValueError('expected 320x240 frame')
        image.verify()
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    name = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_' + secrets.token_hex(3)
    row = dict(snapshot, image=name + '.jpg', label=label, frame_age_s=frame_age,
        rotation_degrees=180, measured_joint_angles=None,
        sha256=hashlib.sha256(jpeg).hexdigest(), command_frame_pair_verified=False,
        notes='manual capture; operator must wait for settling; no actual position feedback')
    with (root / row['image']).open('xb') as stream:
        stream.write(jpeg)
    with (root / (name + '.json')).open('x', encoding='utf-8') as stream:
        json.dump(row, stream, ensure_ascii=False, indent=2)
    with (root / 'manifest.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    return row


def camera_frame(source):
    with urlopen(source + '/status', timeout=3) as response:
        status = json.load(response)
    if status.get('rotation_degrees') != 180 or status.get('last_error'):
        raise ValueError('rotated camera source unavailable')
    age = status.get('last_frame_age_s')
    if not isinstance(age, (float, int)) or not 0 <= age <= 1:
        raise ValueError('camera frame stale')
    with urlopen(source + '/frame', timeout=3) as response:
        return response.read(), age


def serve(controller, source, output, html_path, port):
    from visual_alignment.continuous_capture import SessionRecorder
    recorder = SessionRecorder(Path(output) / 'sessions', lambda: camera_frame(source),
                               save_sample, controller.snapshot)
    token = secrets.token_urlsafe(32)
    save_lock = threading.Lock()
    page = Path(html_path).read_text(encoding='utf-8').replace('__TOKEN__', token).encode()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, data, code=200, kind='application/json'):
            payload = data if isinstance(data, bytes) else json.dumps(data, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header('Content-Type', kind)
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            try:
                route = self.path.split('?')[0]
                if route == '/':
                    self.reply(page, kind='text/html; charset=utf-8')
                elif route == '/frame':
                    self.reply(camera_frame(source)[0], kind='image/jpeg')
                elif route == '/vision':
                    color = parse_qs(urlsplit(self.path).query).get('color', ['blue'])[0]
                    started = time.monotonic()
                    jpeg, age = camera_frame(source)
                    result = vision_preview(jpeg, age + time.monotonic() - started, color)
                    if age + time.monotonic() - started > 1:
                        raise ValueError('fresh frame required')
                    self.reply(result)
                elif route == '/status':
                    try:
                        _, age = camera_frame(source)
                        camera = {'ok': True, 'frame_age_s': age}
                    except Exception as exc:
                        camera = {'ok': False, 'reason': str(exc)}
                    self.reply(dict(controller.snapshot(), camera=camera, output_dir=str(output), recording=recorder.status()))
                elif route == '/recording/status':
                    self.reply(recorder.status())
                else:
                    self.reply({'error': 'not_found'}, 404)
            except Exception as exc:
                self.reply({'error': str(exc)}, 400)

        def do_POST(self):
            try:
                if self.headers.get('X-C26-Token') != token:
                    raise ValueError('invalid page token')
                length = int(self.headers.get('Content-Length', 0))
                if not 0 < length <= 4096:
                    raise ValueError('bounded JSON body required')
                body = json.loads(self.rfile.read(length))
                if self.path == '/stop':
                    controller.stop()
                    recorder.stop()
                    self.reply(controller.snapshot())
                elif self.path == '/ping':
                    controller.last_ping = time.monotonic()
                    self.reply({'ok': True})
                elif self.path == '/move':
                    _, age = camera_frame(source)
                    self.reply(controller.move(body['channel'], body['pwm'], age))
                elif self.path == '/save':
                    with save_lock:
                        if time.monotonic() - controller.last_move < .5:
                            raise ValueError('wait for joint settling before saving')
                        jpeg, age = camera_frame(source)
                        self.reply(save_sample(output, jpeg, controller.snapshot(), age, body.get('label', '')))
                elif self.path == '/recording/session':
                    self.reply(recorder.new_session(body.get('conditions', '')))
                elif self.path == '/recording/start':
                    if controller.snapshot()['motion_enabled']:
                        raise ValueError('continuous vision collection requires motion disabled')
                    self.reply(recorder.start(body.get('label', ''), body.get('duration_s', 10), body.get('interval_s', .5)))
                elif self.path == '/recording/stop':
                    self.reply(recorder.stop())
                else:
                    self.reply({'error': 'not_found'}, 404)
            except Exception as exc:
                self.reply({'error': str(exc)}, 400)

    def watchdog():
        while True:
            time.sleep(.2)
            if controller.enabled and time.monotonic() - controller.last_ping > 2:
                try:
                    controller.stop()
                except Exception:
                    pass
    threading.Thread(target=watchdog, daemon=True).start()
    with ThreadingHTTPServer(('0.0.0.0', port), Handler) as httpd:
        print(f'manual capture page port={port}; motion={controller.enabled}', flush=True)
        httpd.serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--camera-source', default='http://127.0.0.1:8092')
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--html', required=True)
    parser.add_argument('--port', type=int, default=8093)
    parser.add_argument('--profile')
    parser.add_argument('--arm-port')
    parser.add_argument('--enable-motion', action='store_true')
    args = parser.parse_args()
    profile = json.loads(Path(args.profile).read_text()) if args.profile else None
    writer = None
    if args.enable_motion:
        validate_profile(profile)
        if not args.arm_port or 'OpenMV' in args.arm_port:
            raise ValueError('explicit operator-confirmed STM32 port required')
        import serial
        transport = serial.Serial(port=None, baudrate=115200, timeout=.2, write_timeout=.5)
        transport.dtr = False
        transport.rts = False
        transport.port = args.arm_port
        transport.open()
        def writer(command):
            if transport.write(command) != len(command):
                raise IOError('incomplete serial write')
            transport.flush()
    serve(ManualController(profile, writer), args.camera_source, args.output_dir, args.html, args.port)


if __name__ == '__main__':
    main()
