"""Loopback-only offline workbench; no hardware transport exists here."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs
import json
import cv2

from .profile import blank_profile, strict_json, validate_profile
from .replay import load_recording_frames


def page():
    return (Path(__file__).resolve().parents[1] / 'designs/c26-offline-console/index.html').read_bytes()


class Workbench:
    def __init__(self, root):
        self.root = Path(root).resolve(strict=True)
        self.state = 'stopped'

    def path(self, name):
        if not isinstance(name, str) or not name or ':' in name or Path(name).is_absolute():
            raise ValueError('use a relative path inside data-root')
        result = (self.root / name).resolve()
        if not result.is_relative_to(self.root):
            raise ValueError('path escapes data-root')
        return result.resolve(strict=True)

    def dispatch(self, route, body):
        from .__main__ import _audit_recording, _preview
        if route == '/api/status':
            return {'status': self.state, 'hardware_io': False, 'physical_sends': 0}
        if route == '/api/template':
            return blank_profile()
        if route == '/api/profile':
            return validate_profile(body)
        if route == '/api/stop':
            self.state = 'stopped'
            return self.dispatch('/api/status', {})
        if route == '/api/preview':
            scenario = body.get('scenario', 'ideal')
            if scenario not in ('ideal', 'unknown', 'nan', 'stale', 'duplicate', 'manual-stop'):
                raise ValueError('invalid scenario')
            result = _preview(scenario)
            self.state = result['status']
            return result
        if route == '/api/audit':
            return _audit_recording(self.path(body['manifest']))
        if route == '/api/infer':
            from .offline_runtime import infer_recording
            return infer_recording(self.path(body['manifest']), self.path(body['model']),
                body['sha256'], self.path(body['profile']), backend=body.get('backend', 'onnx'),
                external_data_sha256=body.get('external_data_sha256'))
        raise ValueError('unknown offline operation')


def server(root, port=18791):
    workbench = Workbench(root)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, status, payload, content_type='application/json; charset=utf-8'):
            data = payload if isinstance(payload, bytes) else json.dumps(payload, allow_nan=False).encode()
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            self.wfile.write(data)

        def handle_request(self, post=False):
            try:
                parsed = urlparse(self.path)
                if post:
                    origin = self.headers.get('Origin')
                    if origin and origin != 'http://' + self.headers.get('Host', ''):
                        raise ValueError('cross-origin requests rejected')
                    length = int(self.headers.get('Content-Length', '0'))
                    if not 0 < length <= 1048576:
                        raise ValueError('JSON body must be 1..1048576 bytes')
                    body = strict_json(self.rfile.read(length).decode('utf-8'))
                    self.reply(200, workbench.dispatch(parsed.path, body))
                elif parsed.path == '/':
                    self.reply(200, page(), 'text/html; charset=utf-8')
                elif parsed.path == '/api/frame':
                    query = parse_qs(parsed.query)
                    frames = tuple(load_recording_frames(workbench.path(query['manifest'][0])))
                    index = int(query['index'][0])
                    if not 0 <= index < len(frames):
                        raise ValueError('frame index out of range')
                    ok, encoded = cv2.imencode('.jpg', cv2.cvtColor(frames[index].rgb, cv2.COLOR_RGB2BGR))
                    if not ok:
                        raise ValueError('image encoding failed')
                    self.reply(200, encoded.tobytes(), 'image/jpeg')
                elif parsed.path in ('/api/status', '/api/template'):
                    self.reply(200, workbench.dispatch(parsed.path, {}))
                else:
                    self.reply(404, {'status': 'not_found'})
            except (OSError, ValueError, TypeError, KeyError, IndexError, cv2.error) as exc:
                self.reply(400, {'status': 'rejected', 'reason': str(exc), 'hardware_io': False})

        def do_GET(self):
            self.handle_request()

        def do_POST(self):
            self.handle_request(True)

    return ThreadingHTTPServer(('127.0.0.1', port), Handler)


def serve(root, port=18791):
    with server(root, port) as httpd:
        print(f'Offline console: http://127.0.0.1:{httpd.server_port}', flush=True)
        httpd.serve_forever()
