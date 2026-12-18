"""Chassis power-web HTTP server (loopback only, single control lease).

Access model: the page is opened through an SSH local forward, so the server
binds to loopback and verifies the ``Host`` header plus the ``Origin`` of every
control request. One window holds the control lease (owner token); all other
windows can read state but are refused control.
"""
import argparse
import json
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PAGE = Path(__file__).resolve().parent.parent / 'designs' / 'c26-chassis-power' / 'index.html'
MAX_BODY = 4096
CONTROL_PATHS = ('/session', '/unlock', '/jog', '/stop')
GEOMETRY = dict(wheel_base=.225, track_width=.205, max_speed=.3)


def make_server(port, controller, *, host='127.0.0.1', page_path=None):
    page_bytes = (Path(page_path) if page_path else PAGE).read_bytes()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, *args):
            return

        def _reply(self, code, payload, kind='application/json'):
            if isinstance(payload, (bytes, bytearray)):
                raw = bytes(payload)
            else:
                raw = json.dumps(payload, ensure_ascii=False,
                                 allow_nan=False).encode('utf-8')
            self.send_response(code)
            self.send_header('Content-Type', kind + '; charset=utf-8')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(raw)))
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Referrer-Policy', 'no-referrer')
            self.end_headers()
            self.wfile.write(raw)

        def _expected_hosts(self):
            port_number = self.server.server_port
            return {f'127.0.0.1:{port_number}', f'localhost:{port_number}'}

        def _same_origin(self):
            """Reject a control request whose Origin is not this exact page."""
            host = self.headers.get('Host', '')
            if host not in self._expected_hosts():
                raise PermissionError('unexpected Host header')
            origin = self.headers.get('Origin')
            if origin is None:
                return                      # same-origin fetch may omit it
            allowed = {f'http://{h}' for h in self._expected_hosts()}
            if origin not in allowed:
                raise PermissionError('cross-origin control refused')

        def do_GET(self):
            # The backend timer also advances on status polls, so an operator
            # watching the page cannot miss a hold-cap or lease expiry.
            controller.tick()
            if self.path == '/':
                return self._reply(200, page_bytes, 'text/html')
            if self.path == '/state':
                return self._reply(200, controller.snapshot())
            return self._reply(404, {'error': 'not found'})

        def do_POST(self):
            try:
                self._same_origin()
                length = int(self.headers.get('Content-Length', '0') or 0)
                if not 0 < length <= MAX_BODY:
                    raise ValueError('request body size is invalid')
                if self.headers.get('Content-Type', '').split(';')[0].strip() \
                        != 'application/json':
                    raise ValueError('JSON content type required')
                try:
                    body = json.loads(self.rfile.read(length))
                except (json.JSONDecodeError, UnicodeDecodeError):
                    raise ValueError('malformed JSON body') from None
                if not isinstance(body, dict):
                    raise ValueError('JSON object required')
            except PermissionError as exc:
                return self._reply(403, {'error': str(exc)})
            except ValueError as exc:
                return self._reply(400, {'error': str(exc)})

            if self.path not in CONTROL_PATHS:
                return self._reply(404, {'error': 'not found'})

            if self.path == '/session':
                owner = controller.session()
                return self._reply(200, dict(controller.snapshot(), owner=owner))

            owner = body.get('owner')
            if not controller.owner_valid(owner):
                return self._reply(409, {'error': 'stale session; reload the page'})

            try:
                if self.path == '/unlock':
                    grant = controller.unlock(
                        tethered_confirmed=body.get('tethered_confirmed'),
                        power_cutoff_confirmed=body.get('power_cutoff_confirmed'),
                        owner=owner)
                    return self._reply(200, dict(controller.snapshot(), grant=grant))
                if self.path == '/jog':
                    result = controller.jog(
                        grant=body.get('grant'), request_id=body.get('request_id'),
                        direction=body.get('direction'),
                        sequence=body.get('sequence'), phase=body.get('phase'),
                        owner=owner)
                    # Advance once so an already-acknowledged arm reply produces
                    # the first motion frame within this request.
                    controller.tick()
                    return self._reply(200, result)
                if self.path == '/stop':
                    controller.stop('operator')
                    return self._reply(200, controller.snapshot())
            except ValueError as exc:
                return self._reply(400, {'error': str(exc)})
            except OSError as exc:
                controller.stop('serial_error')
                return self._reply(503, {'error': f'serial fault: {exc}'})
            return self._reply(404, {'error': 'not found'})

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    return server


class BackendTimer:
    """Drives ``tick()`` so hold-cap and lease expiry fire without page traffic.

    The period is deliberately shorter than the shortest lease so a single
    missed tick can never let a hold outlive its cap.
    """

    def __init__(self, controller, period_s=.01):
        self.controller = controller
        self.period_s = float(period_s)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name='c26-chassis-timer')

    def _run(self):
        while not self._stop.wait(self.period_s):
            try:
                self.controller.tick()
            except Exception:
                # A tick failure must not kill the timer; the controller latches.
                pass

    def start(self):
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=1.0)


def open_link(port):
    """Open the verified controller port with the shared metric MotionLink."""
    from c26_isaac.control_link import open_link as control_open_link
    return control_open_link(port, **GEOMETRY)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--port', type=int, default=8099,
                        help='loopback HTTP port (verify it is free before use)')
    parser.add_argument('--journal', required=True, help='append-only JSONL evidence log')
    parser.add_argument('--serial-port',
                        help='verified /dev/serial/by-id path; omit for the fake wire')
    parser.add_argument('--linear-limit', type=float, default=.05)
    parser.add_argument('--yaw-limit', type=float, default=.10)
    parser.add_argument('--max-jog', type=float, default=.5)
    parser.add_argument('--lease', type=float, default=.15)
    parser.add_argument('--arm-timeout', type=float, default=.3)
    parser.add_argument('--duration', type=int, default=3600,
                        help='auto-shutdown after N seconds')
    args = parser.parse_args(argv)

    if args.serial_port:
        raise SystemExit(
            'refusing --serial-port: real chassis motion requires the field stage. '
            'This build ships the fake-serial bench path only; enabling hardware '
            'needs an explicitly reviewed opener and on-site sign-off.')
    from chassis_power_web.demo_wire import fake_link_factory
    # The controller wants a factory returning a MotionLink, not the wire itself.
    link_factory = fake_link_factory()
    controller = controller_module().JogController(
        link_factory, journal=args.journal, hardware=False, **GEOMETRY,
        linear_limit=args.linear_limit, yaw_limit=args.yaw_limit,
        max_jog_s=args.max_jog, lease_timeout_s=args.lease, arm_timeout_s=args.arm_timeout)
    server = make_server(args.port, controller)
    timer = BackendTimer(controller).start()
    shutdown = threading.Timer(args.duration, server.shutdown)
    shutdown.daemon = True
    shutdown.start()
    print(json.dumps({'url': f'http://127.0.0.1:{server.server_port}/',
                      'hardware_mode': False,
                      'fake_serial': True}), flush=True)
    try:
        server.serve_forever(poll_interval=.05)
    finally:
        controller.close()
        timer.stop()
        shutdown.cancel()
        server.server_close()
    return 0


def controller_module():
    from chassis_power_web import controller
    return controller


if __name__ == '__main__':
    raise SystemExit(main())
