"""The single loopback entry: home, module prefixes, session and origin gates.

Every mutating route takes a module id from the catalogue and nothing else. A
request cannot carry a command, a shell string, a device path, a host or a port,
and any attempt to do so is a 400 before a service call is made. Control requires
the session token issued by ``POST /api/session`` *and* a same-origin ``Origin``.
"""
import json
import mimetypes
import os
import secrets
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from . import SCHEMA, __version__, catalog, hand_eye_page, pages, proxy

MAX_BODY = 4096
REPORT_SUFFIXES = ('.json', '.log', '.txt', '.md')

#: Read-only portal linkage. The two supervised consoles are *separate*
#: services with their own ports; the hub only ever sends them a single
#: ``GET /healthz`` and links to them. It never proxies a write or a motion
#: call to these ports, so they are deliberately absent from ``catalog.py``.
PORTAL_PROBE_TIMEOUT = 1.5
PORTAL_MAX_BODY = 4096
PORTAL_STATES = ('online', 'offline', 'error')
HOST_FALLBACK = catalog.HUB_BIND
PORTAL_LINK_HOSTS = frozenset({'127.0.0.1', 'localhost', '[::1]'})


@dataclass(frozen=True)
class PortalConsole:
    """One supervised console beside the hub.

    ``port`` is a server-side constant: neither the page nor a request can
    change what the hub probes or links to. ``fields`` names the ``/healthz``
    keys the card highlights.
    """
    id: str
    title: str
    port: int
    summary: str
    fields: tuple = ()


PORTAL_CONSOLES = (
    PortalConsole(
        'arm_supervised', '受监督机械臂台', 8095,
        'calibration/arm_hand_eye_web.py：调姿、悬停与分步试抓；'
        '总控只读取 healthz，不发送任何动作。',
        ('hardware_mode', 'unlocked')),
    PortalConsole(
        'auto_grasp', '全自动寻块抓取台', 8099,
        'visual_servo_nav/auto_grasp_web.py：寻块-对位-抓取闭环；'
        '总控只读取 healthz，不发送任何动作。',
        ('running', 'motion_enabled', 'unlocked')),
)


class HubHttpServer(ThreadingHTTPServer):
    """Refuse a taken port instead of silently sharing it.

    CPython sets ``SO_REUSEADDR``, which on Windows lets a second process bind an
    address another listener already owns; requests then split unpredictably
    between the two servers. The hub must own its port outright, so reuse is
    disabled on Windows and the bind error is surfaced to the caller.
    """
    allow_reuse_address = os.name != 'nt'
    daemon_threads = True


class SessionStore:
    """One live operator session; issuing a new token retires the previous one."""

    def __init__(self):
        self._lock = threading.Lock()
        self._token = None
        self._issued = 0

    def issue(self):
        with self._lock:
            self._token = secrets.token_hex(24)
            self._issued += 1
            return self._token

    def valid(self, token):
        with self._lock:
            return bool(self._token) and isinstance(token, str) \
                and secrets.compare_digest(self._token, token)

    @property
    def issued(self):
        with self._lock:
            return self._issued


def _json(payload):
    return json.dumps(payload, ensure_ascii=False, allow_nan=False).encode('utf-8')


def portal_link_host(host_header):
    """The jump-link host the browser used, mirrored from the ``Host`` header.

    The hub is loopback-only and normally reached through an SSH forward of
    8100, so a hard-coded ``127.0.0.1`` would be wrong whenever the operator
    opened ``localhost`` or ``[::1]``. The header is already behind the hub's
    Host allow-list; the parsed host is restricted to that same closed set so a
    request can never inject an arbitrary origin into the page.
    """
    raw = (host_header or '').strip()
    if not raw:
        return HOST_FALLBACK
    if raw.startswith('['):                       # bracketed IPv6 literal
        end = raw.find(']')
        bracketed = raw[:end + 1] if end > 0 else ''
        return bracketed if bracketed in PORTAL_LINK_HOSTS else HOST_FALLBACK
    candidate = raw.rsplit(':', 1)[0] if ':' in raw else raw
    return candidate if candidate in PORTAL_LINK_HOSTS else HOST_FALLBACK


def portal_url(host, console):
    return f'http://{host}:{console.port}/'


def _portal_failure(state, *, http_status=None, error=None):
    return {'state': state, 'http_status': http_status, 'healthz': None,
            'error': error}


def _reject_json_constant(name):
    raise ValueError(f'non-finite JSON constant: {name}')


def _portal_record(record):
    """Normalise whatever a probe returned into the public console record."""
    data = record if isinstance(record, dict) else {}
    state = data.get('state')
    if state not in PORTAL_STATES:
        state = 'error'
    healthz = data.get('healthz')
    if not isinstance(healthz, dict):
        healthz = None
    status = data.get('http_status')
    if not isinstance(status, int) or isinstance(status, bool):
        status = None
    error = data.get('error')
    if not isinstance(error, str) or not error.strip():
        error = None
    if state == 'online':
        if healthz is None:
            state, error = 'error', error or 'healthz payload missing'
        elif status is None:
            status = 200
    else:
        healthz = None                     # a failed probe never surfaces a payload
    return {'state': state, 'http_status': status, 'healthz': healthz,
            'error': error}


def probe_portal_console(console, *, timeout=PORTAL_PROBE_TIMEOUT):
    """``GET /healthz`` on one fixed loopback port. Never raises.

    Only the server-side ``console.port`` chooses the target, the timeout is
    short and the body is capped, so a closed, hung or misbehaving local
    listener degrades to ``offline``/``error`` instead of stalling the hub.
    There is no request body and no other verb: this is a read-only probe.
    """
    from urllib.error import HTTPError
    from urllib.request import ProxyHandler, build_opener
    url = f'http://127.0.0.1:{int(console.port)}/healthz'
    try:
        opener = build_opener(ProxyHandler({}))
        with opener.open(url, timeout=timeout) as response:
            status = int(getattr(response, 'status', 0) or 0)
            raw = response.read(PORTAL_MAX_BODY + 1)
    except HTTPError as exc:                       # the console answered, badly
        code = int(exc.code)
        exc.close()                                # release the failed response
        return _portal_failure('error', http_status=code,
                               error=f'healthz answered HTTP {code}')
    except OSError as exc:                         # refused, unreachable, timeout
        reason = getattr(exc, 'reason', None) or exc
        return _portal_failure('offline', error=f'not reachable: {reason}')
    except Exception as exc:                       # noqa: BLE001
        return _portal_failure('error', error=f'probe failed: {exc}')
    if status != 200:
        return _portal_failure('error', http_status=status,
                               error=f'healthz answered HTTP {status}')
    if len(raw) > PORTAL_MAX_BODY:
        return _portal_failure('error', http_status=status,
                               error='healthz payload too large')
    try:
        healthz = json.loads(raw.decode('utf-8'),
                             parse_constant=_reject_json_constant)
    except (UnicodeDecodeError, ValueError):
        return _portal_failure('error', http_status=status,
                               error='healthz is not JSON')
    if not isinstance(healthz, dict):
        return _portal_failure('error', http_status=status,
                               error='healthz must be a JSON object')
    return {'state': 'online', 'http_status': status, 'healthz': healthz,
            'error': None}


class Hub:
    def __init__(self, *, services, panels=None, host=catalog.HUB_BIND,
                 port=catalog.HUB_PORT, reports=None, diagnostics=None,
                 proxy_call=None, hand_eye=None, portal_probe=None):
        if host != catalog.HUB_BIND:
            raise ValueError('the hub must bind loopback only')
        self.services = services
        self.panels = dict(panels or {})
        self.host = host
        self.port = int(port)
        self.reports = Path(reports) if reports else Path('reports')
        self.diagnostics = diagnostics
        self.proxy_call = proxy_call or proxy.call
        self.portal_probe = portal_probe or probe_portal_console
        self._hand_eye = hand_eye
        self.sessions = SessionStore()
        self._server = None

    def hand_eye_service(self):
        if self._hand_eye is None:
            from .hand_eye import HandEyeService
            self._hand_eye = HandEyeService(storage_root=self.reports.parent / 'hand_eye')
        return self._hand_eye

    def server(self):
        if self._server is None:
            try:
                self._server = HubHttpServer((self.host, self.port), self._handler())
            except OSError as exc:
                raise OSError(
                    f'cannot bind {self.host}:{self.port}: {exc}. '
                    'Free the port first; the hub never shares a listener.') from None
            self._server.daemon_threads = True
            self.port = self._server.server_port
        return self._server

    # --- overview -----------------------------------------------------
    def module_rows(self):
        rows = []
        for module in catalog.MODULES:
            row = dict(self.services.status(module.id))
            row['id'] = module.id
            row['title'] = module.title
            row['summary'] = module.summary
            row['url'] = f'/tests/{module.path}/'
            row['health'] = self._health(module)
            rows.append(row)
        return rows

    def _health(self, module):
        if module.kind == 'embedded':
            return {'ok': True, 'detail': 'served_by_hub'}
        try:
            listening = self.services.port_probe(module)
        except TypeError:
            listening = self.services.port_probe(module.port)
        return {'ok': bool(listening),
                'detail': 'listening' if listening else 'no_listener'}

    def overview(self):
        return {
            'schema': SCHEMA,
            'service': 'c26-test-hub',
            'version': __version__,
            'port': catalog.HUB_PORT,
            'modules': self.module_rows(),
            'motion_enabled': False,
            'hardware_io': False,
            'scope': '无动力测试：假串口轮组、离线回放机械臂、只读板端诊断',
        }

    # --- portal linkage (read-only) -----------------------------------
    def portal_cards(self, host=None):
        """Static card data for the home page: fixed ports, never probing."""
        link_host = host or HOST_FALLBACK
        return [{'id': console.id, 'title': console.title,
                 'port': console.port, 'summary': console.summary,
                 'fields': tuple(console.fields),
                 'url': portal_url(link_host, console)}
                for console in PORTAL_CONSOLES]

    def portal_state(self, host=None):
        """The ``/api/portal`` payload: one ``GET /healthz`` per fixed port.

        Both consoles are probed read-only and independently. A closed port, a
        broken console or a raising probe yields ``offline``/``error`` inside
        this payload; the hub endpoint itself always answers 200 because the
        consoles are never part of the hub's own health.
        """
        link_host = host or HOST_FALLBACK
        consoles = []
        for console in PORTAL_CONSOLES:
            consoles.append({'id': console.id, 'title': console.title,
                             'port': console.port,
                             'url': portal_url(link_host, console),
                             **self._probe_console(console)})
        return {'motion_enabled': False, 'hardware_io': False,
                'consoles': consoles}

    def _probe_console(self, console):
        try:
            record = self.portal_probe(console)
        except Exception as exc:                       # noqa: BLE001
            return _portal_failure('error', error=f'probe raised: {exc}')
        return _portal_record(record)

    # --- handler ------------------------------------------------------
    def _handler(self):
        hub = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'

            def log_message(self, *args):
                return

            # -- helpers ----------------------------------------------
            def _expected_hosts(self):
                port = hub.server().server_port
                return {f'127.0.0.1:{port}', f'localhost:{port}', f'[::1]:{port}'}

            def _send(self, code, payload, kind='application/json', extra=None):
                raw = payload if isinstance(payload, (bytes, bytearray)) else _json(payload)
                self.send_response(code)
                self.send_header('Content-Type', kind + '; charset=utf-8')
                self.send_header('Cache-Control', 'no-store')
                self.send_header('Content-Length', str(len(raw)))
                self.send_header('X-Content-Type-Options', 'nosniff')
                self.send_header('Referrer-Policy', 'no-referrer')
                self.send_header('X-Frame-Options', 'DENY')
                for key, value in (extra or {}).items():
                    self.send_header(key, value)
                self.end_headers()
                self.wfile.write(raw)

            def _host_ok(self):
                return self.headers.get('Host', '') in self._expected_hosts()

            def _request_host(self):
                """Host the browser used, so portal links survive the forward."""
                return portal_link_host(self.headers.get('Host', ''))

            def _same_origin(self):
                origin = self.headers.get('Origin')
                if origin is None:
                    return True
                allowed = {f'http://{host}' for host in self._expected_hosts()}
                return origin in allowed

            def _read_json(self):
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
                return body

            # -- routes -----------------------------------------------
            def do_GET(self):
                if not self._host_ok():
                    return self._send(403, {'error': 'bad_host'})
                route = urlparse(self.path)
                path = route.path
                try:
                    if path in ('/', '/index.html'):
                        return self._home()
                    if path == '/api/modules':
                        return self._send(200, hub.overview())
                    if path == '/api/portal':
                        # Read-only linkage: this route answers GET only and
                        # never forwards a request body to the consoles.
                        return self._send(200, hub.portal_state(self._request_host()))
                    if path == '/api/logs':
                        return self._logs(route.query)
                    if path == '/api/report':
                        return self._report(route.query)
                    if path == '/api/reports':
                        return self._reports_list()
                    if path == '/healthz':
                        return self._send(200, {'ok': True, 'service': 'c26-test-hub',
                                                'schema': SCHEMA, 'version': __version__,
                                                'motion_enabled': False,
                                                'hardware_io': False})
                    if path == '/api/module-status':
                        return self._module_status(route.query)
                    if path == '/api/diagnostics':
                        return self._diagnostics()
                    if path in ('/calibration/hand-eye', '/calibration/hand-eye/'):
                        return self._send(200, hand_eye_page.hand_eye_page().encode('utf-8'), 'text/html')
                    if path == '/api/hand-eye/state':
                        return self._send(200, hub.hand_eye_service().state())
                    if path == '/api/hand-eye/preview':
                        jpeg = hub.hand_eye_service().preview_jpeg()
                        if not jpeg:
                            return self._send(404, {'error': 'no_preview_yet'})
                        return self._send(200, jpeg, 'image/jpeg')
                    if path.startswith('/tests/'):
                        return self._subpage(path)
                    if path.startswith('/static/'):
                        return self._static(path)
                except PermissionError as exc:
                    return self._send(403, {'error': str(exc)})
                except ValueError as exc:
                    return self._send(400, {'error': str(exc)})
                return self._send(404, {'error': 'not found'})

            def do_POST(self):
                if not self._host_ok():
                    return self._send(403, {'error': 'bad_host'})
                path = urlparse(self.path).path
                if not self._same_origin():
                    return self._send(403, {'error': 'cross_origin'})
                if path == '/api/portal':
                    # Read-only linkage: there is no POST route at all, so every
                    # body shape is refused here before a body is even parsed.
                    return self._send(404, {'error': 'not found'})
                try:
                    body = self._read_json()
                except ValueError as exc:
                    return self._send(400, {'error': str(exc)})
                if path == '/api/session':
                    return self._session()
                if path.startswith('/api/hand-eye/'):
                    try:
                        return self._hand_eye_post(path, body)
                    except PermissionError as exc:
                        return self._send(403, {'error': str(exc)})
                    except ValueError as exc:
                        return self._send(400, {'error': str(exc)})
                    except RuntimeError as exc:
                        return self._send(503, {'error': str(exc)})
                if path.startswith('/tests/'):
                    try:
                        return self._subpage_post(path, body)
                    except PermissionError as exc:
                        return self._send(403, {'error': str(exc)})
                    except ValueError as exc:
                        return self._send(400, {'error': str(exc)})
                if path in ('/api/start', '/api/stop', '/api/detect', '/api/replay',
                            '/api/stress/start', '/api/stress/cancel'):
                    try:
                        return self._control(path, body)
                    except PermissionError as exc:
                        return self._send(403, {'error': str(exc)})
                    except ValueError as exc:
                        return self._send(400, {'error': str(exc)})
                    except RuntimeError as exc:
                        return self._send(503, {'error': str(exc)})
                return self._send(404, {'error': 'not found'})

            # -- page handlers ----------------------------------------
            def _home(self):
                page = pages.home_page(hub.module_rows(),
                                       hub.portal_cards(self._request_host()))
                return self._send(200, page.encode('utf-8'), 'text/html')

            def _static(self, path):
                name = path[len('/static/'):]
                if '/' in name or '\\' in name or not name:
                    return self._send(404, {'error': 'not found'})
                target = (hub.static_dir / name).resolve()
                if not target.is_relative_to(hub.static_dir.resolve()) \
                        or not target.is_file():
                    return self._send(404, {'error': 'not found'})
                kind = mimetypes.guess_type(str(target))[0] or 'application/octet-stream'
                return self._send(200, target.read_bytes(), kind)

            def _split_module(self, path):
                parts = [p for p in path[len('/tests/'):].split('/') if p]
                if not parts:
                    raise ValueError('module required')
                module = catalog.module(parts[0])
                return module, parts[1:]

            def _subpage(self, path):
                """``/tests/<module>/`` plus ``/tests/<module>/<asset>``.

                The hub page itself is generated. Allow-listed assets (the
                operator page, ``/state``, ``/frame``, ...) are proxied from the
                module's own loopback listener, so the browser only ever talks to
                port 8100 and never learns a Pi port it could type.
                """
                module, tail = self._split_module(path)
                if not tail:
                    page = pages.module_page(module).encode('utf-8')
                    return self._send(200, page, 'text/html')
                asset = tail[0]
                if len(tail) > 1:
                    return self._send(404, {'error': 'not found'})
                try:
                    status, payload, kind = hub.proxy_call(
                        module, 'GET', asset, query=urlparse(self.path).query)
                except KeyError:
                    return self._send(404, {'error': 'not found'})
                except RuntimeError as exc:
                    return self._send(503, {'error': f'upstream unavailable: {exc}'})
                return self._send(status, payload, kind)

            def _subpage_post(self, path, body):
                module, tail = self._split_module(path)
                if len(tail) != 1:
                    return self._send(404, {'error': 'not found'})
                try:
                    status, payload, kind = hub.proxy_call(
                        module, 'POST', tail[0], body=body)
                except KeyError:
                    return self._send(404, {'error': 'not found'})
                except RuntimeError as exc:
                    return self._send(503, {'error': f'upstream unavailable: {exc}'})
                return self._send(status, payload, kind)

            def _diagnostics(self):
                if hub.diagnostics is None:
                    return self._send(503, {'error': 'diagnostics not configured'})
                return self._send(200, hub.diagnostics.report())

            def _hand_eye_post(self, path, body):
                token = body.get('session')
                if not token:
                    raise PermissionError('missing_session')
                if not hub.sessions.valid(token):
                    raise PermissionError('bad_session')
                svc = hub.hand_eye_service()
                action = path[len('/api/hand-eye/'):]
                if action == 'detect':
                    return self._send(200, svc.detect(
                        board_type=body.get('board_type'),
                        pitch_mm=body.get('pitch_mm'),
                        square_mm=body.get('square_mm'),
                        marker_ratio=body.get('marker_ratio'),
                    ))
                if action == 'sample':
                    return self._send(200, svc.add_sample(
                        mode=body.get('mode'),
                        split=body.get('split', 'train'),
                        x_mm=body.get('x_mm', 0.0),
                        y_mm=body.get('y_mm', 0.0),
                        z_mm=body.get('z_mm', 0.0),
                        roll_deg=body.get('roll_deg', 0.0),
                        pitch_deg=body.get('pitch_deg', 0.0),
                        yaw_deg=body.get('yaw_deg', 0.0),
                        note=body.get('note', ''),
                        redetect=bool(body.get('redetect', False)),
                        board_type=body.get('board_type'),
                        pitch_mm=body.get('pitch_mm'),
                        square_mm=body.get('square_mm'),
                    ))
                if action == 'toggle-split':
                    return self._send(200, svc.toggle_split(body.get('id')))
                if action == 'delete':
                    return self._send(200, svc.delete_sample(body.get('id')))
                if action == 'solve':
                    return self._send(200, svc.solve(mode=body.get('mode')))
                if action == 'reset':
                    return self._send(200, svc.reset_session(mode=body.get('mode')))
                return self._send(404, {'error': 'not found'})

            # -- read APIs --------------------------------------------
            def _module_status(self, query):
                module_id = (parse_qs(query).get('module') or [''])[0]
                return self._send(200, hub.services.status(module_id))

            def _logs(self, query):
                params = parse_qs(query)
                module_id = (params.get('module') or [''])[0]
                raw = (params.get('lines') or ['200'])[0]
                try:
                    lines = int(raw)
                except ValueError:
                    raise ValueError('lines must be an integer') from None
                if not 1 <= lines <= 1000:
                    raise ValueError('lines must be within 1..1000')
                try:
                    text = hub.services.logs(module_id, lines)
                except RuntimeError as exc:
                    return self._send(503, {'error': str(exc)})
                return self._send(200, text.encode('utf-8'), 'text/plain')

            def _reports_list(self):
                root = hub.reports.resolve()
                items = []
                if root.is_dir():
                    for path in root.iterdir():
                        if not path.is_file():
                            continue
                        name = path.name
                        if name.startswith('.') or not name.endswith(REPORT_SUFFIXES):
                            continue
                        try:
                            stat = path.stat()
                        except OSError:
                            continue
                        items.append({
                            'name': name,
                            'bytes': stat.st_size,
                            'mtime_utc': time.strftime(
                                '%Y-%m-%dT%H:%M:%SZ', time.gmtime(stat.st_mtime)),
                            '_mtime': stat.st_mtime,
                        })
                items.sort(key=lambda row: row['_mtime'], reverse=True)
                for row in items:
                    row.pop('_mtime', None)
                return self._send(200, {'reports': items[:50]})

            def _report(self, query):
                name = (parse_qs(query).get('name') or [''])[0]
                if not name or '/' in name or '\\' in name or name.startswith('.'):
                    raise ValueError('invalid report name')
                if not name.endswith(REPORT_SUFFIXES):
                    raise ValueError('report type is not allow-listed')
                target = (hub.reports / name).resolve()
                if not target.is_relative_to(hub.reports.resolve()) or not target.is_file():
                    return self._send(404, {'error': 'report not found'})
                return self._send(200, target.read_bytes(),
                                  mimetypes.guess_type(str(target))[0]
                                  or 'application/octet-stream',
                                  {'Content-Disposition':
                                   f'attachment; filename="{name}"'})

            # -- control ----------------------------------------------
            def _session(self):
                token = hub.sessions.issue()
                return self._send(200, {'session': token,
                                        'modules': [m.id for m in catalog.MODULES],
                                        'motion_enabled': False})

            def _control(self, path, body):
                token = body.get('session')
                if not token:
                    raise PermissionError('missing_session')
                if not hub.sessions.valid(token):
                    raise PermissionError('bad_session')
                if set(body) - {'session', 'module', 'options'}:
                    raise ValueError('unexpected field in control request')
                module_id = body.get('module')
                module = catalog.module(module_id)
                if path == '/api/start':
                    result = hub.services.start(module.id)
                    code = 409 if result['result'] == 'conflict' else 200
                    return self._send(code, result)
                if path == '/api/stop':
                    return self._send(200, hub.services.stop(module.id))
                panel = hub.panels.get(module.id)
                if path == '/api/detect':
                    if module.id != 'detector':
                        raise ValueError('this module has no inference action')
                    if panel is None:
                        return self._send(503, {'error': 'detector_not_available'})
                    return self._send(200, panel.detect())
                if path == '/api/replay':
                    if module.id != 'arm':
                        raise ValueError('this module has no replay action')
                    if panel is None:
                        return self._send(503, {'error': 'arm_not_available'})
                    options = body.get('options') or {}
                    return self._send(200, panel.run(ticks=options.get('ticks', 300),
                                                     threads=options.get('threads', 2)))
                if path == '/api/stress/start':
                    if module.id != 'stress':
                        raise ValueError('this module has no stress action')
                    if panel is None:
                        return self._send(503, {'error': 'stress_not_available'})
                    options = body.get('options') or {}
                    return self._send(200, panel.start(options.get('model'),
                                                       options.get('duration_s')))
                if path == '/api/stress/cancel':
                    if module.id != 'stress':
                        raise ValueError('this module has no stress action')
                    if panel is None:
                        return self._send(503, {'error': 'stress_not_available'})
                    return self._send(200, panel.cancel())
                return self._send(404, {'error': 'not found'})

        return Handler


def make_hub(**kwargs):
    return Hub(**kwargs)


def serve(hub, *, poll_interval=.05):
    server = hub.server()
    try:
        server.serve_forever(poll_interval=poll_interval)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def wait_until_healthy(host, port, timeout=30.0, clock=time.monotonic, sleep=time.sleep):
    from urllib.request import ProxyHandler, build_opener
    opener = build_opener(ProxyHandler({}))
    deadline = clock() + timeout
    while clock() < deadline:
        try:
            with opener.open(f'http://{host}:{port}/healthz', timeout=2) as response:
                if response.status == 200:
                    json.loads(response.read())
                    return True
        except Exception:                                  # noqa: BLE001
            pass
        sleep(.25)
    return False
