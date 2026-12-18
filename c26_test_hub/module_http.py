"""A tiny JSON HTTP server shared by the managed module services.

Each managed unit runs one of these on its own loopback port. The hub is the only
entry the browser sees; these processes answer machine calls from the hub and
never accept control from anywhere else.
"""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MAX_BODY = 4096


def _reply(handler, code, payload, kind='application/json'):
    raw = payload if isinstance(payload, (bytes, bytearray)) else \
        json.dumps(payload, ensure_ascii=False, allow_nan=False).encode('utf-8')
    handler.send_response(code)
    handler.send_header('Content-Type', kind + '; charset=utf-8')
    handler.send_header('Cache-Control', 'no-store')
    handler.send_header('Content-Length', str(len(raw)))
    handler.end_headers()
    handler.wfile.write(raw)


class ModuleServer:
    """``routes`` maps ``(method, path)`` to a callable taking an optional body."""

    def __init__(self, *, routes, host='127.0.0.1', port=0, page=None):
        self.routes = dict(routes)
        self.host = host
        self.port = int(port)
        self.page = page
        self._server = None

    def server(self):
        if self._server is None:
            routes, page = self.routes, self.page

            class Handler(BaseHTTPRequestHandler):
                protocol_version = 'HTTP/1.1'

                def log_message(self, *args):
                    return

                def _dispatch(self, method):
                    from urllib.parse import urlparse
                    path = urlparse(self.path).path
                    if method == 'GET' and path == '/' and page is not None:
                        return _reply(self, 200, page.encode('utf-8'),
                                      'text/html; charset=utf-8')
                    handler = routes.get((method, path))
                    if handler is None:
                        return _reply(self, 404, {'error': 'not found'})
                    body = None
                    if method == 'POST':
                        length = int(self.headers.get('Content-Length', '0') or 0)
                        if not 0 < length <= MAX_BODY:
                            return _reply(self, 400, {'error': 'bad body size'})
                        try:
                            body = json.loads(self.rfile.read(length))
                        except (json.JSONDecodeError, UnicodeDecodeError):
                            return _reply(self, 400, {'error': 'malformed JSON'})
                        if not isinstance(body, dict):
                            return _reply(self, 400, {'error': 'JSON object required'})
                    try:
                        result = handler(body) if body is not None else handler()
                    except ValueError as exc:
                        return _reply(self, 400, {'error': str(exc)})
                    except RuntimeError as exc:
                        return _reply(self, 503, {'error': str(exc)})
                    return _reply(self, 200, result)

                def do_GET(self):
                    self._dispatch('GET')

                def do_POST(self):
                    self._dispatch('POST')

            self._server = ThreadingHTTPServer((self.host, self.port), Handler)
            self._server.daemon_threads = True
            self.port = self._server.server_port
        return self._server

    def serve_forever(self):
        server = self.server()
        print(json.dumps({'url': f'http://{self.host}:{self.port}/',
                          'motion_enabled': False}), flush=True)
        try:
            server.serve_forever(poll_interval=.05)
        finally:
            server.server_close()
        return 0
