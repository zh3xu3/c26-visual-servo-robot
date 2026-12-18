"""Same-origin proxies for module sub-pages.

Everything a browser loads stays on ``127.0.0.1:8100``. The hub forwards a
*closed* set of routes to ``127.0.0.1:<module port>``. The upstream host and
origin are rewritten only for the chassis operator page, whose accepted server
validates exactly those two headers; the hub has already enforced its own
Host allow-list and same-origin rule before forwarding.
"""
import json
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import ProxyHandler, Request, build_opener

OPENER = build_opener(ProxyHandler({}))

#: module id -> {'get': {asset: upstream path}, 'post': {...}}
ROUTES = {
    'camera': {
        'get': {'status': '/status', 'frame': '/frame'},
        'post': {},
    },
    'capture': {
        'get': {'operator': '/', 'status': '/status', 'frame': '/frame'},
        'post': {'capture': '/capture'},
    },
    'chassis': {
        'get': {'operator': '/', 'state': '/state'},
        'post': {'session': '/session', 'unlock': '/unlock',
                 'jog': '/jog', 'stop': '/stop'},
    },
    'detector': {
        'get': {'status': '/status'},
        'post': {'detect': '/detect'},
    },
    'arm': {
        'get': {'status': '/status'},
        'post': {'run': '/run'},
    },
    'stress': {
        'get': {'status': '/status'},
        'post': {'start': '/start', 'cancel': '/cancel'},
    },
}


class ProxyError(RuntimeError):
    pass


def _url_host(module):
    """The address the deployed service actually listens on.

    The 8092 camera producer binds loopback; the already-deployed 8097 capture
    page binds the Pi's Tailscale address. Both are local to the Pi and the
    browser still only ever reaches 8100.
    """
    return getattr(module, 'host', '127.0.0.1') or '127.0.0.1'


def upstream_path(module_id, method, asset):
    table = ROUTES.get(module_id, {}).get(method.lower(), {})
    if asset not in table:
        raise KeyError(asset)
    return table[asset]


def call(module, method, asset, *, body=None, query='', timeout=30):
    """Forward one allow-listed request.

    Returns ``(status, payload, content_type)``. The upstream status is passed
    through so the operator page sees the accepted server's own 409/400/503
    semantics instead of a flattened 200 or a generic proxy failure.
    """
    path = upstream_path(module.id, method, asset)
    # The already-deployed 8092 camera server matches exact '/frame' without
    # query parameters; drop browser cache-busting queries on that route only.
    if query and not (module.id == 'camera' and asset == 'frame'):
        path = f'{path}?{query}'
    data = None
    headers = {}
    if body is not None:
        data = json.dumps(body).encode('utf-8')
        headers['Content-Type'] = 'application/json'
    if module.id == 'chassis':
        # The accepted chassis server checks these two headers itself.
        headers['Host'] = f'127.0.0.1:{module.port}'
        headers['Origin'] = f'http://127.0.0.1:{module.port}'
    url = f'http://{_url_host(module)}:{module.port}{path}'
    request = Request(url, data=data, headers=headers, method=method.upper())
    try:
        with OPENER.open(request, timeout=timeout) as response:
            status = response.status
            payload = response.read()
            kind = response.headers.get(
                'Content-Type', 'application/octet-stream').split(';')[0].strip()
    except HTTPError as exc:                              # the upstream answered
        status = exc.code
        payload = exc.read()
        kind = exc.headers.get('Content-Type', 'application/json').split(';')[0].strip()
    except Exception as exc:                              # noqa: BLE001
        raise ProxyError(f'{module.id} upstream failed: {exc}') from None
    if module.id in ('chassis', 'capture') and asset == 'operator':
        # The pages were written for the module's own root; under
        # /tests/<module>/ their absolute API paths would hit the hub root.
        from .page_adapt import rewrite_paths
        payload = rewrite_paths(payload.decode('utf-8'), module.id).encode('utf-8')
    return status, payload, kind


def query_string(pairs):
    return urlencode(pairs)
