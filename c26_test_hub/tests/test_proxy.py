"""Same-origin proxy: only allow-listed routes reach a module listener."""
import pytest

from c26_test_hub import catalog, proxy


def test_every_catalogue_module_has_a_proxy_table():
    for module in catalog.MODULES:
        if module.kind == 'embedded':
            assert module.id not in proxy.ROUTES
            continue
        assert module.id in proxy.ROUTES, module.id
        table = proxy.ROUTES[module.id]
        assert table['get'], module.id


def test_unknown_assets_and_modules_raise_keyerror():
    detector = catalog.module('detector')
    with pytest.raises(KeyError):
        proxy.upstream_path('detector', 'GET', 'shell')
    with pytest.raises(KeyError):
        proxy.upstream_path('detector', 'POST', 'status')
    with pytest.raises(KeyError):
        proxy.upstream_path('nope', 'GET', 'status')


def test_no_route_accepts_a_path_or_a_command():
    for module_id, table in proxy.ROUTES.items():
        for method in ('get', 'post'):
            for asset, path in table[method].items():
                assert '/' not in asset, (module_id, asset)
                assert asset == asset.strip()
                assert path.startswith('/')
                assert '..' not in path and '://' not in path
                assert ' ' not in path


def test_chassis_page_rewrite_is_applied_on_proxy(monkeypatch):
    """The operator page must be served with module-relative endpoints."""
    seen = {}

    class FakeResponse:
        status = 200
        headers = {'Content-Type': 'text/html; charset=utf-8'}

        def read(self):
            return b"<html><script>fetch('/state') fetch('/session') " \
                   b"fetch('/unlock') fetch('/jog') fetch('/stop')</script></html>"

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    class FakeOpener:
        def open(self, request, timeout=None):
            seen['url'] = request.full_url
            seen['headers'] = dict(request.header_items())
            return FakeResponse()

    monkeypatch.setattr(proxy, 'OPENER', FakeOpener())
    status, payload, kind = proxy.call(catalog.module('chassis'), 'GET', 'operator')
    text = payload.decode('utf-8')
    assert status == 200
    assert kind.startswith('text/html')
    assert "'/state'" not in text and "'state'" in text
    assert seen['url'].endswith(':8099/')
    # The accepted server validates these two headers; the proxy sets them.
    lowered = {k.lower(): v for k, v in seen['headers'].items()}
    assert lowered['host'] == '127.0.0.1:8099'
    assert lowered['origin'] == 'http://127.0.0.1:8099'


def test_upstream_status_is_passed_through(monkeypatch):
    """A 409 from the accepted server must stay a 409, not become 200 or 503."""
    from urllib.error import HTTPError

    class ConflictOpener:
        def open(self, request, timeout=None):
            raise HTTPError(request.full_url, 409, 'Conflict',
                            {'Content-Type': 'application/json'},
                            __import__('io').BytesIO(b'{"error": "stale session"}'))

    monkeypatch.setattr(proxy, 'OPENER', ConflictOpener())
    status, payload, kind = proxy.call(catalog.module('chassis'), 'POST', 'unlock',
                                       body={'owner': 'x'})
    assert status == 409
    assert b'stale session' in payload
    assert kind.startswith('application/json')


def test_upstream_failure_becomes_a_proxy_error(monkeypatch):
    class BrokenOpener:
        def open(self, request, timeout=None):
            raise OSError('connection refused')

    monkeypatch.setattr(proxy, 'OPENER', BrokenOpener())
    with pytest.raises(proxy.ProxyError):
        proxy.call(catalog.module('camera'), 'GET', 'status')


def test_camera_frame_proxy_strips_cache_buster_query(monkeypatch):
    seen = {}

    class FakeResponse:
        status = 200
        headers = {'Content-Type': 'image/jpeg'}

        def read(self):
            return b'\xff\xd8\xff\xd9'

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    class FakeOpener:
        def open(self, request, timeout=None):
            seen['url'] = request.full_url
            return FakeResponse()

    monkeypatch.setattr(proxy, 'OPENER', FakeOpener())
    status, payload, kind = proxy.call(
        catalog.module('camera'), 'GET', 'frame', query='t=123456789')
    assert status == 200
    assert kind == 'image/jpeg'
    assert payload.startswith(b'\xff\xd8')
    assert seen['url'] == 'http://127.0.0.1:8092/frame'
