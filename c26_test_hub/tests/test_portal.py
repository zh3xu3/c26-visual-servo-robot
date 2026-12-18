"""Read-only portal linkage: 8095 / 8099 healthz cards on the 8100 home page.

The hub links to two *separate* supervised consoles (the 8095 arm station and
the 8099 auto-grasp station). This suite proves the linkage can never become a
control path:

* ``/api/portal`` is a GET that answers 200 even when a console is offline;
* ``POST /api/portal`` is a 404 — there is no write route to proxy;
* the probe is one ``GET /healthz`` to a *fixed* loopback port, and the browser
  cannot choose a host, a port or a body;
* the hub stays powerless: ``motion_enabled=False`` / ``hardware_io=False``.

Every probe here is injected or answered by a local stub listener, so the suite
never touches the Pi, a serial port or a real console.
"""
import ast
import contextlib
import inspect
import json
import socket
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from c26_test_hub import catalog, pages
from c26_test_hub import server as hub_server
from c26_test_hub.server import (PORTAL_CONSOLES, Hub, make_hub,
                                 probe_portal_console, portal_link_host)
from c26_test_hub.services import ServiceManager

PACKAGE = Path(__file__).resolve().parents[1]
PORTS = {console.id: console.port for console in PORTAL_CONSOLES}
CONSOLE_KEYS = {'id', 'title', 'port', 'url', 'state', 'http_status',
                'healthz', 'error'}
#: The exact healthz contracts published by the two consoles.
ARM_HEALTHZ = {'ok': True, 'hardware_mode': False, 'unlocked': False}
GRASP_HEALTHZ = {'ok': True, 'port': 8099, 'running': True,
                 'motion_enabled': False, 'unlocked': False}


# --- fixtures ---------------------------------------------------------
def online_probe(console):
    payload = ARM_HEALTHZ if console.port == 8095 else GRASP_HEALTHZ
    return {'state': 'online', 'http_status': 200,
            'healthz': dict(payload), 'error': None}


def offline_probe(console):
    return {'state': 'offline', 'http_status': None, 'healthz': None,
            'error': 'not reachable: connection refused'}


def raising_probe(console):
    raise RuntimeError('probe exploded')


def build_hub(tmp_path, recorder, probe=online_probe):
    services = ServiceManager(
        recorder,
        port_probe=lambda module: False,
        health_probe=lambda module: True,
        clock=lambda: 1000.0, sleep=lambda s: None, wait_s=.01,
    )
    hub = make_hub(services=services, panels={}, host='127.0.0.1', port=0,
                   reports=tmp_path / 'reports', portal_probe=probe)
    server = hub.server()
    thread = threading.Thread(target=server.serve_forever,
                              kwargs={'poll_interval': .02}, daemon=True)
    thread.start()
    return hub, server, thread, f'http://127.0.0.1:{server.server_port}'


@contextlib.contextmanager
def running_hub(tmp_path, recorder, probe=online_probe):
    _hub, server, thread, base = build_hub(tmp_path, recorder, probe)
    try:
        yield base
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


@pytest.fixture
def hub(tmp_path, recorder):
    with running_hub(tmp_path, recorder) as base:
        yield base


class _StubHealthz(BaseHTTPRequestHandler):
    """A local stand-in for one console's ``/healthz`` endpoint."""

    protocol_version = 'HTTP/1.1'
    status = 200
    payload = b'{"ok": true}'

    def log_message(self, *args):
        return

    def do_GET(self):
        self.send_response(self.status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(self.payload)))
        self.end_headers()
        self.wfile.write(self.payload)


@pytest.fixture
def healthz_listener():
    servers = []

    def _start(*, status=200, payload=b'{"ok": true}'):
        handler = type('StubHealthz', (_StubHealthz,),
                       {'status': status, 'payload': payload})
        server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever,
                         kwargs={'poll_interval': .02}, daemon=True).start()
        servers.append(server)
        return server.server_port

    yield _start
    for server in servers:
        server.shutdown()
        server.server_close()


# --- HTTP helpers -----------------------------------------------------
def get(base, path, headers=None):
    request = urllib.request.Request(base + path)
    for key, value in (headers or {}).items():
        request.add_header(key, value)
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.status, response.read(), dict(response.headers)
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read(), dict(exc.headers)


def post(base, path, payload, headers=None):
    data = json.dumps(payload).encode('utf-8')
    request = urllib.request.Request(base + path, data=data, method='POST')
    request.add_header('Content-Type', 'application/json')
    for key, value in (headers or {}).items():
        request.add_header(key, value)
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read() or b'{}')


def _server_port(base):
    return base.rsplit(':', 1)[1]


# --- /api/portal contract --------------------------------------------
def test_api_portal_lists_both_consoles_read_only(hub):
    code, body, headers = get(hub, '/api/portal')
    assert code == 200
    assert headers['Content-Type'].startswith('application/json')
    assert headers['Cache-Control'] == 'no-store'
    payload = json.loads(body)

    # The hub never gains an actuator through this feature.
    assert payload['motion_enabled'] is False
    assert payload['hardware_io'] is False

    consoles = payload['consoles']
    assert [row['id'] for row in consoles] == ['arm_supervised', 'auto_grasp']
    for row in consoles:
        assert set(row) == CONSOLE_KEYS, row
        assert row['state'] == 'online'
        assert row['http_status'] == 200
        assert row['error'] is None
        assert row['url'] == f'http://127.0.0.1:{row["port"]}/'
    assert {row['id']: row['port'] for row in consoles} == {
        'arm_supervised': 8095, 'auto_grasp': 8099}

    arm, grasp = consoles
    assert arm['title'] == '受监督机械臂台'
    assert arm['healthz'] == ARM_HEALTHZ
    assert arm['healthz']['unlocked'] is False
    assert 'hardware_mode' in arm['healthz']
    assert 'motion_enabled' not in arm['healthz']      # 8095 has no such field
    assert grasp['title'] == '全自动寻块抓取台'
    assert grasp['healthz'] == GRASP_HEALTHZ
    for key in ('unlocked', 'motion_enabled', 'running'):
        assert key in grasp['healthz']
    assert grasp['healthz']['motion_enabled'] is False


def test_portal_cards_keep_the_catalogue_and_legacy_routes_intact(hub):
    """The portal config is additive: catalogue ids/ports/routes are untouched."""
    code, body, _ = get(hub, '/api/portal')
    ids = {row['id'] for row in json.loads(body)['consoles']}
    assert ids.isdisjoint(catalog.MODULE_IDS)
    for module in catalog.MODULES:
        assert module.id not in ids
    # The legacy module routes still exist and still are not portal consoles.
    code, body, _ = get(hub, '/api/modules')
    assert code == 200
    modules = json.loads(body)
    assert modules['motion_enabled'] is False
    assert modules['hardware_io'] is False
    code, body, _ = get(hub, '/tests/chassis/')
    assert code == 200
    assert '轮组测试' in body.decode('utf-8')


def test_api_portal_follows_the_host_header_for_jump_links(hub):
    port = _server_port(hub)
    _, body, _ = get(hub, '/api/portal', headers={'Host': f'localhost:{port}'})
    urls = {row['id']: row['url'] for row in json.loads(body)['consoles']}
    assert urls == {'arm_supervised': 'http://localhost:8095/',
                    'auto_grasp': 'http://localhost:8099/'}

    _, body, _ = get(hub, '/api/portal', headers={'Host': f'[::1]:{port}'})
    urls = {row['id']: row['url'] for row in json.loads(body)['consoles']}
    assert urls == {'arm_supervised': 'http://[::1]:8095/',
                    'auto_grasp': 'http://[::1]:8099/'}

    # A hostile Host header is refused before the page or JSON can echo it.
    code, _, _ = get(hub, '/api/portal',
                     headers={'Host': 'attacker.example:8100'})
    assert code == 403


def test_browser_cannot_choose_the_probed_host_or_port(tmp_path, recorder):
    probed = []

    def recording_probe(console):
        probed.append(console.port)
        return online_probe(console)

    with running_hub(tmp_path, recorder, recording_probe) as base:
        code, body, _ = get(
            base, '/api/portal?host=evil.example&port=9999&module=chassis')
        assert code == 200
        payload = json.loads(body)
        assert sorted(probed) == [8095, 8099]
        assert {row['port'] for row in payload['consoles']} == {8095, 8099}
        assert 'evil.example' not in body.decode('utf-8')
        for row in payload['consoles']:
            assert row['url'] == f'http://127.0.0.1:{row["port"]}/'


def test_offline_console_degrades_to_offline_without_failing_the_hub(
        tmp_path, recorder):
    def mixed_probe(console):
        if console.port == 8095:
            return offline_probe(console)
        return online_probe(console)

    with running_hub(tmp_path, recorder, mixed_probe) as base:
        code, body, _ = get(base, '/api/portal')
        assert code == 200                            # hub health is unaffected
        consoles = json.loads(body)['consoles']
        assert [row['state'] for row in consoles] == ['offline', 'online']
        offline = consoles[0]
        assert offline['healthz'] is None
        assert offline['http_status'] is None
        assert offline['error']
        assert consoles[1]['state'] == 'online'
        # The offline card still has a usable, fixed jump link.
        assert offline['url'] == 'http://127.0.0.1:8095/'
        # The hub page itself is still served.
        code, page, _ = get(base, '/')
        assert code == 200 and '/api/portal' in page.decode('utf-8')


def test_a_raising_probe_is_reported_as_error_not_a_500(tmp_path, recorder):
    with running_hub(tmp_path, recorder, raising_probe) as base:
        code, body, _ = get(base, '/api/portal')
        assert code == 200
        consoles = json.loads(body)['consoles']
        assert [row['state'] for row in consoles] == ['error', 'error']
        for row in consoles:
            assert row['healthz'] is None
            assert 'probe' in row['error'].lower()
        for path in ('/', '/healthz', '/api/modules'):
            assert get(base, path)[0] == 200


def test_post_api_portal_is_404_because_there_is_no_write_path(hub):
    for payload in ({}, {'session': 'x', 'module': 'chassis'},
                    {'session': 'x', 'action': 'jog', 'vx': 1}):
        code, body = post(hub, '/api/portal', payload)
        assert code == 404, payload
        assert body == {'error': 'not found'}
    # Every POST shape is refused before a body is parsed, including a
    # bodyless or malformed request: the path is GET-only.
    for data, kind in ((b'', 'application/json'),
                       (b'not json', 'application/json'),
                       (b'<xml/>', 'text/xml'),
                       (b'{}', 'text/plain')):
        request = urllib.request.Request(hub + '/api/portal', data=data,
                                         method='POST')
        request.add_header('Content-Type', kind)
        try:
            with urllib.request.urlopen(request, timeout=5) as response:
                code = response.status
        except urllib.error.HTTPError as exc:
            code = exc.code
        assert code == 404, (data, kind)
    # Only GET answers, and it never reports motion.
    code, body, _ = get(hub, '/api/portal')
    assert code == 200
    assert json.loads(body)['motion_enabled'] is False


def test_healthz_and_modules_keep_their_powerless_invariants(hub):
    code, body, _ = get(hub, '/healthz')
    assert code == 200
    payload = json.loads(body)
    assert payload['ok'] is True
    assert payload['motion_enabled'] is False
    assert payload['hardware_io'] is False
    assert payload['service'] == 'c26-test-hub'

    code, body, _ = get(hub, '/api/modules')
    modules = json.loads(body)
    assert modules['motion_enabled'] is False
    assert modules['hardware_io'] is False

    code, body, _ = get(hub, '/api/portal')
    portal = json.loads(body)
    assert portal['motion_enabled'] is False
    assert portal['hardware_io'] is False


# --- home page rendering ---------------------------------------------
def test_home_page_renders_the_portal_cards_and_jump_links(hub):
    code, body, headers = get(hub, '/')
    assert code == 200
    assert headers['Content-Type'].startswith('text/html')
    text = body.decode('utf-8')

    assert 'id="portal"' in text
    assert '8095' in text and '8099' in text
    assert '/api/portal' in text
    assert 'http://127.0.0.1:8095/' in text
    assert 'http://127.0.0.1:8099/' in text
    assert 'target="_blank"' in text
    assert 'rel="noopener noreferrer"' in text
    assert '受监督机械臂台' in text
    assert '全自动寻块抓取台' in text
    # The healthz fields each card can show, filled in by /api/portal.
    for marker in ('data-healthz="arm_supervised:hardware_mode"',
                   'data-healthz="arm_supervised:unlocked"',
                   'data-healthz="auto_grasp:running"',
                   'data-healthz="auto_grasp:motion_enabled"',
                   'data-healthz="auto_grasp:unlocked"'):
        assert marker in text, marker
    # Honest scope note: separate consoles, not part of the 8100 proxy.
    assert '不属于 8100' in text
    assert 'SSH 转发' in text
    # The existing module cards and their same-origin routes survive.
    assert 'data-module="chassis"' in text
    assert 'href="/tests/chassis/operator"' in text
    # The stage-0 state is "probing", never "online" before the probe answers.
    assert '探测中' in text


def test_home_page_portal_js_is_a_read_only_get(hub):
    _, body, _ = get(hub, '/')
    text = body.decode('utf-8')
    assert text.count('/api/portal') == 1
    fetch = text[text.index("fetch('/api/portal'"):][:200]
    assert fetch.startswith("fetch('/api/portal',{cache:'no-store'})")
    assert 'method' not in fetch                     # no verb, no body
    # Healthz values are written as text, never as markup.
    assert 'el.textContent=portalValue(' in text
    # No external asset may be pulled into a loopback-only page.
    assert '<script src' not in text
    assert 'cdn.' not in text.lower()


def test_portal_card_html_escapes_every_dynamic_value():
    hostile = {
        'id': 'x" onmouseover="alert(1)',
        'title': '<script>alert(1)</script>',
        'port': 8095,
        'summary': '<img src=x onerror=alert(1)>',
        'fields': ('ok"><b>',),
        'url': 'javascript:alert(1)',
    }
    card = pages._portal_card(hostile)
    assert '<script>alert(1)</script>' not in card
    assert 'onmouseover="alert(1)"' not in card
    assert '<img src=x' not in card
    assert 'javascript:alert(1)' not in card
    assert '&lt;script&gt;alert(1)&lt;/script&gt;' in card


# --- the default probe is a real, bounded read-only GET ---------------
def test_default_probe_reads_the_healthz_contract(healthz_listener):
    port = healthz_listener(payload=json.dumps(ARM_HEALTHZ).encode('utf-8'))
    record = probe_portal_console(SimpleNamespace(port=port))
    assert record == {'state': 'online', 'http_status': 200,
                      'healthz': ARM_HEALTHZ, 'error': None}

    port = healthz_listener(payload=json.dumps(GRASP_HEALTHZ).encode('utf-8'))
    record = probe_portal_console(SimpleNamespace(port=port))
    assert record['state'] == 'online'
    assert record['healthz'] == GRASP_HEALTHZ


def test_default_probe_reports_a_broken_console_as_error(healthz_listener):
    port = healthz_listener(status=503, payload=b'{"ok": false}')
    record = probe_portal_console(SimpleNamespace(port=port))
    assert record['state'] == 'error'
    assert record['http_status'] == 503
    assert record['healthz'] is None
    assert 'HTTP 503' in record['error']

    for payload in (b'not json', b'[1, 2, 3]', b'{"ok": true, "unlocked": NaN}',
                    b'{"ok": true, "pad": "' + b'x' * 5000 + b'"}'):
        port = healthz_listener(payload=payload)
        record = probe_portal_console(SimpleNamespace(port=port))
        assert record['state'] == 'error', payload[:20]
        assert record['healthz'] is None
        assert record['error'], payload[:20]


def test_default_probe_is_offline_on_a_closed_port_without_raising():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    record = probe_portal_console(SimpleNamespace(port=port))
    assert record['state'] == 'offline'
    assert record['http_status'] is None
    assert record['healthz'] is None
    assert record['error']


def test_default_hub_probe_never_breaks_the_endpoint(tmp_path, recorder,
                                                     monkeypatch):
    """No injected probe: a closed console still yields 200, never a 503.

    The real default probe is pointed at a freshly closed ephemeral port so the
    check is deterministic and never touches a live console on the dev machine.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(('127.0.0.1', 0))
        closed_port = sock.getsockname()[1]
    console = hub_server.PortalConsole(
        'closed_console', '关闭的控制台', closed_port, '测试用只读端口', ('unlocked',))
    monkeypatch.setattr(hub_server, 'PORTAL_CONSOLES', (console,))

    services = ServiceManager(
        recorder, port_probe=lambda module: False, health_probe=lambda m: True,
        clock=lambda: 1000.0, sleep=lambda s: None, wait_s=.01)
    hub = make_hub(services=services, panels={}, host='127.0.0.1', port=0,
                   reports=tmp_path / 'reports')
    assert hub.portal_probe is probe_portal_console
    server = hub.server()
    thread = threading.Thread(target=server.serve_forever,
                              kwargs={'poll_interval': .02}, daemon=True)
    thread.start()
    try:
        base = f'http://127.0.0.1:{server.server_port}'
        code, body, _ = get(base, '/api/portal')
        assert code == 200
        payload = json.loads(body)
        assert payload['motion_enabled'] is False
        assert payload['hardware_io'] is False
        assert [row['port'] for row in payload['consoles']] == [closed_port]
        assert payload['consoles'][0]['state'] == 'offline'
        assert payload['consoles'][0]['healthz'] is None
        # The home page and its other read APIs stay healthy as well.
        assert get(base, '/')[0] == 200
        assert get(base, '/healthz')[0] == 200
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


# --- static guarantees: GET-only, no proxy, no hardware action --------
def _route_literals(method):
    tree = ast.parse((PACKAGE / 'server.py').read_text(encoding='utf-8'))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == method:
            return {n.value for n in ast.walk(node)
                    if isinstance(n, ast.Constant)
                    and isinstance(n.value, str)}
    raise AssertionError(f'handler {method} not found')


def _portal_branches():
    """Every ``if path == '/api/portal':`` branch in the handler."""
    tree = ast.parse((PACKAGE / 'server.py').read_text(encoding='utf-8'))
    branches = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.If) or not node.body:
            continue
        test = node.test
        if not (isinstance(test, ast.Compare) and isinstance(test.left, ast.Name)
                and test.left.id == 'path' and len(test.comparators) == 1):
            continue
        comparator = test.comparators[0]
        if isinstance(comparator, ast.Constant) \
                and comparator.value == '/api/portal':
            branches.append(node)
    return branches


def test_portal_route_is_get_only():
    assert '/api/portal' in _route_literals('do_GET')
    branches = _portal_branches()
    sends = [ast.unparse(node.body[0]) for node in branches]
    assert len(sends) == 2, sends
    assert any('_send(200' in send for send in sends), sends


def test_post_portal_is_an_immediate_404_with_no_despatch():
    """POST may *refuse* the portal path, but must never route it anywhere."""
    refusals = [node for node in _portal_branches()
                if '_send(404' in ast.unparse(node.body[0])]
    assert len(refusals) == 1, 'exactly one POST guard must answer 404'
    assert len(refusals[0].body) == 1, 'the guard must do nothing else'
    text = ast.unparse(refusals[0])
    for banned in ('proxy_call', 'hub.services', '_control', '_subpage_post',
                   'hand_eye', 'sessions', 'motion'):
        assert banned not in text, banned


def test_the_probe_is_one_bounded_read_only_get():
    source = inspect.getsource(probe_portal_console)
    assert '/healthz' in source
    assert '.open(' in source                    # contract: opener.open(...)
    assert 'build_opener' in source
    assert 'timeout=timeout' in source
    assert 'http://127.0.0.1:' in source        # fixed host, never the request
    assert 'POST' not in source
    assert 'data=' not in source                 # never sends a body
    assert 'proxy.call' not in source and 'proxy_call' not in source


def test_portal_code_carries_no_write_or_motion_path():
    source = '\n'.join(inspect.getsource(obj) for obj in (
        hub_server.probe_portal_console, hub_server._portal_record,
        Hub.portal_state, Hub.portal_cards, hub_server.portal_link_host))
    for banned in ('serial', 'stm32', '$C26', 'jog', 'servo', 'unlock(',
                   'POST', 'proxy_call', 'proxy.call', 'data='):
        assert banned not in source, banned


def test_the_consoles_are_additive_config_not_catalogue_modules():
    assert [console.port for console in PORTAL_CONSOLES] == [8095, 8099]
    ids = {console.id for console in PORTAL_CONSOLES}
    assert ids.isdisjoint(catalog.MODULE_IDS)
    assert ids == {'arm_supervised', 'auto_grasp'}
    # The hub still knows exactly one catalogue, and 8100 is still its port.
    assert catalog.HUB_PORT == 8100
    assert catalog.module('chassis').port == 8099   # untouched legacy backend


def test_portal_link_host_only_ever_returns_a_loopback_name():
    assert portal_link_host('127.0.0.1:8100') == '127.0.0.1'
    assert portal_link_host('localhost:8100') == 'localhost'
    assert portal_link_host('[::1]:8100') == '[::1]'
    for hostile in ('attacker.example:8100', 'evil/../x', '[not-ipv6]',
                    'a b', '', None, '127.0.0.1.evil.example:8100'):
        assert portal_link_host(hostile) == '127.0.0.1', hostile
