"""Hub HTTP surface: single entry, module prefixes, session and origin gates."""
import json
import threading
import urllib.error
import urllib.request

import pytest

from c26_test_hub import catalog
from c26_test_hub.server import Hub, make_hub
from c26_test_hub.services import ServiceManager


class Stub:
    """Minimal module panel used to prove routing without side effects."""

    def __init__(self, module, **payload):
        self.module = module
        self.payload = payload

    def status(self):
        return dict(self.payload, module=self.module.id)


def build(tmp_path, recorder, *, busy=(), panels=None, port=0):
    services = ServiceManager(
        recorder,
        port_probe=lambda module: module.port in set(busy),
        health_probe=lambda module: True,
        clock=lambda: 1000.0, sleep=lambda s: None, wait_s=0.01,
    )
    panels = panels or {
        'camera': Stub(catalog.module('camera'), ok=True, width=640, height=480),
        'chassis': Stub(catalog.module('chassis'), locked=True),
    }
    hub = make_hub(services=services, panels=panels, host='127.0.0.1', port=port,
                   reports=tmp_path / 'reports')
    server = hub.server()
    thread = threading.Thread(target=server.serve_forever,
                              kwargs={'poll_interval': 0.02}, daemon=True)
    thread.start()
    base = f'http://127.0.0.1:{server.server_port}'
    return base, services, server, thread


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


@pytest.fixture
def hub(tmp_path, recorder):
    base, services, server, thread = build(tmp_path, recorder)
    try:
        yield base, services, tmp_path
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_home_lists_every_module_with_state(hub):
    base, services, _ = hub
    code, body, headers = get(base, '/')
    assert code == 200
    assert headers['Content-Type'].startswith('text/html')
    text = body.decode('utf-8')
    for module in catalog.MODULES:
        assert f'data-module="{module.id}"' in text
    assert '/tests/chassis/' in text
    assert '8100' in text


def test_home_json_is_machine_readable(hub):
    base, _, _ = hub
    code, body, _ = get(base, '/api/modules')
    assert code == 200
    payload = json.loads(body)
    ids = [row['id'] for row in payload['modules']]
    assert ids == [m.id for m in catalog.MODULES]
    for row in payload['modules']:
        assert row['state'] in {'external', 'running', 'stopped', 'fault',
                                'conflict', 'embedded', 'unknown'}
        assert row['port'] == catalog.module(row['id']).port
    assert payload['motion_enabled'] is False


def test_module_subpage_is_served_from_the_same_origin(hub):
    base, _, _ = hub
    for module in catalog.MODULES:
        code, body, headers = get(base, f'/tests/{module.id}/')
        assert code == 200, module.id
        text = body.decode('utf-8')
        assert module.title in text
        assert headers['Cache-Control'] == 'no-store'
        assert headers['X-Frame-Options'] == 'DENY'
        assert '<iframe' not in text, f'{module.id} must not embed blocked iframe'
        assert f'/tests/{module.id}/{module.id}/' not in text
        assert f'href="{module.path}/operator"' not in text
    _, chassis_body, _ = get(base, '/tests/chassis/')
    assert 'href="/tests/chassis/operator"' in chassis_body.decode('utf-8')
    _, capture_body, _ = get(base, '/tests/capture/')
    assert 'href="/tests/capture/operator"' in capture_body.decode('utf-8')
    _, camera_body, _ = get(base, '/tests/camera/')
    camera_text = camera_body.decode('utf-8')
    assert '/tests/camera/frame' in camera_text
    assert 'camera/operator' not in camera_text


def test_unknown_module_subpage_is_404_not_a_proxy(hub):
    base, _, _ = hub
    for path in ('/tests/nope/', '/tests/../etc/passwd', '/tests/chassis/../../x'):
        code, body, _ = get(base, path)
        assert code in (400, 404)


def test_start_requires_a_valid_session(hub):
    base, services, _ = hub
    code, payload = post(base, '/api/start', {'module': 'detector'})
    assert code == 403
    assert payload['error'] == 'missing_session'
    assert services is not None


def test_wrong_or_stale_session_is_refused(hub):
    base, _, _ = hub
    code, payload = post(base, '/api/start',
                         {'module': 'detector', 'session': 'deadbeef' * 4})
    assert code == 403
    assert payload['error'] == 'bad_session'


def test_session_endpoint_issues_and_rotates_the_token(hub):
    base, _, _ = hub
    code, first = post(base, '/api/session', {})
    assert code == 200 and len(first['session']) >= 32
    code, second = post(base, '/api/session', {})
    assert second['session'] != first['session']
    code, payload = post(base, '/api/start',
                         {'module': 'detector', 'session': first['session']})
    assert code == 403 and payload['error'] == 'bad_session'


def test_start_with_the_current_session_starts_and_is_idempotent(hub):
    base, services, _ = hub
    _, session = post(base, '/api/session', {})
    token = session['session']
    code, payload = post(base, '/api/start', {'module': 'detector', 'session': token})
    assert code == 200 and payload['result'] == 'started'
    code, again = post(base, '/api/start', {'module': 'detector', 'session': token})
    assert code == 200 and again['result'] == 'already_running'


def test_cross_origin_control_is_refused(hub):
    base, _, _ = hub
    _, session = post(base, '/api/session', {})
    code, payload = post(
        base, '/api/start',
        {'module': 'detector', 'session': session['session']},
        headers={'Origin': 'http://evil.example'})
    assert code == 403
    assert payload['error'] == 'cross_origin'


def test_unknown_action_and_module_are_rejected_without_side_effects(hub, recorder):
    base, _, _ = hub
    _, session = post(base, '/api/session', {})
    token = session['session']
    code, payload = post(base, '/api/exec', {'module': 'detector', 'session': token})
    assert code == 404
    code, payload = post(base, '/api/start', {'module': 'rm -rf /', 'session': token})
    assert code == 400
    assert recorder.start_count == 0


def test_port_conflict_is_surfaced_with_409_and_keeps_the_process(hub, recorder):
    base, services, _ = hub
    services.port_probe = lambda module: module.port == 8098
    _, session = post(base, '/api/session', {})
    code, payload = post(base, '/api/start',
                         {'module': 'detector', 'session': session['session']})
    assert code == 409
    assert payload['result'] == 'conflict'
    assert recorder.start_count == 0


def test_logs_are_clamped_and_scoped_to_a_module(hub, recorder):
    base, _, _ = hub
    code, body, _ = get(base, '/api/logs?module=detector&lines=40')
    assert code == 200
    assert body.decode('utf-8') == 'log line\n'
    code, body, _ = get(base, '/api/logs?module=detector&lines=999999')
    assert code == 400


def test_report_download_is_allow_listed(hub, recorder):
    base, _, tmp = hub
    folder = tmp / 'reports'
    folder.mkdir(exist_ok=True)
    (folder / 'detector-smoke.json').write_text('{"ok": true}', encoding='utf-8')
    code, body, headers = get(base, '/api/report?name=detector-smoke.json')
    assert code == 200
    assert json.loads(body) == {'ok': True}
    assert 'attachment' in headers.get('Content-Disposition', '')
    for bad in ('../etc/passwd', '/etc/passwd', 'detector-smoke.json.bak',
                'runtime.json', ''):
        code, _, _ = get(base, f'/api/report?name={bad}')
        assert code in (400, 404)
    (folder / '.hidden.json').write_text('{}', encoding='utf-8')
    (folder / 'ignore.bin').write_bytes(b'abc')
    code, body, _ = get(base, '/api/reports')
    assert code == 200
    names = [row['name'] for row in json.loads(body)['reports']]
    assert names == ['detector-smoke.json']


def test_web_ux_improvements_on_home_camera_and_detector(hub):
    base, _, _ = hub
    _, home_body, _ = get(base, '/')
    home_text = home_body.decode('utf-8')
    assert 'href="/tests/chassis/operator"' in home_text
    assert 'href="/tests/capture/operator"' in home_text
    assert 'data-start="camera"' not in home_text
    assert 'data-start="diagnostics"' not in home_text
    assert 'data-start="chassis"' in home_text
    assert "d.error==='bad_session'" in home_text
    assert '/api/reports' in home_text

    _, cam_body, _ = get(base, '/tests/camera/')
    cam_text = cam_body.decode('utf-8')
    assert 'last_frame_age_s' in cam_text
    assert 'last_error' in cam_text

    _, det_body, _ = get(base, '/tests/detector/')
    det_text = det_body.decode('utf-8')
    assert 'id="det_canvas"' in det_text
    assert '0 框' in det_text


def test_health_endpoint_is_local_and_minimal(hub):
    base, _, _ = hub
    code, body, _ = get(base, '/healthz')
    assert code == 200
    payload = json.loads(body)
    assert payload['ok'] is True
    assert payload['service'] == 'c26-test-hub'
    assert 'version' in payload


def test_host_header_allow_list_blocks_dns_rebinding(hub):
    base, _, _ = hub
    code, body, _ = get(base, '/healthz', headers={'Host': 'attacker.example'})
    assert code == 403


def test_hub_refuses_to_share_a_taken_port(tmp_path, recorder):
    """A second hub on an occupied port must fail loudly, never co-bind.

    On Windows ``SO_REUSEADDR`` would otherwise let it bind an address another
    listener already owns and split requests between the two processes.
    """
    first_base, _services, first_server, first_thread = build(tmp_path, recorder)
    try:
        second = Hub(services=ServiceManager(
            recorder, port_probe=lambda module: False,
            health_probe=lambda module: True, clock=lambda: 1000.0,
            sleep=lambda s: None, wait_s=.01),
            panels={}, host='127.0.0.1', port=first_server.server_port,
            reports=tmp_path / 'reports2')
        with pytest.raises(OSError) as excinfo:
            second.server()
        assert 'cannot bind' in str(excinfo.value)
        # The first hub keeps serving the same port.
        code, body, _ = get(first_base, '/healthz')
        assert code == 200
        assert json.loads(body)['service'] == 'c26-test-hub'
    finally:
        first_server.shutdown()
        first_server.server_close()
        first_thread.join(timeout=2)
