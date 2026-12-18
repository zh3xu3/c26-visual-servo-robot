"""End-to-end: the operator page through the hub stays same-origin and leased.

This runs the *real* chassis server (fake wire) on an ephemeral port and the real
hub on another, wiring the hub's proxy to that port. It proves the accepted page's
session/owner flow still works when the page is mounted under
``/tests/chassis/`` on port 8100, which is the only origin the browser sees.
"""
import json
import threading
import urllib.error
import urllib.request

import pytest

from c26_test_hub import catalog, proxy
from c26_test_hub.chassis import ChassisPanel
from c26_test_hub.server import Hub
from c26_test_hub.services import ServiceManager


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


@pytest.fixture
def wired(tmp_path, monkeypatch):
    clock = FakeClock()

    def fake_wire():
        from c26_isaac.control_link import MotionLink
        from chassis_power_web.demo_wire import DemoWire
        wire = DemoWire()
        # The link must share the test clock, otherwise its 20 Hz heartbeat and
        # 300 ms expiry are measured against wall time and never fire.
        link = MotionLink(wire, clock=clock, wheel_base=.225,
                          track_width=.205, max_speed=.3)
        fake_wire.wires.append((wire, link))
        return link

    fake_wire.wires = []
    panel = ChassisPanel(port=0, journal=tmp_path / 'chassis.jsonl',
                         clock=clock, fake_wire=fake_wire)
    panel_server = panel.server()
    panel_thread = threading.Thread(target=panel_server.serve_forever,
                                    kwargs={'poll_interval': .02}, daemon=True)
    panel_thread.start()
    port = panel_server.server_port

    real_call = proxy.call

    def redirected(module, method, asset, **kwargs):
        if module.id == 'chassis':
            from types import SimpleNamespace
            module = SimpleNamespace(id='chassis', port=port)
        return real_call(module, method, asset, **kwargs)
    services = ServiceManager(
        lambda argv, timeout=None: (_ for _ in ()).throw(AssertionError('no systemd')),
        port_probe=lambda p: p == port,
        health_probe=lambda module: True,
        clock=clock, sleep=lambda s: None, wait_s=.01)
    hub = Hub(services=services, panels={'chassis': panel},
              reports=tmp_path / 'reports', proxy_call=redirected,
              host='127.0.0.1', port=0)
    hub_server = hub.server()
    hub_thread = threading.Thread(target=hub_server.serve_forever,
                                  kwargs={'poll_interval': .02}, daemon=True)
    hub_thread.start()
    base = f'http://127.0.0.1:{hub_server.server_port}'
    try:
        yield base, clock, panel
    finally:
        hub_server.shutdown()
        hub_server.server_close()
        hub_thread.join(timeout=2)
        panel_server.shutdown()
        panel_server.server_close()
        panel_thread.join(timeout=2)
        panel.controller.close()


def post(base, path, payload):
    request = urllib.request.Request(base + path,
                                     data=json.dumps(payload).encode('utf-8'),
                                     method='POST')
    request.add_header('Content-Type', 'application/json')
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read() or b'{}')


def get_json(base, path):
    with urllib.request.urlopen(base + path, timeout=10) as response:
        return response.status, json.loads(response.read())


def test_chassis_page_is_served_with_relative_endpoints(wired):
    base, _, _ = wired
    with urllib.request.urlopen(base + '/tests/chassis/operator', timeout=10) as response:
        text = response.read().decode('utf-8')
    assert "'/state'" not in text
    assert "'state'" in text
    assert '\u5047\u4e32\u53e3' in text


def test_real_page_flow_under_the_hub_prefix(wired):
    base, clock, panel = wired
    code, session = post(base, '/tests/chassis/session', {})
    assert code == 200
    owner = session['owner']
    assert len(owner) >= 32
    assert session['locked'] is True
    assert session['mode_label'] == 'fake_serial'

    code, payload = post(base, '/tests/chassis/unlock',
                         {'owner': owner, 'tethered_confirmed': True,
                          'power_cutoff_confirmed': True})
    assert code == 200
    grant = payload['grant']
    assert payload['locked'] is False

    code, payload = post(base, '/tests/chassis/jog', {
        'owner': owner, 'grant': grant, 'request_id': 'req-1',
        'direction': 'forward', 'sequence': 1, 'phase': 'start'})
    assert code == 200
    assert payload['accepted'] is True

    # The page keeps the lease alive every 60 ms; the backend enforces the
    # 150 ms gap and the 500 ms hold cap, so the test must do the same.
    for sequence in range(2, 8):
        clock.advance(0.04)
        code, payload = post(base, '/tests/chassis/jog', {
            'owner': owner, 'grant': grant, 'request_id': 'req-1',
            'direction': 'forward', 'sequence': sequence, 'phase': 'keepalive'})
        assert code == 200 and payload['accepted'] is True
        panel.controller.tick()

    _, state = get_json(base, '/tests/chassis/state')
    assert state['unlock_confirmed'] is True
    assert state['wheel_commands'][0] == pytest.approx(.05)
    assert state['measured_wheels_known'] is False

    # The fake wire really received a non-zero wheel frame: this is fake-serial
    # evidence only, never hardware motion.
    wires = panel.wire_factory.wires
    assert wires, 'the fake wire must have been opened'
    assert wires[0][0].non_zero_wheel_frames(), 'fake wire saw no wheel frame'

    code, payload = post(base, '/tests/chassis/stop', {'owner': owner})
    assert code == 200
    assert payload['locked'] is True


def test_lease_gap_latches_the_stop(wired):
    base, clock, panel = wired
    _, session = post(base, '/tests/chassis/session', {})
    owner = session['owner']
    _, unlocked = post(base, '/tests/chassis/unlock',
                       {'owner': owner, 'tethered_confirmed': True,
                        'power_cutoff_confirmed': True})
    post(base, '/tests/chassis/jog', {
        'owner': owner, 'grant': unlocked['grant'], 'request_id': 'req-gap',
        'direction': 'left', 'sequence': 1, 'phase': 'start'})
    clock.advance(0.5)                      # far beyond the 150 ms lease
    panel.controller.tick()
    _, state = get_json(base, '/tests/chassis/state')
    assert state['locked'] is True
    assert state['last_stop_reason'] in ('lease_expired', 'hold_cap')


def test_second_window_takes_the_lease_and_stops_the_first(wired):
    base, clock, panel = wired
    _, first = post(base, '/tests/chassis/session', {})
    _, second = post(base, '/tests/chassis/session', {})
    assert first['owner'] != second['owner']
    code, payload = post(base, '/tests/chassis/unlock',
                         {'owner': first['owner'], 'tethered_confirmed': True,
                          'power_cutoff_confirmed': True})
    assert code == 409
    assert 'stale session' in payload['error']


def test_six_directions_stay_available_and_stop_is_always_live(wired):
    base, clock, panel = wired
    _, session = post(base, '/tests/chassis/session', {})
    owner = session['owner']
    _, unlocked = post(base, '/tests/chassis/unlock',
                       {'owner': owner, 'tethered_confirmed': True,
                        'power_cutoff_confirmed': True})
    grant = unlocked['grant']
    for index, direction in enumerate(
            ('forward', 'backward', 'left', 'right', 'turn_left', 'turn_right'), 1):
        code, payload = post(base, '/tests/chassis/jog', {
            'owner': owner, 'grant': grant, 'request_id': f'req-{index}',
            'direction': direction, 'sequence': 1, 'phase': 'start'})
        assert code == 200 and payload['accepted'] is True, direction
        post(base, '/tests/chassis/stop', {'owner': owner})
        _, again = post(base, '/tests/chassis/unlock',
                        {'owner': owner, 'tethered_confirmed': True,
                         'power_cutoff_confirmed': True})
        grant = again['grant']


def test_hub_route_table_blocks_an_unlisted_chassis_asset(wired):
    base, _, _ = wired
    try:
        get_json(base, '/tests/chassis/secret')
    except urllib.error.HTTPError as exc:
        assert exc.code == 404
    else:
        pytest.fail('an unlisted asset must not be proxied')
