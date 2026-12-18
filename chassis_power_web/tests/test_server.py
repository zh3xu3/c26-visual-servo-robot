"""Chassis power web: HTTP surface, session lease, origin and page contract.

The server is bound to loopback and reached over an SSH local forward, so the
host/origin allow-list is part of the safety surface. Only one window may hold
the control lease; every other window is read-only.
"""
import importlib
import json
import threading
import urllib.error
import urllib.request

import pytest


def server_api():
    return importlib.import_module('chassis_power_web.server')


def controller_api():
    return importlib.import_module('chassis_power_web.controller')


GEOMETRY = dict(wheel_base=.225, track_width=.205, max_speed=.3)
LIMITS = dict(linear_limit=.05, yaw_limit=.10)
CAPS = dict(max_jog_s=.5, lease_timeout_s=.15, arm_timeout_s=.3)


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class FakeLink:
    """MotionLink-compatible double: an arm request is acknowledged immediately."""

    def __init__(self, clock=None):
        self.armed = False
        self.twists = []
        self.stops = 0
        self.arm_requests = 0
        self.closed = False
        self._clock = clock

    def request_arm(self):
        self.arm_requests += 1
        self.armed = True
        return True

    def submit_twist(self, vx, vy, omega):
        if not self.armed:
            return False
        self.twists.append((vx, vy, omega))
        return True

    def stop(self):
        self.stops += 1
        self.armed = False
        return True

    def close(self):
        self.closed = True

    def non_zero_twists(self):
        return [t for t in self.twists if any(t)]


@pytest.fixture
def running(tmp_path):
    clock = FakeClock()
    link = FakeLink(clock=clock)
    controller = controller_api().JogController(
        lambda: link, clock=clock, journal=tmp_path / 'journal.jsonl',
        hardware=False, **GEOMETRY, **LIMITS, **CAPS)
    server = server_api().make_server(0, controller)
    thread = threading.Thread(target=server.serve_forever,
                              kwargs={'poll_interval': .02}, daemon=True)
    thread.start()
    base = f'http://127.0.0.1:{server.server_port}'
    try:
        yield base, controller, link, clock
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def post(base, path, payload, *, origin=None, host=None, headers=None):
    data = json.dumps(payload).encode('utf-8')
    request = urllib.request.Request(base + path, data=data, method='POST')
    request.add_header('Content-Type', 'application/json')
    if origin is not None:
        request.add_header('Origin', origin)
    for key, value in (headers or {}).items():
        request.add_header(key, value)
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def get(base, path, headers=None):
    request = urllib.request.Request(base + path)
    for key, value in (headers or {}).items():
        request.add_header(key, value)
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


# --- page + status -------------------------------------------------------

def test_index_serves_a_page_with_the_required_controls(running):
    base, controller, link, clock = running
    status, body = get(base, '/')
    assert status == 200
    page = body.decode('utf-8')
    assert '<!doctype html' in page.lower()
    for control in ('forward', 'backward', 'left', 'right', 'turn_left', 'turn_right',
                    'stop', 'unlock'):
        assert f'id="{control}"' in page, f'missing control {control}'
    for phrase in ('未解锁', '架空', '实测轮速'):
        assert phrase in page
    assert 'value="0.06"' not in page and 'value="0.2"' not in page, \
        'the page must not offer editable speed limits'


def test_page_declares_no_serial_selector_or_raw_protocol(running):
    base, *_ = running
    _, body = get(base, '/')
    page = body.decode('utf-8')
    assert '<select' not in page.lower().replace('select id="', 'x'), \
        'no serial-port or mode selector may be exposed'
    assert '$Car:' not in page and '$C26ARM' not in page, \
        'raw protocol strings must not be reachable from the page'


def test_status_starts_locked_with_unknown_measured_speed(running):
    base, *_ = running
    status, body = get(base, '/state')
    assert status == 200
    snapshot = json.loads(body)
    assert snapshot['locked'] is True
    assert snapshot['measured_wheel_speeds'] is None
    assert snapshot['measured_wheels_known'] is False
    assert snapshot['hardware_mode'] is False


def test_status_is_readable_without_a_session(running):
    base, *_ = running
    status, body = get(base, '/state')
    assert status == 200


# --- session + origin ----------------------------------------------------

def test_session_issues_an_owner_token(running):
    base, controller, link, clock = running
    status, body = post(base, '/session', {})
    assert status == 200
    assert isinstance(body['owner'], str) and len(body['owner']) >= 16


def test_control_requests_without_a_valid_owner_are_refused(running):
    base, controller, link, clock = running
    status, body = post(base, '/unlock', {'owner': 'nope',
                                          'tethered_confirmed': True,
                                          'power_cutoff_confirmed': True})
    assert status == 409
    assert 'session' in json.dumps(body).lower()
    assert link.arm_requests == 0


def test_cross_origin_control_is_refused(running):
    base, controller, link, clock = running
    _, body = post(base, '/session', {})
    owner = body['owner']
    status, reply = post(base, '/unlock',
                         {'owner': owner, 'tethered_confirmed': True,
                          'power_cutoff_confirmed': True},
                         origin='http://evil.example')
    assert status == 403
    assert link.arm_requests == 0


def test_same_origin_control_is_accepted(running):
    base, controller, link, clock = running
    _, body = post(base, '/session', {})
    owner = body['owner']
    origin = f'http://127.0.0.1:{base.rsplit(":", 1)[1]}'
    status, reply = post(base, '/unlock',
                         {'owner': owner, 'tethered_confirmed': True,
                          'power_cutoff_confirmed': True}, origin=origin)
    assert status == 200
    assert reply['locked'] is False
    assert isinstance(reply['grant'], str) and reply['grant']


def test_a_second_session_steals_the_lease_and_stops(running):
    base, controller, link, clock = running
    _, first = post(base, '/session', {})
    owner = first['owner']
    post(base, '/unlock', {'owner': owner, 'tethered_confirmed': True,
                           'power_cutoff_confirmed': True})
    _, reply = post(base, '/jog', {'owner': owner, 'phase': 'start',
                                   'direction': 'forward',
                                   'request_id': 'r1', 'sequence': 1})
    grant = None
    # Take the grant from a fresh unlock so the test does not depend on ordering.
    _, unlocked = post(base, '/unlock', {'owner': owner, 'tethered_confirmed': True,
                                         'power_cutoff_confirmed': True})
    grant = unlocked['grant']
    post(base, '/jog', {'owner': owner, 'grant': grant, 'phase': 'start',
                        'direction': 'forward', 'request_id': 'r2', 'sequence': 1})
    controller.tick()
    assert link.non_zero_twists(), 'the first owner must be able to jog'
    _, second = post(base, '/session', {})
    assert second['owner'] != owner
    assert link.stops >= 1
    assert second['locked'] is True
    status, reply = post(base, '/jog', {'owner': owner, 'grant': grant,
                                        'phase': 'keepalive',
                                        'direction': 'forward',
                                        'request_id': 'r2', 'sequence': 2})
    assert status == 409


# --- control flow through HTTP ------------------------------------------

def test_full_unlock_jog_release_cycle_over_http(running):
    base, controller, link, clock = running
    _, body = post(base, '/session', {})
    owner = body['owner']
    status, reply = post(base, '/unlock', {'owner': owner,
                                           'tethered_confirmed': True,
                                           'power_cutoff_confirmed': True})
    assert status == 200
    grant = reply['grant']

    status, jog = post(base, '/jog', {'owner': owner, 'grant': grant,
                                      'phase': 'start', 'direction': 'turn_right',
                                      'request_id': 'r1', 'sequence': 1})
    assert status == 200
    assert jog['accepted'] is True
    vx, vy, omega = link.non_zero_twists()[-1]
    assert omega == pytest.approx(-.10)

    status, stopped = post(base, '/stop', {'owner': owner})
    assert status == 200
    assert stopped['locked'] is True
    assert link.stops >= 1


def test_unlock_over_http_without_confirmations_is_refused(running):
    base, controller, link, clock = running
    _, body = post(base, '/session', {})
    owner = body['owner']
    status, reply = post(base, '/unlock', {'owner': owner,
                                           'tethered_confirmed': True,
                                           'power_cutoff_confirmed': False})
    assert status == 400
    assert link.arm_requests == 0


def test_hold_cap_over_http_is_enforced_by_the_backend(running):
    base, controller, link, clock = running
    _, body = post(base, '/session', {})
    owner = body['owner']
    _, reply = post(base, '/unlock', {'owner': owner, 'tethered_confirmed': True,
                                      'power_cutoff_confirmed': True})
    grant = reply['grant']
    post(base, '/jog', {'owner': owner, 'grant': grant, 'phase': 'start',
                        'direction': 'forward', 'request_id': 'r1', 'sequence': 1})
    clock.advance(CAPS['max_jog_s'] + .01)
    get(base, '/state')          # a poll must trip the backend timer
    assert link.stops >= 1
    status, body = get(base, '/state')
    assert json.loads(body)['locked'] is True


def test_malformed_body_is_refused(running):
    base, controller, link, clock = running
    request = urllib.request.Request(base + '/jog', data=b'{not json',
                                     method='POST')
    request.add_header('Content-Type', 'application/json')
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            code = response.status
    except urllib.error.HTTPError as exc:
        code = exc.code
    assert code == 400
    assert link.non_zero_twists() == []


def test_unknown_route_is_404(running):
    base, *_ = running
    status, _ = get(base, '/nope')
    assert status == 404


def test_polling_status_never_renews_the_lease(running):
    base, controller, link, clock = running
    _, body = post(base, '/session', {})
    owner = body['owner']
    _, reply = post(base, '/unlock', {'owner': owner, 'tethered_confirmed': True,
                                      'power_cutoff_confirmed': True})
    grant = reply['grant']
    post(base, '/jog', {'owner': owner, 'grant': grant, 'phase': 'start',
                        'direction': 'forward', 'request_id': 'r1', 'sequence': 1})
    for _ in range(10):
        get(base, '/state')
        clock.advance(CAPS['lease_timeout_s'] * .3)
    assert link.stops >= 1
    assert json.loads(get(base, '/state')[1])['locked'] is True
