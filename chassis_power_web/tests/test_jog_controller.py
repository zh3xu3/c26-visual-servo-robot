"""Chassis power web test: backend state machine.

Scope is the manual powered test of the four-wheel mecanum chassis. These tests
pin the safety contract from the plan:

  * default locked; no non-zero wheel command may ever be written without a
    current unlock grant;
  * every jog performs one bounded unlock handshake, and only outputs non-zero
    speed after *this* jog's ``@C26:ARMED:1!`` reply while still held;
  * a late unlock reply cannot start the motors;
  * release, hold-cap, keepalive gap, serial fault, service exit, duplicate or
    stale control messages all stop and latch;
  * measured wheel speed is unknown, never invented.
"""
import importlib

import pytest


def api():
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
    """MotionLink-compatible double recording every chassis write."""

    def __init__(self, *, arm_reply=True, reply_delay=None, clock=None):
        self.armed = False
        self.twists = []
        self.stops = 0
        self.arm_requests = 0
        self.frames = []
        self._arm_reply = arm_reply
        self._reply_delay = reply_delay
        self._clock = clock
        self._pending_arm_at = None
        self.closed = False

    def request_arm(self):
        self.arm_requests += 1
        self._pending_arm_at = self._clock() if self._clock else 0.0
        if self._arm_reply and self._reply_delay is None:
            self.armed = True
        return True

    def submit_twist(self, vx, vy, omega):
        if not self.armed:
            return False
        self.twists.append((vx, vy, omega))
        self.frames.append(('twist', vx, vy, omega))
        return True

    def stop(self):
        self.stops += 1
        self.armed = False
        self.frames.append(('stop',))
        return True

    def close(self):
        self.closed = True

    def maybe_reply(self):
        """Deliver a delayed arm reply when its moment arrives."""
        if self._reply_delay is None or self._pending_arm_at is None:
            return
        if self._clock() - self._pending_arm_at >= self._reply_delay:
            if self._arm_reply:
                self.armed = True
            self._pending_arm_at = None

    def non_zero_twists(self):
        return [t for t in self.twists if any(t)]


def make(tmp_path, *, link=None, clock=None, journal=None):
    clock = clock or FakeClock()
    link = link or FakeLink(clock=clock)
    controller = api().JogController(
        lambda: link, clock=clock, journal=journal or (tmp_path / 'journal.jsonl'),
        hardware=False, **GEOMETRY, **LIMITS, **CAPS)
    return controller, link, clock


def unlock(controller):
    return controller.unlock(tethered_confirmed=True, power_cutoff_confirmed=True)


def start(controller, grant, direction='forward', request_id='req-1', sequence=1):
    return controller.jog(grant=grant, request_id=request_id, direction=direction,
                          sequence=sequence, phase='start')


def keepalive(controller, grant, direction='forward', request_id='req-1', sequence=2):
    return controller.jog(grant=grant, request_id=request_id, direction=direction,
                          sequence=sequence, phase='keepalive')


def release(controller, reason='released'):
    return controller.release(reason=reason)


# --- default locked -------------------------------------------------------

def test_default_state_is_locked_and_reports_no_measured_speed(tmp_path):
    controller, link, _ = make(tmp_path)
    snapshot = controller.snapshot()
    assert snapshot['locked'] is True
    assert snapshot['unlock_confirmed'] is False
    assert snapshot['current_request'] is None
    assert snapshot['wheel_commands'] is None
    assert snapshot['measured_wheel_speeds'] is None, 'no telemetry may be invented'
    assert snapshot['measured_wheels_known'] is False
    assert snapshot['hardware_mode'] is False


def test_no_motion_is_written_before_any_unlock(tmp_path):
    controller, link, _ = make(tmp_path)
    assert start(controller, grant=None)['error_code'] == 'not_unlocked' or \
        start(controller, grant=None)['accepted'] is False
    assert link.twists == []
    assert link.arm_requests == 0, 'a locked controller must not even request arming'


def test_unlock_requires_both_explicit_confirmations(tmp_path):
    controller, link, _ = make(tmp_path)
    for kwargs in ({'tethered_confirmed': False, 'power_cutoff_confirmed': True},
                   {'tethered_confirmed': True, 'power_cutoff_confirmed': False},
                   {'tethered_confirmed': False, 'power_cutoff_confirmed': False}):
        with pytest.raises(ValueError):
            controller.unlock(**kwargs)
    assert controller.snapshot()['locked'] is True
    assert link.arm_requests == 0


# --- the jog lifecycle ----------------------------------------------------

def test_jog_arms_then_commands_the_expected_wheel_signs(tmp_path):
    controller, link, _ = make(tmp_path)
    grant = unlock(controller)
    result = start(controller, grant)
    assert result['accepted'] is True
    assert link.arm_requests == 1, 'each jog performs its own bounded handshake'
    controller.tick()
    non_zero = link.non_zero_twists()
    assert non_zero, 'an accepted jog must command non-zero wheel speed'
    vx, vy, omega = non_zero[-1]
    assert (vx, vy, omega) == pytest.approx((.05, 0., 0.))
    assert controller.snapshot()['current_request'] == 'req-1'
    assert controller.snapshot()['current_direction'] == 'forward'


def test_missing_armed_reply_keeps_locked_and_never_moves(tmp_path):
    clock = FakeClock()
    link = FakeLink(arm_reply=False, clock=clock)
    controller, link, clock = make(tmp_path, link=link, clock=clock)
    grant = unlock(controller)
    result = start(controller, grant)
    clock.advance(CAPS['arm_timeout_s'] + .05)
    controller.tick()
    assert link.non_zero_twists() == [], 'no reply means no motion'
    assert controller.snapshot()['locked'] is True
    assert controller.snapshot()['last_stop_reason'] in ('arm_timeout',
                                                         'unlock_not_confirmed')
    assert result['accepted'] is True or result['accepted'] is False


def test_release_sends_stop_and_relocks(tmp_path):
    controller, link, _ = make(tmp_path)
    grant = unlock(controller)
    start(controller, grant)
    before = link.stops
    release(controller)
    assert link.stops == before + 1
    assert link.frames[-1] == ('stop',)
    snapshot = controller.snapshot()
    assert snapshot['locked'] is True
    assert snapshot['current_request'] is None
    assert snapshot['last_stop_reason'] == 'released'
    assert snapshot['unlock_confirmed'] is False


def test_holding_beyond_the_cap_stops_automatically(tmp_path):
    controller, link, clock = make(tmp_path)
    grant = unlock(controller)
    start(controller, grant)
    clock.advance(CAPS['max_jog_s'] + .01)
    controller.tick()
    assert link.stops >= 1
    assert controller.snapshot()['locked'] is True
    assert controller.snapshot()['last_stop_reason'] == 'hold_cap'


def test_keepalive_gap_beyond_the_lease_stops_and_locks(tmp_path):
    controller, link, clock = make(tmp_path)
    grant = unlock(controller)
    start(controller, grant)
    clock.advance(CAPS['lease_timeout_s'] + .01)
    controller.tick()
    assert link.stops >= 1
    assert controller.snapshot()['locked'] is True
    assert controller.snapshot()['last_stop_reason'] == 'lease_expired'


def test_keepalive_within_the_lease_keeps_the_jog_alive(tmp_path):
    controller, link, clock = make(tmp_path)
    grant = unlock(controller)
    start(controller, grant)
    for i in range(1, 4):
        clock.advance(CAPS['lease_timeout_s'] * .5)
        result = keepalive(controller, grant, sequence=i + 1)
        assert result['accepted'] is True
        controller.tick()
    assert controller.snapshot()['locked'] is False
    assert link.stops == 0


def test_late_armed_reply_cannot_start_motion_after_release(tmp_path):
    """The operator let go before the reply arrived: the motors must stay off."""
    clock = FakeClock()
    link = FakeLink(arm_reply=True, reply_delay=.10, clock=clock)
    controller, link, clock = make(tmp_path, link=link, clock=clock)
    grant = unlock(controller)
    start(controller, grant)
    assert link.non_zero_twists() == [], 'motion waits for the reply'
    release(controller)
    clock.advance(.2)
    link.maybe_reply()
    controller.tick()
    assert link.non_zero_twists() == [], 'a late reply must not start the motors'
    assert controller.snapshot()['locked'] is True


def test_duplicate_request_id_is_refused(tmp_path):
    controller, link, _ = make(tmp_path)
    grant = unlock(controller)
    start(controller, grant, request_id='same')
    controller.tick()
    controller.release('released')
    grant2 = unlock(controller)
    again = start(controller, grant2, request_id='same')
    assert again['accepted'] is False
    assert again['error_code'] == 'duplicate_request'


def test_stale_control_sequence_is_refused(tmp_path):
    controller, link, _ = make(tmp_path)
    grant = unlock(controller)
    start(controller, grant, sequence=5)
    stale = keepalive(controller, grant, sequence=4)
    assert stale['accepted'] is False
    assert stale['error_code'] == 'stale_sequence'


def test_unknown_grant_is_refused(tmp_path):
    controller, link, _ = make(tmp_path)
    unlock(controller)
    result = start(controller, 'not-the-grant')
    assert result['accepted'] is False
    assert result['error_code'] == 'bad_grant'
    assert link.non_zero_twists() == []


# --- direction mapping ---------------------------------------------------

def test_six_directions_map_to_distinct_wheel_sign_patterns(tmp_path):
    controller, link, clock = make(tmp_path)
    patterns = {}
    for index, direction in enumerate(('forward', 'backward', 'left', 'right',
                                       'turn_left', 'turn_right')):
        grant = unlock(controller)
        start(controller, grant, direction=direction, request_id=f'req-{index}')
        controller.tick()
        vx, vy, omega = link.non_zero_twists()[-1]
        wheels = api().wheel_signs(vx, vy, omega, wheel_base=.225, track_width=.205)
        patterns[direction] = wheels
        release(controller)
        clock.advance(1.0)
    assert patterns['forward'] == (1, 1, 1, 1)
    assert patterns['backward'] == (-1, -1, -1, -1)
    assert patterns['left'] == (-1, 1, 1, -1)
    assert patterns['right'] == (1, -1, -1, 1)
    assert patterns['turn_left'] == (-1, 1, -1, 1)
    assert patterns['turn_right'] == (1, -1, 1, -1)
    assert len(set(patterns.values())) == 6, 'each direction must be distinguishable'


def test_illegal_direction_is_refused(tmp_path):
    controller, link, _ = make(tmp_path)
    grant = unlock(controller)
    result = start(controller, grant, direction='spin')
    assert result['accepted'] is False
    assert result['error_code'] == 'bad_direction'
    assert link.non_zero_twists() == []


def test_configured_limits_cannot_exceed_the_documented_caps(tmp_path):
    module = api()
    with pytest.raises(ValueError):
        module.JogController(lambda: FakeLink(), clock=FakeClock(),
                             journal=tmp_path / 'j.jsonl', hardware=False,
                             wheel_base=.225, track_width=.205, max_speed=.3,
                             linear_limit=.06, yaw_limit=.10, **CAPS)
    with pytest.raises(ValueError):
        module.JogController(lambda: FakeLink(), clock=FakeClock(),
                             journal=tmp_path / 'j.jsonl', hardware=False,
                             wheel_base=.225, track_width=.205, max_speed=.3,
                             linear_limit=.05, yaw_limit=.20, **CAPS)


def test_speed_caps_can_be_lowered_but_not_raised(tmp_path):
    module = api()
    low = module.JogController(lambda: FakeLink(), clock=FakeClock(),
                               journal=tmp_path / 'a.jsonl', hardware=False,
                               wheel_base=.225, track_width=.205, max_speed=.3,
                               linear_limit=.02, yaw_limit=.04, **CAPS)
    assert low.linear_limit == pytest.approx(.02)
    assert low.yaw_limit == pytest.approx(.04)


# --- exclusivity, session, latch ----------------------------------------

def test_status_reads_do_not_renew_the_lease(tmp_path):
    controller, link, clock = make(tmp_path)
    grant = unlock(controller)
    start(controller, grant)
    for _ in range(20):
        controller.snapshot()
        clock.advance(CAPS['lease_timeout_s'] * .2)
    controller.tick()
    assert link.stops >= 1
    assert controller.snapshot()['locked'] is True


def test_a_second_owner_invalidates_the_first_and_stops(tmp_path):
    controller, link, _ = make(tmp_path)
    first = controller.session()
    grant = unlock(controller)
    start(controller, grant)
    second = controller.session()
    assert second != first
    assert controller.snapshot()['locked'] is True
    assert link.stops >= 1
    assert start(controller, grant)['accepted'] is False


def test_stop_is_latched_and_needs_a_fresh_unlock(tmp_path):
    controller, link, _ = make(tmp_path)
    grant = unlock(controller)
    start(controller, grant)
    controller.tick()
    controller.stop('operator')
    snapshot = controller.snapshot()
    assert snapshot['locked'] is True
    assert snapshot['last_stop_reason'] == 'operator'
    assert snapshot['unlock_confirmed'] is False
    assert start(controller, grant)['accepted'] is False, 'the old grant is dead'
    assert link.non_zero_twists(), 'the earlier jog did move before the stop'


def test_serial_fault_stops_and_locks(tmp_path):
    controller, link, _ = make(tmp_path)
    grant = unlock(controller)
    start(controller, grant)
    before = link.stops

    def broken(vx, vy, omega):
        raise OSError('serial unplugged')

    link.submit_twist = broken
    controller.tick()
    assert link.stops == before + 1
    assert controller.snapshot()['locked'] is True
    assert controller.snapshot()['last_stop_reason'] == 'serial_error'


def test_service_shutdown_stops_and_locks(tmp_path):
    controller, link, _ = make(tmp_path)
    grant = unlock(controller)
    start(controller, grant)
    controller.close()
    assert link.stops >= 1
    assert link.closed is True
    assert controller.snapshot()['locked'] is True


def test_reconnect_does_not_revive_the_old_command(tmp_path):
    clock = FakeClock()
    link = FakeLink(clock=clock)
    controller, link, clock = make(tmp_path, link=link, clock=clock)
    grant = unlock(controller)
    start(controller, grant)
    controller.stop('net_loss')
    replacement = FakeLink(clock=clock)
    controller.replace_link(replacement)
    clock.advance(1.0)
    controller.tick()
    assert replacement.non_zero_twists() == []
    assert controller.snapshot()['locked'] is True


# --- journal / evidence -------------------------------------------------

def test_journal_records_unlock_jog_and_stop(tmp_path):
    import json
    journal = tmp_path / 'journal.jsonl'
    controller, link, _ = make(tmp_path, journal=journal)
    grant = unlock(controller)
    start(controller, grant)
    release(controller)
    rows = [json.loads(line) for line in
            journal.read_text(encoding='utf-8').splitlines() if line.strip()]
    events = [row['event'] for row in rows]
    assert 'unlock_requested' in events
    assert 'jog_started' in events
    assert 'stopped' in events
    for row in rows:
        assert row['measured_wheel_speeds'] is None, 'never journal invented telemetry'
