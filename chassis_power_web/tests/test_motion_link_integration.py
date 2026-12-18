"""Chassis power web against the real MotionLink over the fake serial wire.

The unit suites use hand-written link doubles. This one drives the shipped
``c26_isaac.control_link.MotionLink`` and its ``$Car:``/``$DST!`` encoder over an
in-memory wire, so the bytes an STM32 would actually see are inspected.
"""
import importlib
import json

import pytest


def controller_api():
    return importlib.import_module('chassis_power_web.controller')


def wire_api():
    return importlib.import_module('chassis_power_web.demo_wire')


GEOMETRY = dict(wheel_base=.225, track_width=.205, max_speed=.3)


class FakeClock:
    def __init__(self):
        self.now = 500.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def build(tmp_path, **overrides):
    clock = FakeClock()
    created = []

    def factory():
        from c26_isaac.control_link import MotionLink
        wire = wire_api().DemoWire()
        link = MotionLink(wire, clock=clock, **GEOMETRY)
        created.append((wire, link))
        return link

    settings = dict(linear_limit=.05, yaw_limit=.10, max_jog_s=.5,
                    lease_timeout_s=.15, arm_timeout_s=.3)
    settings.update(overrides)
    controller = controller_api().JogController(
        factory, clock=clock, journal=tmp_path / 'journal.jsonl',
        hardware=False, **GEOMETRY, **settings)
    return controller, created, clock


def test_locked_controller_never_writes_a_wheel_frame(tmp_path):
    controller, created, clock = build(tmp_path)
    controller.session()
    for _ in range(5):
        controller.tick()
        clock.advance(.05)
    assert created == [], 'a locked controller must not even open the wire'


def test_jog_writes_a_real_wheel_frame_only_after_the_reply(tmp_path):
    controller, created, clock = build(tmp_path)
    owner = controller.session()
    grant = controller.unlock(tethered_confirmed=True,
                             power_cutoff_confirmed=True, owner=owner)
    controller.jog(grant=grant, request_id='r1', direction='forward', sequence=1,
                   phase='start', owner=owner)
    wire, link = created[0]
    assert wire.wheel_frames == [], 'no wheel frame before the arm reply is seen'
    # MotionLink's own 20 Hz tick consumes the reply and starts its heartbeat.
    link.tick()
    controller.tick()
    clock.advance(.06)
    link.tick()
    assert wire.wheel_frames, 'the wheel frame must appear once armed'
    assert wire.non_zero_wheel_frames(), 'the jog must ask the wheels to move'
    assert wire.wheel_frames[-1] == b'$Car:0.050000,0.050000,0.050000,0.050000!'


def test_turn_right_writes_the_expected_signed_wheel_frame(tmp_path):
    controller, created, clock = build(tmp_path)
    owner = controller.session()
    grant = controller.unlock(tethered_confirmed=True,
                             power_cutoff_confirmed=True, owner=owner)
    controller.jog(grant=grant, request_id='r1', direction='turn_right',
                   sequence=1, phase='start', owner=owner)
    wire, link = created[0]
    link.tick()
    controller.tick()
    clock.advance(.06)
    link.tick()
    frame = wire.non_zero_wheel_frames()[-1].decode('ascii')
    values = [float(v) for v in frame[len('$Car:'):-1].split(',')]
    # turn_right => omega negative => FL,RL positive / FR,RR negative.
    assert values[0] > 0 and values[1] < 0 and values[2] > 0 and values[3] < 0


def test_release_emits_the_stop_frame(tmp_path):
    controller, created, clock = build(tmp_path)
    owner = controller.session()
    grant = controller.unlock(tethered_confirmed=True,
                             power_cutoff_confirmed=True, owner=owner)
    controller.jog(grant=grant, request_id='r1', direction='forward', sequence=1,
                   phase='start', owner=owner)
    wire, link = created[0]
    link.tick()
    controller.tick()
    clock.advance(.06)
    link.tick()
    assert wire.non_zero_wheel_frames()
    controller.release('released')
    assert link.wire.received[-1] == b'$DST!'
    assert link.armed is False, 'the transport must be locked after a stop'


def test_hold_cap_stops_before_the_cap_is_exceeded(tmp_path):
    controller, created, clock = build(tmp_path)
    owner = controller.session()
    grant = controller.unlock(tethered_confirmed=True,
                             power_cutoff_confirmed=True, owner=owner)
    controller.jog(grant=grant, request_id='r1', direction='forward', sequence=1,
                   phase='start', owner=owner)
    wire, link = created[0]
    link.tick()
    controller.tick()
    moving_frames = len(wire.non_zero_wheel_frames())
    # Keep the lease alive while the hold timer runs past its cap.
    for i in range(12):
        clock.advance(.05)
        controller.jog(grant=grant, request_id='r1', direction='forward',
                       sequence=i + 2, phase='keepalive', owner=owner)
        link.tick()
        controller.tick()
    assert controller.snapshot()['locked'] is True
    assert controller.snapshot()['last_stop_reason'] == 'hold_cap'
    assert wire.received[-1] == b'$DST!'
    assert len(wire.non_zero_wheel_frames()) >= moving_frames


def test_lease_expiry_stops_without_any_keepalive(tmp_path):
    controller, created, clock = build(tmp_path)
    owner = controller.session()
    grant = controller.unlock(tethered_confirmed=True,
                             power_cutoff_confirmed=True, owner=owner)
    controller.jog(grant=grant, request_id='r1', direction='forward', sequence=1,
                   phase='start', owner=owner)
    wire, link = created[0]
    link.tick()
    controller.tick()
    clock.advance(.3)
    link.tick()
    controller.tick()
    assert controller.snapshot()['locked'] is True
    assert controller.snapshot()['last_stop_reason'] == 'lease_expired'
    assert wire.received[-1] == b'$DST!'


def test_no_non_zero_wheel_frame_ever_precedes_an_arm_request(tmp_path):
    controller, created, clock = build(tmp_path)
    owner = controller.session()
    grant = controller.unlock(tethered_confirmed=True,
                             power_cutoff_confirmed=True, owner=owner)
    controller.jog(grant=grant, request_id='r1', direction='left', sequence=1,
                   phase='start', owner=owner)
    wire, link = created[0]
    frames = list(wire.received)
    arm_index = frames.index(b'$C26ARM!')
    for index, frame in enumerate(frames):
        if frame.startswith(b'$Car:'):
            assert index > arm_index, 'motion must follow the arm request'
