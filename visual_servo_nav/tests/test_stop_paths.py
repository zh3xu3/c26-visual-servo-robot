"""P0 stop-path verification against the real MotionLink over a fake serial wire.

Checks the host side of every stop path: ordinary zero twist, source fault,
frame loss, switch failure, task end and emergency stop. Board-side firmware
confirmation stays a field item; this only proves the host emits ``$DST!``,
latches, and does not resume.
"""
import importlib

import pytest


def link_api():
    return importlib.import_module('c26_isaac.control_link')


class Wire:
    def __init__(self):
        self.frames = []
        self.rx = b''
        self.fail = False

    @property
    def in_waiting(self):
        return len(self.rx)

    def read(self, n):
        data, self.rx = self.rx[:n], self.rx[n:]
        return data

    def reset_input_buffer(self):
        self.rx = b''

    def write(self, data):
        if self.fail:
            raise OSError('disconnected')
        self.frames.append(data)
        return len(data)

    def close(self):
        self.closed = True


def make_link():
    clock = [0.0]
    wire = Wire()
    link = link_api().MotionLink(wire, clock=lambda: clock[0],
                                 wheel_base=.225, track_width=.205, max_speed=.3)
    return link, wire, clock


def arm(link, wire):
    assert link.request_arm()
    wire.rx = b'@C26:ARMED:1!'
    link.tick()
    assert link.armed


def test_stop_path_emits_a_single_dst_and_latches():
    link, wire, clock = make_link()
    arm(link, wire)
    link.submit_twist(.1, 0., 0.)
    link.tick()
    assert link.stop() is True
    assert wire.frames[-1] == b'$DST!'
    assert not link.armed
    # No further chassis frames are produced after the stop.
    before = len(wire.frames)
    clock[0] += .1
    link.tick()
    assert len(wire.frames) == before


def test_zero_twist_still_sends_a_zero_wheel_frame():
    link, wire, clock = make_link()
    arm(link, wire)
    baseline = sum(1 for f in wire.frames
                   if f == b'$Car:0.000000,0.000000,0.000000,0.000000!')
    for i in range(1, 6):
        clock[0] = i * .05
        assert link.submit_twist(0., 0., 0.)
        link.tick()
    zeros = sum(1 for f in wire.frames
                if f == b'$Car:0.000000,0.000000,0.000000,0.000000!')
    assert zeros >= baseline + 5, 'a zero twist must be transmitted, not just omitted'


def test_upstream_silence_forces_dst_without_a_host_stop_call():
    link, wire, clock = make_link()
    arm(link, wire)
    link.submit_twist(.1, 0., 0.)
    clock[0] = .05
    link.tick()
    clock[0] = .5           # longer than the 300 ms expiry
    link.tick()
    assert wire.frames[-1] == b'$DST!'
    assert not link.armed


def test_a_stopped_link_refuses_new_twists():
    link, wire, clock = make_link()
    arm(link, wire)
    link.stop()
    assert link.submit_twist(.1, 0., 0.) is False
    assert link.armed is False


def test_write_failure_on_stop_does_not_claim_armed():
    link, wire, clock = make_link()
    arm(link, wire)
    wire.fail = True
    assert link.stop() is False
    assert not link.armed


def test_locked_ack_clears_arm_without_motion():
    link, wire, clock = make_link()
    arm(link, wire)
    wire.rx = b'@C26:LOCKED:1!'
    link.tick()
    assert not link.armed
    assert link.submit_twist(.1, 0., 0.) is False


def test_emergency_stop_is_available_while_disarmed():
    link, wire, clock = make_link()
    assert link.stop() is True
    assert wire.frames == [b'$DST!']


def test_close_always_ends_with_a_stop_frame():
    link, wire, clock = make_link()
    arm(link, wire)
    link.submit_twist(.1, 0., 0.)
    link.close()
    assert wire.frames[-1] == b'$DST!'
