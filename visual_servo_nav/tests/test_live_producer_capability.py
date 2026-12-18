"""Capability probing for the live safety-gate producers.

The stock build5 firmware answers a read-only $C26DIAG query with measured wheel
speeds, so the availability report must probe the controller instead of hardcoding
"unavailable". Without a controller on the host the answer must still be a
fail-closed False with an explicit reason.
"""
import math

import pytest

from c26_isaac.control_link import MotionLink
from visual_servo_nav import dual_mode_cli
from visual_servo_nav.live_producers import Ros2ScanProducer

DIAG_FRAME = (
    b'C26DIAG build=c26-20261123-f01f02 armed=0 locked=1 timeout=0 '
    b'last=0 reason=0 age_ms=10 commits=0 '
    b'tg_mmps=0,0,0,0 rt_mmps=0,2,-1,0 pwm=0,0,0,0!'
)


class Wire:
    def __init__(self):
        self.frames = []
        self.rx = b''

    @property
    def in_waiting(self):
        return len(self.rx)

    def read(self, n):
        data, self.rx = self.rx[:n], self.rx[n:]
        return data

    def reset_input_buffer(self):
        self.rx = b''

    def write(self, data):
        self.frames.append(data)
        return len(data)


def _link():
    now = [0.0]
    wire = Wire()
    link = MotionLink(wire, clock=lambda: now[0])
    return link, wire, now


def _clock_sleep(now):
    return lambda seconds: now.__setitem__(0, now[0] + seconds)


# --- availability probing ---
def test_without_a_link_the_report_is_fail_closed_but_explains_why():
    availability = dual_mode_cli.live_producer_availability()
    wheel = availability['wheel_feedback']
    assert wheel['available'] is False
    assert 'controller link' in wheel['reason']
    assert wheel['build'] is None
    assert availability['scan']['available'] is False
    assert availability['scan']['reason']


def test_a_controller_answering_c26diag_reports_live_wheel_telemetry():
    link, wire, now = _link()

    def refresh():
        wire.rx = DIAG_FRAME
        link.tick()

    availability = dual_mode_cli.live_producer_availability(
        link=link, clock=lambda: now[0], sleep=_clock_sleep(now), refresh=refresh,
    )
    wheel = availability['wheel_feedback']
    assert wheel['available'] is True
    assert wheel['build'] == 'c26-20261123-f01f02'
    assert wheel['source'] == 'c26diag'
    assert b'$C26DIAG!' in wire.frames


def test_a_controller_that_never_answers_times_out_fail_closed():
    link, wire, now = _link()
    availability = dual_mode_cli.live_producer_availability(
        link=link, diag_timeout_s=0.05, poll_s=0.01,
        clock=lambda: now[0], sleep=_clock_sleep(now),
    )
    wheel = availability['wheel_feedback']
    assert wheel['available'] is False
    assert 'C26DIAG' in wheel['reason']


def test_a_link_without_diag_support_is_not_trusted():
    class DumbLink:
        armed = False

    now = [0.0]
    availability = dual_mode_cli.live_producer_availability(
        link=DumbLink(), clock=lambda: now[0], sleep=_clock_sleep(now),
    )
    assert availability['wheel_feedback']['available'] is False


# --- the pre-existing refuse/replay contract must be unchanged ---
def test_an_unavailable_producer_still_refuses_armed():
    availability = dual_mode_cli.live_producer_availability()
    with pytest.raises(SystemExit) as exc:
        dual_mode_cli._require_live_producer('wheel_feedback', 'live://wheel', availability)
    assert 'no verified live producer' in str(exc.value)


def test_a_replay_file_never_authorises_motion():
    availability = {
        'wheel_feedback': {'available': True, 'reason': 'double', 'build': 'x', 'source': 'c26diag'},
    }
    with pytest.raises(SystemExit) as exc:
        dual_mode_cli._require_live_producer('wheel_feedback', 'captured.jsonl', availability)
    assert 'replay' in str(exc.value)


def test_a_missing_source_is_refused():
    availability = {
        'wheel_feedback': {'available': True, 'reason': 'double', 'build': 'x', 'source': 'c26diag'},
    }
    with pytest.raises(SystemExit):
        dual_mode_cli._require_live_producer('wheel_feedback', None, availability)


def test_a_live_uri_with_a_verified_producer_passes():
    availability = {
        'wheel_feedback': {'available': True, 'reason': 'double', 'build': 'x', 'source': 'c26diag'},
    }
    dual_mode_cli._require_live_producer('wheel_feedback', 'live://wheel', availability)


# --- ROS 2 /scan producer ---
def _scan_dict(ranges, captured_at):
    return {'ranges': list(ranges), 'captured_at': captured_at}


def test_ros2_producer_degrades_gracefully_without_rclpy():
    producer = Ros2ScanProducer(rclpy_module=None)
    assert producer.availability['available'] is False
    assert 'rclpy' in producer.availability['reason']
    assert producer.next() is None


def test_ros2_producer_feeds_the_obstacle_guard_from_an_injected_source():
    ranges = [3.0] * 60
    ranges[30] = 0.12
    now = [10.0]
    producer = Ros2ScanProducer(
        scan_source=lambda: _scan_dict(ranges, 9.98), max_age_s=0.3,
        clock=lambda: now[0], rclpy_module=None,
    )
    assert producer.availability['available'] is True
    scan = producer.next()
    assert scan is not None
    assert scan['age_s'] == pytest.approx(0.02)
    from visual_servo_nav.obstacles import ObstacleGuard
    guard = ObstacleGuard()
    allowed, _action, _reason = guard.gate(0.10, 0.0, 0.0, scan)
    assert allowed is False


def test_ros2_producer_returns_none_for_a_stale_scan():
    now = [10.0]
    producer = Ros2ScanProducer(
        scan_source=lambda: _scan_dict([3.0] * 60, 8.0), max_age_s=0.3,
        clock=lambda: now[0], rclpy_module=None,
    )
    assert producer.next() is None


def test_ros2_producer_rejects_a_future_timestamp():
    now = [10.0]
    producer = Ros2ScanProducer(
        scan_source=lambda: _scan_dict([3.0] * 60, 99.0),
        clock=lambda: now[0], rclpy_module=None,
    )
    with pytest.raises(ValueError):
        producer.next()


def test_ros2_producer_rejects_a_short_scan():
    now = [10.0]
    producer = Ros2ScanProducer(
        scan_source=lambda: _scan_dict([3.0] * 5, 9.9),
        clock=lambda: now[0], rclpy_module=None,
    )
    with pytest.raises(ValueError):
        producer.next()


def test_ros2_producer_fails_closed_when_the_source_raises():
    def boom():
        raise OSError('rclpy transport died')

    now = [10.0]
    producer = Ros2ScanProducer(scan_source=boom, clock=lambda: now[0],
                                rclpy_module=None)
    assert producer.next() is None
    assert producer.availability['available'] is True  # source wired, transport down
    assert producer.last_error


def test_ros2_producer_returns_none_after_a_sample_timeout():
    now = [10.0]
    producer = Ros2ScanProducer(
        scan_source=lambda: None, timeout_s=0.2, clock=lambda: now[0],
        rclpy_module=None,
    )
    assert producer.next() is None
    now[0] = 10.5
    assert producer.next() is None
    assert 'timeout' in (producer.last_error or '')
