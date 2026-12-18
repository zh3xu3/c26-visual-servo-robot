"""Unit tests for DiagWheelFeedbackProducer and N10LidarScanProducer."""
import math
import pytest

from c26_isaac.control_link import MotionLink
from c26_isaac.test_control_link import Wire
from visual_servo_nav.live_producers import DiagWheelFeedbackProducer, N10LidarScanProducer
from visual_servo_nav.obstacles import ObstacleGuard
from visual_servo_nav.stopping import PostZeroStopGate


def test_diag_wheel_feedback_producer_feeds_post_zero_stop_gate_without_arming():
    now = [1.0]
    wire = Wire()
    link = MotionLink(wire, clock=lambda: now[0])
    prod = DiagWheelFeedbackProducer(link, min_poll_interval_s=0.04, clock=lambda: now[0])
    gate = PostZeroStopGate(required_samples=3, max_speed=0.01)
    gate.arm(1.0)

    diag_frame = (
        b'C26DIAG build=c26-20261123-f01f02 armed=0 locked=1 timeout=0 '
        b'last=0 reason=0 age_ms=10 commits=0 '
        b'tg_mmps=0,0,0,0 rt_mmps=0,2,-1,0 pwm=0,0,0,0!'
    )
    assert prod.next() is None
    assert wire.frames == [b'$C26DIAG!']
    assert not link.armed

    for i in range(1, 4):
        now[0] = 1.0 + i * 0.05
        wire.rx = diag_frame
        link.tick()
        sample = prod.next()
        assert sample is not None and sample['seq'] == i
        confirmed = gate.update(sample, received_at=now[0] + 0.002)
        assert confirmed is (i == 3)


def test_n10_lidar_scan_producer_feeds_obstacle_guard_and_rejects_stale():
    now = [10.0]
    # Front ray at 0 rad (index 30 of 60 for angle_min=-pi) blocked at 0.12 m (< 0.15 m clearance)
    ranges = [3.0] * 60
    ranges[30] = 0.12
    state = {'raw': (ranges, 9.95)}
    prod = N10LidarScanProducer(lambda: state['raw'], max_age_s=0.3, clock=lambda: now[0])

    scan = prod.next()
    assert scan is not None and scan['age_s'] == pytest.approx(0.05)
    guard = ObstacleGuard()
    allowed, action, reason = guard.gate(0.10, 0.0, 0.0, scan)
    assert allowed is False

    # Stale scan fails closed (returns None)
    now[0] = 10.5
    assert prod.next() is None

    # Future timestamp raises ValueError
    state['raw'] = (ranges, 12.0)
    with pytest.raises(ValueError):
        prod.next()
