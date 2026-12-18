"""Unit tests for MecanumOdometry and STM32 build5 inverse mecanum kinematics."""
from __future__ import annotations

import math
import pytest

from c26_isaac.control_link import wheel_speeds
from visual_servo_nav.mecanum_odometry import (
    DEFAULT_ENCODER_SIGNS,
    DEFAULT_TRACK_WIDTH_M,
    DEFAULT_WHEEL_BASE_M,
    MecanumOdometry,
    wheels_to_body_twist,
)


@pytest.mark.parametrize('twist', [
    (0.12, 0.0, 0.0),
    (-0.08, 0.0, 0.0),
    (0.0, 0.09, 0.0),
    (0.0, -0.07, 0.0),
    (0.0, 0.0, 0.40),
    (0.0, 0.0, -0.35),
    (0.10, -0.05, 0.25),
])
def test_inverse_kinematics_recovers_exact_body_twist_with_build5_signs(twist):
    vx, vy, om = twist
    cmd_wheels = wheel_speeds(vx, vy, om, DEFAULT_WHEEL_BASE_M, DEFAULT_TRACK_WIDTH_M, 0.30)
    # Simulate STM32 build5 app_motor.c left-wheel inversion (-A, +B, -C, +D).
    raw_diag = [v * s for v, s in zip(cmd_wheels, DEFAULT_ENCODER_SIGNS)]
    rx, ry, rom = wheels_to_body_twist(raw_diag)
    assert rx == pytest.approx(vx, abs=1e-6)
    assert ry == pytest.approx(vy, abs=1e-6)
    assert rom == pytest.approx(om, abs=1e-6)


def test_real_captured_build5_telemetry_matches_100mmps_forward():
    # Real captured mid_13 sample from lab hardware test: tg=100,100,100,100 -> rt=-96,96,-112,104 mm/s
    vx, vy, om = wheels_to_body_twist([-0.096, 0.096, -0.112, 0.104])
    assert vx == pytest.approx(0.102, abs=0.002)
    assert abs(vy) < 0.01
    assert abs(om) < 0.05


def test_odometry_integrates_forward_strafe_and_quarter_turn():
    odom = MecanumOdometry()
    # Drive +0.10 m/s forward for 2.0 s -> x = 0.20 m
    t = 0.0
    odom.update_from_twist(0.10, 0.0, 0.0, t)
    for _ in range(20):
        t += 0.1
        odom.update_from_twist(0.10, 0.0, 0.0, t)
    assert odom.pose()['x'] == pytest.approx(0.20, abs=1e-3)
    assert odom.pose()['y'] == pytest.approx(0.0, abs=1e-3)

    # Rotate +90 deg CCW in place (pi/2 rad over 2.0 s)
    om = (math.pi / 2.0) / 2.0
    odom.update_from_twist(0.0, 0.0, om, t)
    for _ in range(20):
        t += 0.1
        odom.update_from_twist(0.0, 0.0, om, t)
    assert odom.pose()['yaw'] == pytest.approx(math.pi / 2.0, abs=1e-2)

    # Now drive +0.10 m/s forward (which is +Y in world frame!) for 1.0 s -> y = +0.10 m
    odom.update_from_twist(0.10, 0.0, 0.0, t)
    for _ in range(10):
        t += 0.1
        odom.update_from_twist(0.10, 0.0, 0.0, t)
    assert odom.pose()['x'] == pytest.approx(0.20, abs=5e-3)
    assert odom.pose()['y'] == pytest.approx(0.10, abs=5e-3)


def test_odometry_ignores_duplicate_seq_and_large_time_gaps():
    odom = MecanumOdometry()
    raw_fwd = [-0.10, 0.10, -0.10, 0.10]
    odom.update_from_feedback({'wheel_speeds': raw_fwd, 'captured_at': 1.0, 'seq': 1})
    odom.update_from_feedback({'wheel_speeds': raw_fwd, 'captured_at': 1.1, 'seq': 2})
    x1 = odom.pose()['x']
    assert x1 == pytest.approx(0.01, abs=1e-4)
    # Duplicate seq ignored
    odom.update_from_feedback({'wheel_speeds': raw_fwd, 'captured_at': 1.2, 'seq': 2})
    assert odom.pose()['x'] == x1
    # Large 5s gap re-anchors without teleporting
    odom.update_from_feedback({'wheel_speeds': raw_fwd, 'captured_at': 6.2, 'seq': 3})
    assert odom.pose()['x'] == x1
    assert odom.dropped_gaps == 1
