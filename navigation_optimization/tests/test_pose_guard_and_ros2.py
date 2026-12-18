"""Regression tests for PoseJumpGuard, PreviewController continuity, and ROS2 nodes."""
import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from navigation_optimization.controller import PreviewController
from navigation_optimization.pose_guard import MAX_MEASURED_SPEED_MPS, PoseJumpGuard


def test_pose_jump_guard_rejects_teleport_regression_and_nan_and_latches():
    guard = PoseJumpGuard(max_speed_mps=1.5)
    assert guard.check(0.0, 0.0, 1.0) == (True, None)
    # Plausible 0.05 m in 0.05 s (1.0 m/s <= 1.5 m/s)
    assert guard.check(0.05, 0.0, 1.05) == (True, None)
    # Teleport 1.0 m in 0.05 s (20 m/s > 1.5 m/s)
    ok, reason = guard.check(1.05, 0.0, 1.10)
    assert ok is False and 'implausible_pose_jump' in reason
    assert guard.latched is True
    # Stays latched even if subsequent pose looks normal
    assert guard.check(0.06, 0.0, 1.15)[0] is False
    guard.reset()
    assert guard.latched is False
    assert guard.check(0.0, 0.0, 2.0) == (True, None)
    assert guard.check(0.1, 0.0, 2.0)[0] is False  # moved with zero dt
    guard.reset()
    assert guard.check(0.0, 0.0, 2.0) == (True, None)
    assert guard.check(0.0, 0.0, 1.9)[0] is False  # regressed stamp
    guard.reset()
    assert guard.check(float('nan'), 0.0, 2.0)[0] is False


def test_preview_controller_rejects_pose_jump_before_arrival():
    ctrl = PreviewController(lambda obs: np.zeros(3, dtype=np.float32),
                             arrival_policy='stop')
    base_pose = [0.0, 0.0, 0.0]

    def sample(pose, stamp):
        return {
            'stamp': stamp, 'scan_stamp': stamp, 'goal_stamp': stamp,
            'calibrated': True, 'localization_valid': True,
            'map_valid': True, 'route_valid': True, 'frame': 'map',
            'tilt_degrees': 0.0,
            'scan': [3.0] * 60, 'angle_min': -np.pi,
            'angle_increment': 2 * np.pi / 60, 'mount_yaw': 0.0,
            'pose': pose, 'world_velocity': [0.0, 0.0, 0.0],
            'goal': [1.85, 0.0], 'subgoal': [0.3, 0.0],
        }

    r1 = ctrl.step(sample(base_pose, 10.0), now=10.01)
    assert r1['state'] == 'preview'
    # Teleport directly onto the goal in 50 ms — must NOT report arrived!
    base_pose[0] = 1.85  # also tests in-place buffer mutation safety
    r2 = ctrl.step(sample(base_pose, 10.05), now=10.06)
    assert r2['state'] == 'stopped'
    assert r2['actuator_twist'] == [0.0, 0.0, 0.0]
    assert MAX_MEASURED_SPEED_MPS == pytest.approx(1.5)


def test_ros2_entrypoints_import_and_enforce_pose_jump_guard():
    root = Path(__file__).resolve().parents[2]
    for rel in ('c26_isaac/ros2_hierarchical_nav.py', 'c26_isaac/scripts/c26_nav_node.py'):
        src = (root / rel).read_text(encoding='utf-8')
        tree = ast.parse(src, filename=rel)
        imports = [
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
            and node.module == 'navigation_optimization.pose_guard'
            for alias in node.names
        ]
        assert 'PoseJumpGuard' in imports, f'{rel} must import PoseJumpGuard'
        assert 'self.pose_guard.check(' in src, f'{rel} must validate odom pose'
        assert 'if self.pose_guard.latched:' in src, f'{rel} must latch stop in _control_loop'
