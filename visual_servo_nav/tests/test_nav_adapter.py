"""Closed-loop navigation adapter contract for MissionOrchestrator.

The adapter replaces the blind constant-speed NAV_TO_ZONE / NAV_TO_DROP stubs
with a real goal + measured pose + pose-jump guard + 360-degree obstacle gate.
Everything here runs offline against injected pose/scan sources.
"""
import json
import math
from pathlib import Path

import pytest

from navigation_optimization.pose_guard import PoseJumpGuard
from visual_servo_nav.nav_adapter import NavAdapter

WORKTREE = Path(__file__).resolve().parents[2]


def _scan(front_m=3.0, *, age_s=0.0):
    ranges = [3.0] * 60
    if front_m < 3.0:
        for index in (27, 28, 29, 30, 31, 32):
            ranges[index] = front_m
    return {'ranges': ranges, 'angle_min': -math.pi,
            'angle_increment': (2.0 * math.pi) / 60.0,
            'mount_yaw': 0.0, 'age_s': age_s}


class Sim:
    """Scripted pose path plus a static clear scan; clock advances on every pose read."""

    def __init__(self, path, *, scan=None):
        self.path = list(path)
        self.index = 0
        self.t = 0.0
        self.fixed_scan = _scan() if scan is None else scan

    def clock(self):
        return self.t

    def pose(self):
        if self.index >= len(self.path):
            return None
        x, y, yaw = self.path[self.index]
        self.index += 1
        # 0.1 m per 0.1 s = 1.0 m/s, inside PoseJumpGuard's 1.5 m/s continuity bound.
        self.t += 0.1
        return {'x': x, 'y': y, 'yaw': yaw, 'captured_at': self.t}

    def scan(self):
        return self.fixed_scan


def _adapter(sim, *, goal=(0.3, 0.0, 0.0), **kwargs):
    adapter = NavAdapter(sim.pose, scan_source=sim.scan, clock=sim.clock, **kwargs)
    adapter.begin(goal)
    return adapter


# --- construction ---
def test_begin_rejects_a_non_finite_goal():
    sim = Sim([(0.0, 0.0, 0.0)])
    adapter = NavAdapter(sim.pose, scan_source=sim.scan, clock=sim.clock)
    with pytest.raises(ValueError):
        adapter.begin((float("nan"), 0.0, 0.0))


def test_a_pose_source_is_mandatory():
    with pytest.raises(ValueError):
        NavAdapter(None)


# --- closed loop ---
def test_next_returns_the_orchestrator_ready_contract():
    sim = Sim([(0.0, 0.0, 0.0)])
    step = _adapter(sim).next()
    assert set(step) >= {
        'now', 'twist', 'lidar_front_m', 'pose', 'arrived', 'blocked', 'fault', 'reason'
    }
    assert step['fault'] is None
    assert step['blocked'] is False
    assert step['arrived'] is False
    assert len(step['twist']) == 3


def test_twist_points_towards_the_goal():
    sim = Sim([(0.0, 0.0, 0.0)])
    step = _adapter(sim).next()
    vx, vy, omega = step['twist']
    assert vx > 0.0
    assert abs(vy) < 1e-9
    assert abs(omega) < 1e-9


def test_arrival_zeroes_the_twist():
    sim = Sim([(0.3, 0.0, 0.0)])
    step = _adapter(sim).next()
    assert step['arrived'] is True
    assert step['twist'] == (0.0, 0.0, 0.0)


def test_a_heading_error_drives_omega_and_does_not_report_arrival():
    sim = Sim([(0.3, 0.0, 0.4)])
    step = _adapter(sim).next()
    assert step['arrived'] is False
    assert step['twist'][2] < 0.0


def test_twist_is_clamped_to_the_configured_caps():
    sim = Sim([(-5.0, 0.0, 0.0)])
    adapter = _adapter(sim, max_vx=0.12)
    vx, vy, omega = adapter.next()['twist']
    assert abs(vx) <= 0.12 + 1e-9


# --- guards ---
def test_a_pose_jump_latches_a_fault_and_stops_the_twist():
    sim = Sim([(0.0, 0.0, 0.0), (10.0, 0.0, 0.0)])
    adapter = _adapter(sim)
    assert adapter.next()['fault'] is None
    step = adapter.next()
    assert step['fault'] == 'pose_jump'
    assert step['twist'] == (0.0, 0.0, 0.0)
    assert step['blocked'] is True
    assert adapter.latched is True


def test_the_shared_pose_guard_instance_actually_trips():
    sim = Sim([(0.0, 0.0, 0.0), (10.0, 0.0, 0.0)])
    guard = PoseJumpGuard()
    adapter = _adapter(sim, pose_guard=guard)
    adapter.next()
    adapter.next()
    assert guard.latched is True


def test_an_obstacle_inside_the_sector_blocks_motion():
    sim = Sim([(0.0, 0.0, 0.0)], scan=_scan(front_m=0.10))
    step = _adapter(sim).next()
    assert step['blocked'] is True
    assert step['twist'] == (0.0, 0.0, 0.0)
    assert 'obstacle' in step['reason']


def test_a_stale_scan_blocks_motion_because_evidence_is_missing():
    sim = Sim([(0.0, 0.0, 0.0)], scan=_scan(age_s=9.0))
    step = _adapter(sim).next()
    assert step['blocked'] is True
    assert step['twist'] == (0.0, 0.0, 0.0)


def test_a_missing_scan_blocks_motion():
    sim = Sim([(0.0, 0.0, 0.0)])
    adapter = NavAdapter(sim.pose, scan_source=lambda: None, clock=sim.clock)
    adapter.begin((0.3, 0.0, 0.0))
    step = adapter.next()
    assert step['blocked'] is True
    assert step['twist'] == (0.0, 0.0, 0.0)


def test_a_missing_pose_blocks_motion():
    adapter = NavAdapter(lambda: None, scan_source=lambda: _scan(), clock=lambda: 0.0)
    adapter.begin((0.3, 0.0, 0.0))
    step = adapter.next()
    assert step['blocked'] is True
    assert step['twist'] == (0.0, 0.0, 0.0)


def test_the_adapter_owns_its_own_timeout():
    sim = Sim([(0.0, 0.0, 0.0)] * 40)
    adapter = _adapter(sim, timeout_s=0.2)
    faults = []
    for _ in range(10):
        faults.append(adapter.next()['fault'])
    assert 'nav_timeout' in faults


# --- MissionOrchestrator integration (dry run) ---
def _servo_config(calibrated=False):
    from visual_servo_nav.config import load_config
    payload = json.loads((WORKTREE / 'visual_servo_config.json').read_text(encoding='utf-8'))
    payload['calibrated'] = calibrated
    tmp = Path(__file__).resolve().parent / '.tmp_nav_config.json'
    tmp.write_text(json.dumps(payload), encoding='utf-8')
    try:
        return load_config(tmp)
    finally:
        tmp.unlink(missing_ok=True)


def _detection(cx=320.0, cy=240.0, color='red'):
    return {'color': color, 'label': color, 'score': 0.9,
            'cx': cx, 'cy': cy, 'box_xywh': [cx - 20, cy - 20, 40, 40]}


def _frame(now, *, dets=None, age=0.0, frame_id=None):
    return {
        'captured_at': now,
        'age_s': age,
        'frame_id': frame_id,
        'detections': {'accepted': dets if dets is not None else [_detection()],
                       'rejected': []},
    }


def test_orchestrator_drives_both_legs_through_the_adapter_in_dry_run():
    from visual_servo_nav.mission_orchestrator import (
        MissionConfig, MissionOrchestrator, MissionState,
    )
    look_pose = {0: 1559, 1: 1189, 2: 1870, 3: 922, 4: 1500}
    config = MissionConfig(drop_zone_xy_mm=(0.0, 0.0))
    sim = Sim([
        (0.0, 0.0, 0.0), (0.1, 0.0, 0.0), (0.2, 0.0, 0.0), (0.3, 0.0, 0.0),
        (0.3, 0.0, 0.0), (0.2, 0.0, 0.0), (0.1, 0.0, 0.0), (0.0, 0.0, 0.0),
    ])
    adapter = NavAdapter(sim.pose, scan_source=sim.scan, clock=sim.clock)
    orchestrator = MissionOrchestrator(
        _servo_config(False), config, link=None, arm=None, motion_enabled=False,
        calibrated=False, armed=False,
        arm_pose_lookup=lambda: dict(look_pose), clock=sim.clock,
    )
    frames = [_frame(t) for t in (0.2, 0.4, 0.6, 0.8)]
    seq = orchestrator.run_full_mission(detection_stream=frames, nav_adapter=adapter)
    assert seq[-1] == MissionState.DONE, (seq, orchestrator.fault_reason)
    assert MissionState.NAV_TO_ZONE in seq
    assert MissionState.NAV_TO_DROP in seq
    assert orchestrator.hazard_summary()['hardware_writes'] == 0


def test_without_an_adapter_the_legacy_constant_twist_path_still_runs():
    from visual_servo_nav.mission_orchestrator import (
        MissionConfig, MissionOrchestrator, MissionState,
    )
    look_pose = {0: 1559, 1: 1189, 2: 1870, 3: 922, 4: 1500}
    orchestrator = MissionOrchestrator(
        _servo_config(False), MissionConfig(), link=None, arm=None,
        motion_enabled=False, calibrated=False, armed=False,
        arm_pose_lookup=lambda: dict(look_pose), clock=lambda: 0.0,
    )
    frames = [_frame(t) for t in (0.2, 0.4, 0.6, 0.8)]
    seq = orchestrator.run_full_mission(detection_stream=frames,
                                        nav_ticks=[0.1, 0.2])
    assert seq[-1] == MissionState.DONE, (seq, orchestrator.fault_reason)
