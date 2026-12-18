"""P0 integration: the guard and still-stand proof are wired into the coordinator.

These tests fail if ``obstacles.py``/``stopping.py`` exist only as standalone
modules: they drive ``DualModeCoordinator`` and assert the coordinator refuses
motion and the H->L switch accordingly.
"""
import importlib
import json
import math
from pathlib import Path

import pytest


def dm_api():
    return importlib.import_module('visual_servo_nav.dual_mode')


def _config(tmp_path, calibrated=True):
    from visual_servo_nav.config import load_config
    payload = json.loads((Path(__file__).resolve().parents[2] / 'visual_servo_config.json')
                         .read_text(encoding='utf-8'))
    payload['calibrated'] = calibrated
    p = tmp_path / 'servo.json'
    p.write_text(json.dumps(payload), encoding='utf-8')
    return load_config(p)


class FakeLink:
    def __init__(self):
        self.armed = True
        self.twists = []
        self.stops = 0

    def submit_twist(self, vx, vy, omega):
        self.twists.append((vx, vy, omega))
        return True

    def stop(self):
        self.stops += 1
        self.armed = False
        return True


def _det(cx, yb):
    w = h = 24.0
    return {'color': 'red', 'box_xywh': [cx - w / 2., yb - h, w, h]}


def _frame(now, boxes, *, mode='H', frame_id=None):
    return {'captured_at': now, 'age_s': 0.0, 'mode': mode,
            'detections': {'accepted': [_det(cx, yb) for cx, yb in boxes],
                           'rejected': []},
            'frame_id': frame_id}


def _open_scan(age=0.0):
    n = 360
    return {'ranges': [5.0] * n, 'angle_min': -math.pi,
            'angle_increment': 2 * math.pi / n, 'mount_yaw': 0.0, 'age_s': age}


def _front_blocked_scan():
    scan = _open_scan()
    for i in range(len(scan['ranges'])):
        angle = scan['angle_min'] + i * scan['angle_increment']
        if abs(math.degrees(angle)) <= 45:
            scan['ranges'][i] = 0.08
    return scan


def _guard():
    return importlib.import_module('visual_servo_nav.obstacles').ObstacleGuard(
        min_clearance_m=0.15)


def _stop():
    return importlib.import_module('visual_servo_nav.stopping').StopConfirm(
        required_samples=2, max_speed=0.01)


def test_obstacle_in_front_blocks_forward_approach(tmp_path):
    link = FakeLink()
    coord = dm_api().DualModeCoordinator(
        _config(tmp_path), dm_api().DualModeConfig(search_confirm_frames=1),
        link, motion_enabled=True, switch_mode=lambda m: True, guard=_guard())
    coord.update(_frame(0., [(160, 60)], frame_id='A'))
    row = coord.update(_frame(.2, [(160, 62)], frame_id='B'),
                       scan=_front_blocked_scan())
    assert row['state'] == 'OBSTACLE_BLOCKED'
    assert row['reason'] == 'obstacle_in_path'
    assert row['blocked_action'] == 'forward'
    assert (row['vx'], row['vy'], row['omega']) == (0., 0., 0.)
    assert link.twists[-1] == (0., 0., 0.), 'a blocked action commands zero, not silence'


def test_clear_scan_lets_the_approach_through(tmp_path):
    link = FakeLink()
    coord = dm_api().DualModeCoordinator(
        _config(tmp_path), dm_api().DualModeConfig(search_confirm_frames=1),
        link, motion_enabled=True, switch_mode=lambda m: True, guard=_guard())
    coord.update(_frame(0., [(160, 60)], frame_id='A'))
    row = coord.update(_frame(.2, [(160, 62)], frame_id='B'), scan=_open_scan())
    assert row['state'] == 'APPROACH'
    assert row['vx'] > 0.


def test_blocked_search_spin_reports_the_block(tmp_path):
    link = FakeLink()
    coord = dm_api().DualModeCoordinator(
        _config(tmp_path), dm_api().DualModeConfig(enable_search_spin=True),
        link, motion_enabled=True, switch_mode=lambda m: True, guard=_guard())
    scan = _open_scan()
    for i in range(len(scan['ranges'])):
        angle = scan['angle_min'] + i * scan['angle_increment']
        if abs(math.degrees(angle)) > 135:
            scan['ranges'][i] = 0.08
    row = coord.update(_frame(0., [], frame_id='A'), scan=scan)
    assert row['state'] == 'OBSTACLE_BLOCKED'
    assert link.twists[-1] == (0., 0., 0.)


def test_switch_waits_for_confirmed_stillstand(tmp_path):
    """The H->L switch must not proceed on a fixed delay alone."""
    link = FakeLink()
    switched = []
    coord = dm_api().DualModeCoordinator(
        _config(tmp_path),
        dm_api().DualModeConfig(search_confirm_frames=1, y_switch_thresh=140.,
                                brake_settle_s=.1, warmup_discard_frames=1),
        link, motion_enabled=True,
        switch_mode=lambda m: (switched.append(m), True)[1],
        stop_confirm=_stop(), require_stop_confirmation=True)
    coord.update(_frame(0., [(160, 145)], frame_id='A'))
    moving = {'captured_at': .25, 'wheel_speeds': [.06, .06, .06, .06], 'age_s': 0.0,
              'seq': 1}
    row = coord.update(_frame(.25, [(160, 145)], frame_id='B'), feedback=moving)
    assert row['reason'] == 'awaiting_stillstand'
    assert switched == [], 'the switch must not fire while wheels are turning'
    still = {'captured_at': .30, 'wheel_speeds': [0., 0., 0., 0.], 'age_s': 0.0, 'seq': 2}
    coord.update(_frame(.30, [(160, 145)], frame_id='C'), feedback=still)
    still2 = {'captured_at': .35, 'wheel_speeds': [0., 0., 0., 0.], 'age_s': 0.0, 'seq': 3}
    row2 = coord.update(_frame(.35, [(160, 145)], frame_id='D'), feedback=still2)
    assert switched == ['L']
    assert row2['reason'] == 'mode_switch_sent'


def test_missing_feedback_latches_instead_of_switching(tmp_path):
    link = FakeLink()
    coord = dm_api().DualModeCoordinator(
        _config(tmp_path),
        dm_api().DualModeConfig(search_confirm_frames=1, y_switch_thresh=140.,
                                brake_settle_s=.1, warmup_discard_frames=1),
        link, motion_enabled=True, switch_mode=lambda m: True,
        stop_confirm=_stop(), require_stop_confirmation=True)
    coord.update(_frame(0., [(160, 145)], frame_id='A'))
    row = coord.update(_frame(.25, [(160, 145)], frame_id='B'), feedback=None)
    assert row['state'] == 'FAULT_STOP'
    assert row['reason'] == 'stop_unconfirmed'
    assert link.stops == 1


def test_stale_feedback_latches_instead_of_switching(tmp_path):
    link = FakeLink()
    coord = dm_api().DualModeCoordinator(
        _config(tmp_path),
        dm_api().DualModeConfig(search_confirm_frames=1, y_switch_thresh=140.,
                                brake_settle_s=.1, warmup_discard_frames=1),
        link, motion_enabled=True, switch_mode=lambda m: True,
        stop_confirm=_stop(), require_stop_confirmation=True)
    coord.update(_frame(0., [(160, 145)], frame_id='A'))
    stale = {'captured_at': .25, 'wheel_speeds': [0., 0., 0., 0.], 'age_s': 0.9, 'seq': 1}
    row = coord.update(_frame(.25, [(160, 145)], frame_id='B'), feedback=stale)
    assert row['state'] == 'FAULT_STOP'
    assert row['reason'] == 'stop_unconfirmed'


def test_without_the_gate_the_old_delay_mode_still_works(tmp_path):
    """Backwards compatibility: the delay mode stays available and explicit."""
    link = FakeLink()
    coord = dm_api().DualModeCoordinator(
        _config(tmp_path),
        dm_api().DualModeConfig(search_confirm_frames=1, y_switch_thresh=140.,
                                brake_settle_s=.1),
        link, motion_enabled=True, switch_mode=lambda m: True)
    coord.update(_frame(0., [(160, 145)], frame_id='A'))
    row = coord.update(_frame(.25, [(160, 145)], frame_id='B'))
    assert row['reason'] == 'mode_switch_sent'
