"""Delivery gate: end-to-end dual-mode sequences through the real coordinator.

A simulated camera, chassis feedback and motion link drive ``DualModeCoordinator``
through one successful run and the declared fault matrix. No serial port, no
camera device, no motion: every test asserts the coordinator refuses rather than
guesses.
"""
import importlib
import json
import math
from pathlib import Path

import pytest


def dm():
    return importlib.import_module('visual_servo_nav.dual_mode')


def obstacles():
    return importlib.import_module('visual_servo_nav.obstacles')


def stopping():
    return importlib.import_module('visual_servo_nav.stopping')


def _config(tmp_path, calibrated=True):
    from visual_servo_nav.config import load_config
    payload = json.loads((Path(__file__).resolve().parents[2] / 'visual_servo_config.json')
                         .read_text(encoding='utf-8'))
    payload['calibrated'] = calibrated
    p = tmp_path / 'servo.json'
    p.write_text(json.dumps(payload), encoding='utf-8')
    return load_config(p)


class SimLink:
    """Simulated MotionLink: records every command and never moves anything."""

    def __init__(self):
        self.armed = True
        self.commands = []
        self.stops = 0
        self.armed_requests = 0

    def request_arm(self):
        self.armed_requests += 1
        self.armed = True
        return True

    def submit_twist(self, vx, vy, omega):
        self.commands.append((vx, vy, omega))
        return True

    def stop(self):
        self.stops += 1
        self.armed = False
        return True


def _detection(cx, yb, color='red'):
    w = h = 24.0
    return {'color': color, 'box_xywh': [cx - w / 2., yb - h, w, h]}


class SimCamera:
    """Feeds frames with monotonic ids, honouring the current resolution mode."""

    def __init__(self, script):
        self.script = list(script)
        self.index = 0
        self.mode = 'H'
        self.frame_id = 0
        self.switch_calls = []

    def set_mode(self, mode):
        if mode not in ('H', 'L'):
            raise ValueError('bad mode')
        self.switch_calls.append(mode)
        self.mode = mode
        return True

    def grab(self):
        if self.index >= len(self.script):
            return None
        step = self.script[self.index]
        self.index += 1
        self.frame_id += 1
        boxes = step.get(self.mode, [])
        return {
            'captured_at': step['t'],
            'age_s': step.get('age', 0.0),
            'mode': self.mode,
            'frame_id': self.frame_id,
            'detections': {'accepted': [_detection(cx, yb) for cx, yb in boxes],
                           'rejected': []},
        }


def _coord(tmp_path, link, camera, *, guard=None, stop_confirm=None,
           require_stop=False, **dual):
    cfg = _config(tmp_path)
    dm_cfg = dm().DualModeConfig(**dual)
    return dm().DualModeCoordinator(
        cfg, dm_cfg, link, motion_enabled=True, switch_mode=camera.set_mode,
        guard=guard, stop_confirm=stop_confirm,
        require_stop_confirmation=require_stop)


def _scan(front=5.0):
    n = 360
    ranges = [5.0] * n
    for i in range(n):
        angle = -math.pi + i * (2 * math.pi / n)
        if abs(math.degrees(angle)) <= 45:
            ranges[i] = front
    return {'ranges': ranges, 'angle_min': -math.pi,
            'angle_increment': 2 * math.pi / n, 'mount_yaw': 0.0, 'age_s': 0.0}


def _still(t, seq):
    return {'captured_at': t, 'wheel_speeds': [0., 0., 0., 0.], 'age_s': 0.0, 'seq': seq}


def _moving(t, seq):
    return {'captured_at': t, 'wheel_speeds': [.08, .08, .08, .08], 'age_s': 0.0,
            'seq': seq}


# --- happy path ------------------------------------------------------------

def test_happy_path_search_brake_switch_grasp_arrive(tmp_path):
    camera = SimCamera([
        {'t': 0.0, 'H': [(200, 80)]},          # acquire, offset right, far
        {'t': 0.3, 'H': [(190, 100)]},         # approach
        {'t': 0.6, 'H': [(170, 146)]},         # reach switch line
        {'t': 0.9, 'H': [(170, 146)]},         # settle -> switch sent
        {'t': 1.1, 'L': []},                   # warmup discard 1
        {'t': 1.2, 'L': []},                   # warmup discard 2
        {'t': 1.3, 'L': [(160, 190)]},         # fine align
        {'t': 1.4, 'L': [(160, 198)]},
        {'t': 1.5, 'L': [(160, 200)]},
        {'t': 1.6, 'L': [(160, 200)]},
        {'t': 1.7, 'L': [(160, 200)]},
        {'t': 1.8, 'L': [(160, 200)]},
        {'t': 1.9, 'L': [(160, 200)]},
    ])
    link = SimLink()
    coord = _coord(tmp_path, link, camera, search_confirm_frames=1,
                   y_switch_thresh=140.0, brake_settle_s=.1, warmup_discard_frames=2)
    phases, states = [], []
    for _ in range(len(camera.script)):
        frame = camera.grab()
        if frame is None:
            break
        row = coord.update(frame)
        phases.append(row['phase'])
        states.append(row['state'])
        if row['state'] in ('ARRIVED', 'FAULT_STOP'):
            break
    assert 'SEARCH_HIGH_RES' in phases
    assert 'BRAKE_SWITCH' in phases
    assert 'GRASP_HIGH_FPS' in phases
    assert states[-1] == 'ARRIVED'
    assert coord.latched is True and coord.stop_reason == 'arrived'
    assert camera.switch_calls == ['L']
    assert link.stops == 1
    assert link.commands[-1] == (0., 0., 0.)


# --- fault matrix ---------------------------------------------------------

def test_duplicate_frames_block_progress_entirely(tmp_path):
    """A frozen camera serving one frame repeatedly must never arrive."""
    camera = SimCamera([{'t': 0.0, 'H': [(200, 80)]}])
    link = SimLink()
    coord = _coord(tmp_path, link, camera, search_confirm_frames=2)
    coord.update(camera.grab())
    # Simulate the same frame id being served again and again.
    for i in range(6):
        dup = {'captured_at': .1 * (i + 1), 'age_s': 0.0, 'mode': 'H',
               'frame_id': 1,
               'detections': {'accepted': [_detection(200, 80)], 'rejected': []}}
        row = coord.update(dup)
        assert row['reason'] == 'duplicate_frame'
        assert (row['vx'], row['vy'], row['omega']) == (0., 0., 0.)
    assert coord.latched is False
    assert coord.phase == 'SEARCH_HIGH_RES'


def test_out_of_order_frames_latch(tmp_path):
    camera = SimCamera([{'t': 1.0, 'H': [(200, 80)]}])
    link = SimLink()
    coord = _coord(tmp_path, link, camera, search_confirm_frames=1)
    coord.update(camera.grab())
    stale = {'captured_at': .5, 'age_s': 0.0, 'mode': 'H', 'frame_id': 99,
             'detections': {'accepted': [_detection(200, 80)], 'rejected': []}}
    row = coord.update(stale)
    assert row['state'] == 'FAULT_STOP'
    assert row['reason'] == 'timestamp_regression'
    assert link.stops == 1


def test_target_disappears_latches_after_the_loss_timeout(tmp_path):
    camera = SimCamera([
        {'t': 0.0, 'H': [(200, 80)]},
        {'t': 0.1, 'H': []},
        {'t': 0.5, 'H': []},
    ])
    link = SimLink()
    coord = _coord(tmp_path, link, camera, search_confirm_frames=1)
    rows = []
    for _ in range(len(camera.script)):
        rows.append(coord.update(camera.grab()))
    assert rows[1]['state'] == 'WAIT_TARGET'
    assert (rows[1]['vx'], rows[1]['vy'], rows[1]['omega']) == (0., 0., 0.)
    assert rows[2]['state'] == 'FAULT_STOP'
    assert rows[2]['reason'] == 'target_lost'
    assert link.stops == 1


def test_obstacle_appears_mid_approach_and_stops_the_chassis(tmp_path):
    camera = SimCamera([
        {'t': 0.0, 'H': [(200, 80)]},
        {'t': 0.2, 'H': [(200, 82)]},
    ])
    link = SimLink()
    guard = obstacles().ObstacleGuard(min_clearance_m=0.15)
    coord = _coord(tmp_path, link, camera, guard=guard, search_confirm_frames=1)
    coord.update(camera.grab(), scan=_scan())
    row = coord.update(camera.grab(), scan=_scan(front=0.08))
    assert row['state'] == 'OBSTACLE_BLOCKED'
    assert link.commands[-1] == (0., 0., 0.)
    assert coord.latched is False


def test_feedback_loss_at_switch_never_proceeds(tmp_path):
    camera = SimCamera([
        {'t': 0.0, 'H': [(170, 146)]},
        {'t': 0.3, 'H': [(170, 146)]},
    ])
    link = SimLink()
    gate = stopping().StopConfirm(required_samples=2, max_speed=0.01)
    coord = _coord(tmp_path, link, camera, stop_confirm=gate, require_stop=True,
                   search_confirm_frames=1, y_switch_thresh=140.0, brake_settle_s=.1)
    coord.update(camera.grab())
    row = coord.update(camera.grab(), feedback=None)
    assert row['state'] == 'FAULT_STOP'
    assert row['reason'] == 'stop_unconfirmed'
    assert camera.switch_calls == [], 'mode must never switch without standstill proof'


def test_wheels_still_turning_at_switch_never_proceeds(tmp_path):
    camera = SimCamera([
        {'t': 0.0, 'H': [(170, 146)]},
        {'t': 0.3, 'H': [(170, 146)]},
        {'t': 0.4, 'H': [(170, 146)]},
    ])
    link = SimLink()
    gate = stopping().StopConfirm(required_samples=2, max_speed=0.01)
    coord = _coord(tmp_path, link, camera, stop_confirm=gate, require_stop=True,
                   search_confirm_frames=1, y_switch_thresh=140.0, brake_settle_s=.1)
    coord.update(camera.grab())
    row = coord.update(camera.grab(), feedback=_moving(.3, 1))
    assert row['reason'] == 'awaiting_stillstand'
    assert camera.switch_calls == []
    row = coord.update(camera.grab(), feedback=_moving(.4, 2))
    assert camera.switch_calls == []


def test_switch_failure_latches_and_stops(tmp_path):
    camera = SimCamera([
        {'t': 0.0, 'H': [(170, 146)]},
        {'t': 0.3, 'H': [(170, 146)]},
    ])
    link = SimLink()

    def broken(_mode):
        raise OSError('serial vanished')

    cfg = _config(tmp_path)
    coord = dm().DualModeCoordinator(
        cfg, dm().DualModeConfig(search_confirm_frames=1, y_switch_thresh=140.,
                                 brake_settle_s=.1),
        link, motion_enabled=True, switch_mode=broken)
    coord.update(camera.grab())
    row = coord.update(camera.grab())
    assert row['state'] == 'FAULT_STOP'
    assert row['reason'] == 'mode_switch_failed'
    assert link.stops == 1


def test_uncalibrated_config_refuses_armed_construction(tmp_path):
    camera = SimCamera([])
    cfg = _config(tmp_path, calibrated=False)
    with pytest.raises(ValueError):
        dm().DualModeCoordinator(cfg, dm().DualModeConfig(), SimLink(),
                                 motion_enabled=True, switch_mode=camera.set_mode)


def test_dry_run_commands_nothing(tmp_path):
    camera = SimCamera([
        {'t': 0.0, 'H': [(200, 80)]},
        {'t': 0.2, 'H': [(200, 82)]},
    ])
    link = SimLink()
    cfg = _config(tmp_path, calibrated=False)
    coord = dm().DualModeCoordinator(
        cfg, dm().DualModeConfig(search_confirm_frames=1), link,
        motion_enabled=False, switch_mode=camera.set_mode)
    for _ in range(len(camera.script)):
        coord.update(camera.grab())
    assert link.commands == []
    assert link.stops == 0
