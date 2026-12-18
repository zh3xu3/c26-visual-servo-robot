"""P0 dual-mode identity: same target, same mode, distinct source frames.

H-mode needs two confirming frames bound to one target; L-mode arrival needs
``arrived_confirm_frames`` distinct in-tolerance frames. Dropouts, mode changes
and duplicated source frames all restart the confirmation.
"""
import importlib
import json
from pathlib import Path

import pytest


def api():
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
    def __init__(self, armed=True):
        self.armed = armed
        self.twists = []
        self.stops = 0
        self.servo_calls = []

    def submit_twist(self, vx, vy, omega):
        self.twists.append((vx, vy, omega))
        return True

    def stop(self):
        self.stops += 1
        self.armed = False
        return True

    def send_servos(self, targets, time_ms):
        self.servo_calls.append((dict(targets), time_ms))
        return True


def _det(cx, yb, color='red'):
    w = h = 24.0
    return {'color': color, 'box_xywh': [cx - w / 2., yb - h, w, h]}


def _frame(now, boxes, *, mode='H', age=0., frame_id=None, color='red'):
    payload = {'captured_at': now, 'age_s': age, 'mode': mode,
               'detections': {'accepted': [_det(cx, yb, color) for cx, yb in boxes],
                              'rejected': []}}
    if frame_id is not None:
        payload['frame_id'] = frame_id
    return payload


def _coord(tmp_path, link, **dual):
    cfg = _config(tmp_path)
    dm = api().DualModeConfig(**dual)
    return api().DualModeCoordinator(cfg, dm, link, motion_enabled=True,
                                     switch_mode=lambda m: True)


# --- H-mode confirmation -------------------------------------------------

def test_h_mode_confirmation_requires_distinct_frames(tmp_path):
    link = FakeLink()
    coord = _coord(tmp_path, link, search_confirm_frames=2)
    first = coord.update(_frame(0., [(200, 80)], frame_id='A'))
    assert first['state'] == 'SEARCH_CONFIRM'
    repeat = coord.update(_frame(.1, [(200, 80)], frame_id='A'))
    assert repeat['reason'] == 'duplicate_frame'
    assert repeat['state'] != 'APPROACH'
    assert (repeat['vx'], repeat['vy'], repeat['omega']) == (0., 0., 0.)
    # A genuinely new frame completes the confirmation and starts approaching.
    done = coord.update(_frame(.2, [(200, 81)], frame_id='B'))
    assert done['state'] == 'APPROACH'
    assert done['vx'] > 0.


def test_h_mode_confirmation_restarts_after_a_dropout(tmp_path):
    link = FakeLink()
    coord = _coord(tmp_path, link, search_confirm_frames=2)
    coord.update(_frame(0., [(200, 80)], frame_id='A'))
    gap = coord.update(_frame(.1, [], frame_id='B'))
    assert gap['state'] == 'WAIT_TARGET'
    back = coord.update(_frame(.2, [(200, 80)], frame_id='C'))
    assert back['state'] == 'SEARCH_CONFIRM', 'a dropout must restart the H confirmation'
    assert (back['vx'], back['vy'], back['omega']) == (0., 0., 0.)


def test_h_mode_confirmation_restarts_when_the_target_jumps(tmp_path):
    link = FakeLink()
    coord = _coord(tmp_path, link, search_confirm_frames=2)
    coord.update(_frame(0., [(120, 90)], frame_id='A'))
    # Different block, far outside the jump radius: identity is not continuous.
    jumped = coord.update(_frame(.1, [(280, 90)], frame_id='B'))
    assert jumped['state'] == 'SEARCH_CONFIRM'
    assert (jumped['vx'], jumped['vy'], jumped['omega']) == (0., 0., 0.)


# --- mode-generation identity --------------------------------------------

def test_pre_switch_h_frame_cannot_seed_the_grasp_confirmation(tmp_path):
    """Frames from before the switch must not count toward L arrival."""
    link = FakeLink()
    cfg = _config(tmp_path)
    dm = api().DualModeConfig(search_confirm_frames=1, y_switch_thresh=140.,
                              brake_settle_s=.1, warmup_discard_frames=1)
    coord = api().DualModeCoordinator(cfg, dm, link, motion_enabled=True,
                                      switch_mode=lambda m: True)
    coord.update(_frame(0., [(160, 145)], mode='H', frame_id='A'))
    # Settle and request the switch.
    coord.update(_frame(.2, [(160, 145)], mode='H', frame_id='B'))
    assert coord.phase == 'BRAKE_SWITCH'
    # Warmup L frame is discarded.
    coord.update(_frame(.35, [], mode='L', frame_id='C'))
    assert coord.phase == 'GRASP_HIGH_FPS'
    # In-tolerance L frames still need the full count from this generation.
    y = cfg.y_bottom_target
    out = None
    for i in range(cfg.arrived_confirm_frames - 1):
        out = coord.update(_frame(.5 + i * .05, [(cfg.cx_target, y)], mode='L',
                                  frame_id=f'L{i}'))
        assert out['state'] != 'ARRIVED'
    final = coord.update(_frame(.5 + (cfg.arrived_confirm_frames - 1) * .05,
                                [(cfg.cx_target, y)], mode='L', frame_id='final'))
    assert final['state'] == 'ARRIVED'


def test_duplicate_l_frame_does_not_advance_arrival(tmp_path):
    link = FakeLink()
    cfg = _config(tmp_path)
    dm = api().DualModeConfig(search_confirm_frames=1, y_switch_thresh=140.,
                              brake_settle_s=.1, warmup_discard_frames=1)
    coord = api().DualModeCoordinator(cfg, dm, link, motion_enabled=True,
                                      switch_mode=lambda m: True)
    coord.update(_frame(0., [(160, 145)], mode='H', frame_id='A'))
    coord.update(_frame(.2, [(160, 145)], mode='H', frame_id='B'))
    coord.update(_frame(.35, [], mode='L', frame_id='C'))
    y = cfg.y_bottom_target
    first = coord.update(_frame(.5, [(cfg.cx_target, y)], mode='L', frame_id='D'))
    assert first['state'] != 'ARRIVED'
    for i in range(cfg.arrived_confirm_frames * 2):
        repeat = coord.update(_frame(.55 + i * .05, [(cfg.cx_target, y)], mode='L',
                                     frame_id='D'))
        assert repeat['state'] != 'ARRIVED', 'a duplicated L frame must not confirm arrival'
    assert coord.latched is False


def test_dropout_inside_grasp_restarts_arrival(tmp_path):
    link = FakeLink()
    cfg = _config(tmp_path)
    dm = api().DualModeConfig(search_confirm_frames=1, y_switch_thresh=140.,
                              brake_settle_s=.1, warmup_discard_frames=1)
    coord = api().DualModeCoordinator(cfg, dm, link, motion_enabled=True,
                                      switch_mode=lambda m: True)
    coord.update(_frame(0., [(160, 145)], mode='H', frame_id='A'))
    coord.update(_frame(.2, [(160, 145)], mode='H', frame_id='B'))
    coord.update(_frame(.35, [], mode='L', frame_id='C'))
    y = cfg.y_bottom_target
    for i in range(cfg.arrived_confirm_frames - 1):
        coord.update(_frame(.5 + i * .05, [(cfg.cx_target, y)], mode='L',
                            frame_id=f'L{i}'))
    gap = coord.update(_frame(.8, [], mode='L', frame_id='gap'))
    assert gap['state'] == 'WAIT_TARGET'
    out = coord.update(_frame(.85, [(cfg.cx_target, y)], mode='L', frame_id='after'))
    assert out['state'] != 'ARRIVED', 'a dropout must restart the L arrival count'


def test_no_motion_after_grasp_arrival(tmp_path):
    link = FakeLink()
    cfg = _config(tmp_path)
    dm = api().DualModeConfig(search_confirm_frames=1, y_switch_thresh=140.,
                              brake_settle_s=.1, warmup_discard_frames=1)
    coord = api().DualModeCoordinator(cfg, dm, link, motion_enabled=True,
                                      switch_mode=lambda m: True)
    coord.update(_frame(0., [(160, 145)], mode='H', frame_id='A'))
    coord.update(_frame(.2, [(160, 145)], mode='H', frame_id='B'))
    coord.update(_frame(.35, [], mode='L', frame_id='C'))
    y = cfg.y_bottom_target
    out = None
    for i in range(cfg.arrived_confirm_frames):
        out = coord.update(_frame(.5 + i * .05, [(cfg.cx_target, y)], mode='L',
                                  frame_id=f'L{i}'))
    assert out['state'] == 'ARRIVED'
    stops = link.stops
    assert link.twists[-1] == (0., 0., 0.) or all(t == (0., 0., 0.) for t in link.twists[-1:])
    for i in range(3):
        again = coord.update(_frame(1. + i * .05, [(40, 40)], mode='L',
                                    frame_id=f'after{i}'))
        assert again['state'] == 'ARRIVED'
        assert (again['vx'], again['vy'], again['omega']) == (0., 0., 0.)
    assert link.stops == stops


def test_regressing_frame_id_latches_a_fault(tmp_path):
    link = FakeLink()
    coord = _coord(tmp_path, link, search_confirm_frames=1)
    coord.update(_frame(0., [(200, 80)], frame_id=10))
    out = coord.update(_frame(.1, [(200, 80)], frame_id=9))
    assert out['state'] == 'FAULT_STOP'
    assert out['reason'] == 'frame_regression'
    assert link.stops == 1
