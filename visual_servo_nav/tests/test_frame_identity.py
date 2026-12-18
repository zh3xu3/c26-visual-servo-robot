"""P0 frame identity, target continuity and arrival integrity.

These tests encode the failure modes the dual-mode review found: an arrival
confirmed across a dropout, replayed or out-of-order frames, and targets that
swap identity mid-chase. Each must fail closed rather than arrive.
"""
import importlib
import json
from pathlib import Path

import pytest


def api():
    return importlib.import_module('visual_servo_nav.runner')


def config_module():
    return importlib.import_module('visual_servo_nav.config')


def make_config(tmp_path, calibrated=True, **overrides):
    payload = json.loads((Path(__file__).resolve().parents[2] / 'visual_servo_config.json')
                         .read_text(encoding='utf-8'))
    payload['calibrated'] = calibrated
    for dotted, value in overrides.items():
        node, parts = payload, dotted.split('.')
        for part in parts[:-1]:
            node = node[part]
        node[parts[-1]] = value
    path = tmp_path / 'visual_servo_config.json'
    path.write_text(json.dumps(payload), encoding='utf-8')
    return config_module().load_config(path)


class Recorder:
    def __init__(self):
        self.twists = []
        self.stops = 0
        self.armed = True

    def submit_twist(self, vx, vy, omega):
        self.twists.append((vx, vy, omega))
        return True

    def stop(self):
        self.stops += 1
        self.armed = False
        return True


def detection(cx, y_bottom, color='red', w=40, h=40):
    return {'color': color, 'box_xywh': [cx - w / 2., y_bottom - h, w, h]}


def frame(now, boxes, *, age=0., color='red', frame_id=None):
    accepted = [detection(cx, yb, color) for cx, yb in boxes]
    payload = {'captured_at': now, 'age_s': age,
               'detections': {'accepted': accepted, 'rejected': []}}
    if frame_id is not None:
        payload['frame_id'] = frame_id
    return payload


def armed(tmp_path, **overrides):
    link = Recorder()
    return api().ServoSession(make_config(tmp_path, **overrides), link,
                              motion_enabled=True), link


# --- FALSE ARRIVED ---------------------------------------------------------

def test_dropout_resets_the_arrival_streak(tmp_path):
    """4 in-tolerance frames, one dropout, then one more must NOT arrive."""
    config = make_config(tmp_path)
    session, link = armed(tmp_path)
    y = config.y_bottom_target
    for i in range(config.arrived_confirm_frames - 1):
        out = session.update(frame(i * .1, [(config.cx_target, y)]))
        assert out['state'] != 'ARRIVED'
    dropped = session.update(frame(.35, []))
    assert dropped['state'] == 'WAIT_TARGET'
    again = session.update(frame(.45, [(config.cx_target, y)]))
    assert again['state'] != 'ARRIVED', 'a dropout must break the arrival streak'
    assert session.latched is False


def test_reacquired_target_restarts_the_full_arrival_count(tmp_path):
    config = make_config(tmp_path)
    session, _ = armed(tmp_path)
    y = config.y_bottom_target
    session.update(frame(0., [(config.cx_target, y)]))
    session.update(frame(.1, [(config.cx_target, y)]))
    session.update(frame(.2, []))
    for i in range(config.arrived_confirm_frames - 1):
        out = session.update(frame(.3 + i * .1, [(config.cx_target, y)]))
        assert out['state'] != 'ARRIVED'
    final = session.update(frame(.3 + config.arrived_confirm_frames * .1,
                                [(config.cx_target, y)]))
    assert final['state'] == 'ARRIVED'


def test_short_dropout_still_commands_zero_and_does_not_advance_the_streak(tmp_path):
    session, link = armed(tmp_path)
    session.update(frame(0., [(160, 60)]))
    outage = session.update(frame(.1, []))
    assert (outage['vx'], outage['vy'], outage['omega']) == (0., 0., 0.)
    assert link.twists[-1] == (0., 0., 0.)


# --- frame identity -------------------------------------------------------

def test_duplicate_frame_id_is_not_reprocessed(tmp_path):
    """A repeated source frame must not advance target age or confirmations."""
    config = make_config(tmp_path)
    session, link = armed(tmp_path)
    y = config.y_bottom_target
    first = session.update(frame(0., [(config.cx_target, y)], frame_id='A'))
    assert first['state'] != 'ARRIVED'
    for i in range(config.arrived_confirm_frames * 2):
        repeat = session.update(frame(.1 * (i + 1), [(config.cx_target, y)],
                                     frame_id='A'))
        assert repeat['state'] != 'ARRIVED', 'a stale duplicate frame must not confirm arrival'
        assert repeat['reason'] == 'duplicate_frame'
        assert (repeat['vx'], repeat['vy'], repeat['omega']) == (0., 0., 0.)
    assert session.latched is False
    # A genuinely new frame continues the count.
    fresh = session.update(frame(1.0, [(config.cx_target, y)], frame_id='B'))
    assert fresh['state'] != 'FAULT_STOP'


def test_duplicate_frame_does_not_refresh_target_age(tmp_path):
    session, _ = armed(tmp_path)
    session.update(frame(0., [(160, 60)], frame_id='A'))
    # Duplicates keep arriving while the target is gone: the loss clock must run
    # on real frames only, so this latches once true elapsed exceeds the timeout.
    session.update(frame(.05, [], frame_id='B'))
    session.update(frame(.1, [], frame_id='B'))
    late = session.update(frame(.4, [], frame_id='C'))
    assert late['state'] == 'FAULT_STOP'
    assert late['reason'] == 'target_lost'


def test_regressing_frame_id_latches_a_fault(tmp_path):
    session, link = armed(tmp_path)
    session.update(frame(0., [(160, 60)], frame_id=5))
    out = session.update(frame(.1, [(160, 60)], frame_id=4))
    assert out['state'] == 'FAULT_STOP'
    assert out['reason'] == 'frame_regression'
    assert link.stops == 1


def test_out_of_order_timestamps_still_latch(tmp_path):
    session, _ = armed(tmp_path)
    session.update(frame(1., [(160, 60)], frame_id=2))
    out = session.update(frame(.5, [(160, 60)], frame_id=3))
    assert out['state'] == 'FAULT_STOP'
    assert out['reason'] == 'timestamp_regression'


def test_over_age_frame_latches_a_fault(tmp_path):
    session, _ = armed(tmp_path)
    session.update(frame(0., [(160, 60)], frame_id=1))
    out = session.update(frame(.1, [(160, 60)], age=.9, frame_id=2))
    assert out['state'] == 'FAULT_STOP'
    assert out['reason'] == 'stale_frame'


# --- target identity continuity ------------------------------------------

def test_target_swap_beyond_the_jump_radius_is_not_followed(tmp_path):
    """Two same-colour blocks: losing the tracked one must not grab its neighbour."""
    session, link = armed(tmp_path)
    session.update(frame(0., [(120, 120)], frame_id=1))
    # Tracked block gone; a same-colour distractor appears far away.
    out = session.update(frame(.1, [(280, 200)], frame_id=2))
    assert out['state'] == 'WAIT_TARGET'
    assert (out['vx'], out['vy'], out['omega']) == (0., 0., 0.)
    assert link.stops == 0


def test_ambiguous_identity_latches_when_the_gap_exceeds_the_timeout(tmp_path):
    session, link = armed(tmp_path)
    session.update(frame(0., [(120, 120)], frame_id=1))
    session.update(frame(.1, [(280, 200)], frame_id=2))
    fault = session.update(frame(.5, [(280, 200)], frame_id=3))
    assert fault['state'] == 'FAULT_STOP'
    assert fault['reason'] == 'target_lost'


def test_arrival_requires_the_same_tracked_target(tmp_path):
    config = make_config(tmp_path)
    session, _ = armed(tmp_path)
    y = config.y_bottom_target
    for i in range(config.arrived_confirm_frames - 1):
        session.update(frame(i * .1, [(config.cx_target, y)], frame_id=i))
    # A different block, far from the tracked one, is not evidence of arrival.
    out = session.update(frame(.5, [(config.cx_target + 200, y)], frame_id=99))
    assert out['state'] == 'WAIT_TARGET'
    assert session.latched is False


def test_no_motion_after_arrival_even_with_new_targets(tmp_path):
    config = make_config(tmp_path)
    session, link = armed(tmp_path)
    y = config.y_bottom_target
    for i in range(config.arrived_confirm_frames):
        out = session.update(frame(i * .1, [(config.cx_target, y)], frame_id=i))
    assert out['state'] == 'ARRIVED'
    stops_after_arrival = link.stops
    for i in range(3):
        again = session.update(frame(1. + i * .1, [(40, 40)], frame_id=100 + i))
        assert again['state'] == 'ARRIVED'
        assert (again['vx'], again['vy'], again['omega']) == (0., 0., 0.)
    assert link.stops == stops_after_arrival


def test_missing_frame_id_is_accepted_for_legacy_sources(tmp_path):
    """Sources without frame identity keep working; identity is then unknown."""
    session, _ = armed(tmp_path)
    out = session.update(frame(0., [(160, 60)]))
    assert out['state'] in ('APPROACH', 'FINE_ALIGN')
