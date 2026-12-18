"""Release gate: final L-phase arrival needs an independent, post-zero standstill.

``_step_grasp`` used to propagate ``ServoSession``'s visual ARRIVED straight to a
terminal state. Visual alignment proves the block is framed, not that the chassis
stopped. This suite encodes the gate:

  * arrival commands zero, then waits for **fresh wheel feedback captured after
    that zero command**;
  * samples must be distinct, contiguous and valid;
  * feedback seen before the final zero command earns no credit;
  * only then does ARRIVED become terminal (with ``$DST!``);
  * missing / invalid / expired proof or a fault fails closed and cannot resume.
"""
import importlib
import json
from pathlib import Path

import pytest


def dm():
    return importlib.import_module('visual_servo_nav.dual_mode')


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


def _detection(cx, yb):
    w = h = 24.0
    return {'color': 'red', 'box_xywh': [cx - w / 2., yb - h, w, h]}


def _frame(now, boxes, *, mode='L', frame_id=None):
    return {'captured_at': now, 'age_s': 0.0, 'mode': mode,
            'detections': {'accepted': [_detection(cx, yb) for cx, yb in boxes],
                           'rejected': []},
            'frame_id': frame_id}


COMMON_CLOCK = 'monotonic'


def _still(t, seq):
    return {'captured_at': t, 'wheel_speeds': [0., 0., 0., 0.], 'age_s': 0.0,
            'seq': seq, 'clock': COMMON_CLOCK}


def _moving(t, seq):
    return {'captured_at': t, 'wheel_speeds': [.05, .05, .05, .05], 'age_s': 0.0,
            'seq': seq, 'clock': COMMON_CLOCK}


class Rig:
    """Coordinator already in GRASP_HIGH_FPS, ready to arrive.

    The *braking* stop gate is satisfied with a single sample so the rig reaches
    the grasp phase quickly; the gate under test here is the independent
    *post-zero final* gate, which keeps the requested sample count.
    """

    def __init__(self, tmp_path, *, required_samples=3, calibrated=True,
                 final_timeout_s=3.0):
        self.cfg = _config(tmp_path, calibrated=calibrated)
        self.link = FakeLink()
        self.required = required_samples
        self.gate = stopping().StopConfirm(required_samples=1, max_speed=0.01)
        self.final_gate = stopping().PostZeroStopGate(
            required_samples=required_samples, max_speed=0.01, timeout_s=final_timeout_s)
        self.dm_cfg = dm().DualModeConfig(search_confirm_frames=1, y_switch_thresh=140.0,
                                          brake_settle_s=.1, warmup_discard_frames=1)
        self.coord = dm().DualModeCoordinator(
            self.cfg, self.dm_cfg, self.link, motion_enabled=True,
            switch_mode=lambda m: True, stop_confirm=self.gate,
            require_stop_confirmation=True, final_stop_gate=self.final_gate)
        self.coord.update(_frame(0.0, [(170, 146)], mode='H', frame_id=1),
                          feedback=_still(0.0, 0))
        assert self.coord.phase == 'BRAKE_SWITCH'
        self.coord.update(_frame(.2, [(170, 146)], mode='H', frame_id=2),
                          feedback=_still(.2, 1))
        self.coord.update(_frame(.4, [], mode='L', frame_id=3), feedback=_still(.4, 2))
        self.coord.update(_frame(.5, [], mode='L', frame_id=4), feedback=_still(.5, 3))
        assert self.coord.phase == 'GRASP_HIGH_FPS'
        self._next_fid = 100
        self._next_seq = 200

    def frame_at(self, t, boxes, *, mode='L'):
        fid = self._next_fid
        self._next_fid += 1
        return _frame(t, boxes, mode=mode, frame_id=fid)

    def arrive_frame(self, t):
        return self.frame_at(t, [(self.cfg.cx_target, self.cfg.y_bottom_target)])

    def still(self, t):
        seq = self._next_seq
        self._next_seq += 1
        return _still(t, seq)

    def moving(self, t):
        seq = self._next_seq
        self._next_seq += 1
        return _moving(t, seq)

    def drive_to_settle(self, *, feedback_for=None, start=1.0):
        """Feed in-tolerance L frames until the coordinator starts SETTLING.

        ``feedback_for(t)`` supplies the wheel sample for each frame; the default
        reports motion so the settle window never closes during the drive.
        """
        feedback_for = feedback_for or (lambda t: self.moving(t))
        row = None
        for i in range(12):
            t = start + i * .1
            row = self.coord.update(self.arrive_frame(t), feedback=feedback_for(t))
            if row['state'] in ('SETTLING', 'ARRIVED', 'FAULT_STOP'):
                return row, t
        return row, start + 1.1


# --- the gate itself -------------------------------------------------------

def test_visual_arrival_alone_is_not_terminal(tmp_path):
    rig = Rig(tmp_path)
    row, t = rig.drive_to_settle()
    assert row['state'] == 'SETTLING', 'visual alignment must not be terminal by itself'
    assert row['reason'] == 'settling_after_zero'
    assert rig.coord.latched is False
    assert rig.link.stops == 0
    assert (row['vx'], row['vy'], row['omega']) == (0., 0., 0.)


def test_arrival_becomes_terminal_only_after_fresh_standstill(tmp_path):
    rig = Rig(tmp_path, required_samples=3)
    _, t = rig.drive_to_settle()
    out = None
    for k in range(3):
        out = rig.coord.update(rig.arrive_frame(t + (k + 1) * .1),
                               feedback=rig.still(t + (k + 1) * .1))
        if k < 2:
            assert out['state'] == 'SETTLING'
    assert out['state'] == 'ARRIVED'
    assert rig.coord.latched is True and rig.coord.stop_reason == 'arrived'
    assert rig.link.stops == 1
    assert out['grasp_handoff'] is True


def test_feedback_before_the_final_zero_earns_no_credit(tmp_path):
    """Pre-braking still samples must not be reused to confirm final arrival."""
    rig = Rig(tmp_path, required_samples=3)
    # The rig already fed three identical still samples during H/BRAKE. They must
    # not count toward the final L-phase standstill.
    row, t = rig.drive_to_settle()
    assert row['state'] == 'SETTLING'
    assert rig.coord.latched is False
    assert rig.link.stops == 0


def test_moving_wheels_block_terminal_arrival(tmp_path):
    rig = Rig(tmp_path, required_samples=2)
    row, _ = rig.drive_to_settle()
    assert row['state'] == 'SETTLING'
    assert rig.link.stops == 0
    assert (row['vx'], row['vy'], row['omega']) == (0., 0., 0.)


def test_non_contiguous_samples_do_not_accumulate(tmp_path):
    """A still sample, then a moving one, resets the final confirmation count."""
    rig = Rig(tmp_path, required_samples=3)
    _, t = rig.drive_to_settle()
    t1 = t + .1
    rig.coord.update(rig.arrive_frame(t1), feedback=rig.still(t1))
    t2 = t + .2
    rig.coord.update(rig.arrive_frame(t2), feedback=rig.still(t2))
    t3 = t + .3
    moved = rig.coord.update(rig.arrive_frame(t3), feedback=rig.moving(t3))
    assert moved['state'] == 'SETTLING', 'motion during settle must not confirm'
    t4 = t + .4
    row = rig.coord.update(rig.arrive_frame(t4), feedback=rig.still(t4))
    assert row['state'] == 'SETTLING', 'the count must restart after motion'


def test_duplicate_feedback_sequence_does_not_confirm(tmp_path):
    rig = Rig(tmp_path, required_samples=2)
    _, t = rig.drive_to_settle()
    repeated = _still(t + .5, 999)
    # Stay inside the receipt-freshness window: the sample is replayed, not stale.
    for k in range(6):
        row = rig.coord.update(rig.arrive_frame(t + .5 + k * .02), feedback=repeated)
        assert row['state'] == 'SETTLING', 'a repeated sample is not new evidence'
    assert rig.coord.latched is False


def test_expired_feedback_fails_closed(tmp_path):
    rig = Rig(tmp_path, required_samples=2)
    _, t = rig.drive_to_settle()
    stale = {'captured_at': t + .1, 'wheel_speeds': [0., 0., 0., 0.], 'age_s': 0.9,
             'seq': 500}
    row = rig.coord.update(rig.arrive_frame(t + .1), feedback=stale)
    assert row['state'] == 'FAULT_STOP'
    assert row['reason'] == 'settle_unconfirmed'
    assert rig.link.stops == 1


def test_missing_feedback_fails_closed(tmp_path):
    rig = Rig(tmp_path, required_samples=2)
    _, t = rig.drive_to_settle()
    row = rig.coord.update(rig.arrive_frame(t + .1), feedback=None)
    assert row['state'] == 'FAULT_STOP'
    assert row['reason'] == 'settle_unconfirmed'
    assert rig.link.stops == 1


def test_invalid_feedback_fails_closed(tmp_path):
    rig = Rig(tmp_path, required_samples=2)
    _, t = rig.drive_to_settle()
    bad = {'captured_at': t + .1, 'wheel_speeds': [0., 0., 0., float('nan')],
           'age_s': 0.0, 'seq': 501}
    row = rig.coord.update(rig.arrive_frame(t + .1), feedback=bad)
    assert row['state'] == 'FAULT_STOP'
    assert row['reason'] == 'settle_unconfirmed'


def test_settle_timeout_fails_closed(tmp_path):
    """Feedback keeps arriving but never proves standstill: bounded window ends it."""
    rig = Rig(tmp_path, required_samples=5, final_timeout_s=1.0)
    _, t = rig.drive_to_settle()
    row = None
    for k in range(1, 40):
        row = rig.coord.update(rig.arrive_frame(t + k * .2),
                               feedback=rig.moving(t + k * .2))
        if row['state'] == 'FAULT_STOP':
            break
    assert row['state'] == 'FAULT_STOP'
    assert row['reason'] == 'settle_timeout'
    assert rig.link.stops == 1


def test_motion_cannot_resume_after_terminal_arrival(tmp_path):
    rig = Rig(tmp_path, required_samples=2)
    _, t = rig.drive_to_settle()
    out = None
    for k in range(2):
        out = rig.coord.update(rig.arrive_frame(t + (k + 1) * .1),
                               feedback=rig.still(t + (k + 1) * .1))
    assert out['state'] == 'ARRIVED'
    commands_after_arrival = len(rig.link.twists)
    stops_after_arrival = rig.link.stops
    for k in range(4):
        tt = t + 1.0 + k * .1
        again = rig.coord.update(rig.frame_at(tt, [(40., 40.)]),
                                 feedback=rig.still(tt))
        assert again['state'] == 'ARRIVED'
        assert (again['vx'], again['vy'], again['omega']) == (0., 0., 0.)
    assert len(rig.link.twists) == commands_after_arrival
    assert rig.link.stops == stops_after_arrival


def test_grasp_handoff_is_withheld_during_the_settle_window(tmp_path):
    """No grasp handoff signal until the standstill gate closes."""
    rig = Rig(tmp_path, required_samples=3)
    row, t = rig.drive_to_settle()
    assert row['state'] == 'SETTLING'
    assert row.get('grasp_handoff') is not True
    assert rig.coord.grasp_handoff_ready is False
    final = None
    for k in range(3):
        final = rig.coord.update(rig.arrive_frame(t + (k + 1) * .1),
                                 feedback=rig.still(t + (k + 1) * .1))
    assert final['state'] == 'ARRIVED'
    assert rig.coord.grasp_handoff_ready is True


def test_dry_run_never_commands_and_never_stops_the_link(tmp_path):
    cfg = _config(tmp_path, calibrated=False)
    link = FakeLink()
    coord = dm().DualModeCoordinator(
        cfg, dm().DualModeConfig(search_confirm_frames=1, y_switch_thresh=140.0),
        link, motion_enabled=False, switch_mode=lambda m: True,
        stop_confirm=stopping().StopConfirm(required_samples=2, max_speed=0.01),
        require_stop_confirmation=True, final_stop_gate=None)
    coord.phase = 'GRASP_HIGH_FPS'
    for i in range(6):
        coord.update(_frame(1.0 + i * .1, [(cfg.cx_target, cfg.y_bottom_target)],
                            mode='L', frame_id=200 + i),
                     feedback=_still(1.0 + i * .1, 300 + i))
    assert link.twists == []
    assert link.stops == 0
