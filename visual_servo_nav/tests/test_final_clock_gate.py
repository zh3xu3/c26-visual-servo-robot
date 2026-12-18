"""Release gate: the final-stop decision trusts only provable clock ordering.

The independent acceptance finding showed a coordinator-level bypass: the first
wheel sample that arrived after the final zero command was used to *define* an
offset, so queued samples captured before the zero (but received after it) were
rebased onto the receipt clock and counted as post-zero stillstand evidence.

These tests encode the replacement contract:

  * the zero instant and wheel capture times must share one explicitly trusted
    monotonic clock; a foreign clock is accepted only with a verified bounded
    mapping, otherwise the source fails closed;
  * freshness is observed at control receipt (``received_at``), never taken from
    a source-supplied ``age_s``;
  * samples captured at/ before zero, in the future, or stale at receipt are
    rejected, and rejection latches ``settle_unconfirmed``;
  * synthetic replay stays possible when the fixture declares that common clock.
"""
import importlib
import json
from pathlib import Path

import pytest


def dm():
    return importlib.import_module('visual_servo_nav.dual_mode')


def stopping():
    return importlib.import_module('visual_servo_nav.stopping')


def _config(tmp_path):
    from visual_servo_nav.config import load_config
    payload = json.loads((Path(__file__).resolve().parents[2] / 'visual_servo_config.json')
                         .read_text(encoding='utf-8'))
    payload['calibrated'] = True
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


def _wheels(t, seq, *, clock=None, speeds=(0., 0., 0., 0.), age=0.0):
    sample = {'captured_at': t, 'wheel_speeds': list(speeds), 'age_s': age, 'seq': seq}
    if clock is not None:
        sample['clock'] = clock
    return sample


def _gate(required_samples=3, **kwargs):
    return stopping().PostZeroStopGate(
        required_samples=required_samples, max_speed=0.01, max_age_s=0.25,
        timeout_s=3.0, **kwargs)


class Rig:
    """Coordinator in GRASP_HIGH_FPS whose next in-tolerance frame arrives."""

    def __init__(self, tmp_path, final_gate, *, clock=None, settle_clock=None):
        self.cfg = _config(tmp_path)
        self.link = FakeLink()
        self.final_gate = final_gate
        self.clock_value = 0.0 if clock is None else float(clock)
        self.dm_cfg = dm().DualModeConfig(
            search_confirm_frames=1, y_switch_thresh=140.0,
            brake_settle_s=.1, warmup_discard_frames=1)
        self.coord = dm().DualModeCoordinator(
            self.cfg, self.dm_cfg, self.link, motion_enabled=True,
            switch_mode=lambda m: True,
            stop_confirm=stopping().StopConfirm(required_samples=1, max_speed=0.01),
            require_stop_confirmation=True, final_stop_gate=final_gate,
            clock=self.now)
        self.coord.update(_frame(0.0, [(170, 146)], mode='H', frame_id=1),
                          feedback=_wheels(0.0, 0, clock='monotonic'))
        self.coord.update(_frame(.2, [(170, 146)], mode='H', frame_id=2),
                          feedback=_wheels(.2, 1, clock='monotonic'))
        self.coord.update(_frame(.4, [], mode='L', frame_id=3),
                          feedback=_wheels(.4, 2, clock='monotonic'))
        self.coord.update(_frame(.5, [], mode='L', frame_id=4),
                          feedback=_wheels(.5, 3, clock='monotonic'))
        assert self.coord.phase == 'GRASP_HIGH_FPS'
        self._next_fid = 100
        self._next_seq = 200

    def now(self):
        return self.clock_value

    def frame(self, t):
        fid = self._next_fid
        self._next_fid += 1
        return _frame(t, [(self.cfg.cx_target, self.cfg.y_bottom_target)],
                      mode='L', frame_id=fid)

    def next_seq(self):
        seq = self._next_seq
        self._next_seq += 1
        return seq

    def drive_to_settle(self, start=1.0, *, receipt_offset=0.0):
        """Feed in-tolerance frames until visual arrival arms the final gate."""
        row = None
        for i in range(12):
            t = start + i * .1
            self.clock_value = t + receipt_offset
            row = self.coord.update(
                self.frame(t),
                feedback=_wheels(t, self.next_seq(), clock='monotonic',
                                 speeds=(.05, .05, .05, .05)))
            if row['state'] in ('SETTLING', 'ARRIVED', 'FAULT_STOP'):
                return row, t
        pytest.fail(f'never reached SETTLING: {row}')

    def feed(self, *, frame_at, captured_at, clock='monotonic', received_at=None,
             seq=None, speeds=(0., 0., 0., 0.), age=0.0):
        # Default receipt is the frame instant: the sample arrived with this step.
        self.clock_value = frame_at if received_at is None else received_at
        return self.coord.update(
            self.frame(frame_at),
            feedback=_wheels(captured_at, self.next_seq() if seq is None else seq,
                             clock=clock, speeds=speeds, age=age),
            received_at=received_at)


# --- the reported bypass ---------------------------------------------------

def test_queued_pre_zero_samples_are_not_rebased_into_arrival(tmp_path):
    """The exact finding: captured at -0.15/-0.14/-0.13, received at +.02/+.04/+.06."""
    rig = Rig(tmp_path, _gate(required_samples=3))
    row, t = rig.drive_to_settle()
    assert row['state'] == 'SETTLING'
    samples = [(t - .15, t + .02), (t - .14, t + .04), (t - .13, t + .06)]
    out = None
    for captured, received in samples:
        out = rig.feed(frame_at=received, captured_at=captured, age=0.0)
    assert out['state'] == 'FAULT_STOP', 'queued pre-zero samples must never arrive'
    assert out['reason'] == 'settle_unconfirmed'
    assert rig.coord.stop_reason == 'settle_unconfirmed'
    assert rig.link.stops == 1
    assert rig.coord.grasp_handoff_ready is False


def test_source_age_alone_cannot_authorize_a_stale_capture(tmp_path):
    """A forged age_s=0 does not hide a 0.6 s transport delay after a valid capture."""
    rig = Rig(tmp_path, _gate(required_samples=3))
    _, t = rig.drive_to_settle()
    row = rig.feed(frame_at=t + .65, captured_at=t + .05, received_at=t + .65,
                   age=0.0)
    assert row['state'] == 'FAULT_STOP'
    assert row['reason'] == 'settle_unconfirmed'
    assert rig.link.stops == 1


def test_future_capture_relative_to_receipt_is_refused(tmp_path):
    rig = Rig(tmp_path, _gate(required_samples=3))
    _, t = rig.drive_to_settle()
    row = rig.feed(frame_at=t + .02, captured_at=t + .5)
    assert row['state'] == 'FAULT_STOP'
    assert row['reason'] == 'settle_unconfirmed'


def test_observed_age_at_receipt_not_frame_time_governs_freshness(tmp_path):
    """The same sample is 0.05 s old at frame time but 0.35 s old at receipt."""
    rig = Rig(tmp_path, _gate(required_samples=3))
    _, t = rig.drive_to_settle()
    row = rig.feed(frame_at=t + .05, captured_at=t + .05, received_at=t + .35)
    assert row['state'] == 'FAULT_STOP'
    assert row['reason'] == 'settle_unconfirmed'


# --- strict post-zero ------------------------------------------------------

def test_sample_captured_exactly_at_zero_earns_no_credit(tmp_path):
    rig = Rig(tmp_path, _gate(required_samples=3))
    _, t = rig.drive_to_settle()
    row = rig.feed(frame_at=t + .02, captured_at=t)
    assert row['state'] == 'FAULT_STOP'
    assert row['reason'] == 'settle_unconfirmed'


def test_zero_is_armed_at_receipt_not_at_camera_capture(tmp_path):
    """A sample taken between frame capture and the zero command is pre-zero."""
    rig = Rig(tmp_path, _gate(required_samples=3))
    _, t = rig.drive_to_settle(receipt_offset=.05)
    # The arrival frame was captured at t; the zero command left at t + .05.
    row = rig.feed(frame_at=t + .11, captured_at=t + .02, received_at=t + .11)
    assert row['state'] == 'FAULT_STOP'
    assert row['reason'] == 'settle_unconfirmed'


def test_malformed_receipt_stamp_fails_closed(tmp_path):
    rig = Rig(tmp_path, _gate(required_samples=3))
    _, t = rig.drive_to_settle()
    row = rig.feed(frame_at=t + .1, captured_at=t + .1,
                   received_at=float('nan'))
    assert row['state'] == 'FAULT_STOP'
    assert row['reason'] == 'settle_unconfirmed'


def test_three_samples_strictly_after_zero_still_arrive(tmp_path):
    rig = Rig(tmp_path, _gate(required_samples=3))
    _, t = rig.drive_to_settle()
    out = None
    for k in range(3):
        tt = t + .1 * (k + 1)
        out = rig.feed(frame_at=tt, captured_at=tt)
        if k < 2:
            assert out['state'] == 'SETTLING'
    assert out['state'] == 'ARRIVED'
    assert rig.link.stops == 1
    assert rig.coord.grasp_handoff_ready is True


# --- clock domains ---------------------------------------------------------

@pytest.mark.parametrize('clock', [None, 'wheel', 'wall'])
def test_unknown_or_foreign_clock_fails_closed(tmp_path, clock):
    rig = Rig(tmp_path, _gate(required_samples=3))
    _, t = rig.drive_to_settle()
    row = rig.feed(frame_at=t + .1, captured_at=t + .1, clock=clock)
    assert row['state'] == 'FAULT_STOP'
    assert row['reason'] == 'settle_unconfirmed'
    assert rig.link.stops == 1


# --- follow-up rejection: arm after zero submission, deadline on receipt ----

def test_zero_is_armed_after_submission_not_at_frame_capture(tmp_path):
    """Receipts lag capture by .15 s; samples captured before the real zero fail.

    Align frames are captured through t=1.4 but received at 1.55, which is when
    the zero command actually left. Readings captured 1.42/1.44/1.46 are
    therefore pre-zero even though their observed age at receipt is only .15 s.
    """
    rig = Rig(tmp_path, _gate(required_samples=3))
    row, t = rig.drive_to_settle(receipt_offset=.15)
    assert row['state'] == 'SETTLING'
    assert rig.final_gate.armed_at == pytest.approx(t + .15)
    out = None
    for captured, received in ((1.42, 1.57), (1.44, 1.59), (1.46, 1.61)):
        out = rig.feed(frame_at=received, captured_at=captured, received_at=received,
                       age=received - captured)
    assert out['state'] == 'FAULT_STOP'
    assert out['reason'] == 'settle_unconfirmed'
    assert rig.link.stops == 1


def test_deadline_is_judged_on_receipt_before_granting_arrival(tmp_path):
    """+.04/.08/.31 on a .3 s deadline must time out, not arrive."""
    rig = Rig(tmp_path, _gate(required_samples=3))
    rig.final_gate.timeout_s = .3
    _, t = rig.drive_to_settle()
    out = None
    for dt in (.04, .08, .31):
        out = rig.feed(frame_at=t + dt, captured_at=t + dt, received_at=t + dt,
                       age=0.0)
    assert out['state'] == 'FAULT_STOP'
    assert out['reason'] == 'settle_timeout'
    assert rig.coord.grasp_handoff_ready is False
    assert rig.link.stops == 1


def test_deadline_control_inside_the_window_still_arrives(tmp_path):
    rig = Rig(tmp_path, _gate(required_samples=3))
    rig.final_gate.timeout_s = .3
    _, t = rig.drive_to_settle()
    out = None
    for dt in (.04, .08, .12):
        out = rig.feed(frame_at=t + dt, captured_at=t + dt, received_at=t + dt,
                       age=0.0)
        if dt < .12:
            assert out['state'] == 'SETTLING'
    assert out['state'] == 'ARRIVED'
    assert rig.link.stops == 1


def test_equal_capture_timestamps_add_no_credit(tmp_path):
    rig = Rig(tmp_path, _gate(required_samples=3))
    _, t = rig.drive_to_settle()
    for k in range(6):
        row = rig.feed(frame_at=t + .1 + k * .01, captured_at=t + .1,
                       received_at=t + .1 + k * .01, age=0.0)
        assert row['state'] == 'SETTLING', 'equal capture times are not new evidence'


def test_missing_sequence_number_fails_closed(tmp_path):
    rig = Rig(tmp_path, _gate(required_samples=3))
    _, t = rig.drive_to_settle()
    sample = _wheels(t + .1, 0)
    sample.pop('seq')
    row = rig.coord.update(rig.frame(t + .1), feedback=sample,
                           received_at=t + .1)
    assert row['state'] == 'FAULT_STOP'
    assert row['reason'] == 'settle_unconfirmed'


def test_mapping_uncertainty_is_used_pessimistically_for_freshness(tmp_path):
    """A conservative error band can make an otherwise fresh sample stale."""
    mapping = stopping().ClockMapping(
        source_clock='wheel', trusted_clock='monotonic', offset_s=-8.6,
        error_s=.2, verified=True)
    rig = Rig(tmp_path, _gate(required_samples=3, mappings=[mapping]))
    _, t = rig.drive_to_settle()
    nominal = t + .1
    # Nominal age .1 s; pessimistic age .3 s exceeds max_age_s=.25.
    row = rig.feed(frame_at=t + .2, captured_at=nominal + 8.6, clock='wheel',
                   received_at=t + .2)
    assert row['state'] == 'FAULT_STOP'
    assert row['reason'] == 'settle_unconfirmed'


def test_verified_clock_mapping_is_accepted(tmp_path):
    mapping = stopping().ClockMapping(
        source_clock='wheel', trusted_clock='monotonic', offset_s=-8.6,
        error_s=.01, verified=True)
    rig = Rig(tmp_path, _gate(required_samples=3, mappings=[mapping]))
    _, t = rig.drive_to_settle()
    out = None
    for k in range(3):
        mapped = t + .1 * (k + 1)
        out = rig.feed(frame_at=mapped, captured_at=mapped + 8.6,
                       clock='wheel', received_at=mapped)
        if k < 2:
            assert out['state'] == 'SETTLING'
    assert out['state'] == 'ARRIVED'
    assert rig.link.stops == 1


def test_unverified_clock_mapping_fails_closed(tmp_path):
    mapping = stopping().ClockMapping(
        source_clock='wheel', trusted_clock='monotonic', offset_s=-8.6,
        error_s=0.0, verified=False)
    rig = Rig(tmp_path, _gate(required_samples=3, mappings=[mapping]))
    _, t = rig.drive_to_settle()
    row = rig.feed(frame_at=t + .1, captured_at=t + .1 + 8.6, clock='wheel')
    assert row['state'] == 'FAULT_STOP'
    assert row['reason'] == 'settle_unconfirmed'


def test_mapping_error_band_crossing_zero_fails_closed(tmp_path):
    """Mapped capture is nominally after zero, but its error bound reaches it."""
    mapping = stopping().ClockMapping(
        source_clock='wheel', trusted_clock='monotonic', offset_s=-8.6,
        error_s=.06, verified=True)
    rig = Rig(tmp_path, _gate(required_samples=3, mappings=[mapping]))
    _, t = rig.drive_to_settle()
    nominal = t + .05
    row = rig.feed(frame_at=t + .1, captured_at=nominal + 8.6, clock='wheel',
                   received_at=t + .1)
    assert row['state'] == 'FAULT_STOP'
    assert row['reason'] == 'settle_unconfirmed'


def test_mapping_for_another_clock_does_not_apply(tmp_path):
    mapping = stopping().ClockMapping(
        source_clock='wheel', trusted_clock='monotonic', offset_s=-8.6,
        error_s=.01, verified=True)
    rig = Rig(tmp_path, _gate(required_samples=3, mappings=[mapping]))
    _, t = rig.drive_to_settle()
    row = rig.feed(frame_at=t + .1, captured_at=t + .1, clock='camera')
    assert row['state'] == 'FAULT_STOP'
    assert row['reason'] == 'settle_unconfirmed'


def test_gate_refuses_a_mapping_that_targets_another_trusted_clock(tmp_path):
    mapping = stopping().ClockMapping(
        source_clock='wheel', trusted_clock='wheel_clock', offset_s=0.0,
        error_s=.01, verified=True)
    with pytest.raises(ValueError):
        _gate(required_samples=3, mappings=[mapping])


def test_clock_mapping_must_be_declared_verified(tmp_path):
    with pytest.raises(ValueError):
        stopping().ClockMapping(source_clock='wheel', trusted_clock='monotonic',
                                offset_s=0.0, error_s=.01, verified='yes')
