"""P0 braking and stop-confirmation: fresh wheel feedback gates the handoff.

Visual alignment is not evidence that the chassis stopped. H->L switch and the
grasp handoff require consecutive fresh feedback samples proving near-zero
wheel speed. Missing, stale or non-monotonic feedback must never be read as
"stopped".
"""
import importlib
import json
from pathlib import Path

import pytest


def api():
    return importlib.import_module('visual_servo_nav.stopping')


def _config(tmp_path, calibrated=True):
    from visual_servo_nav.config import load_config
    payload = json.loads((Path(__file__).resolve().parents[2] / 'visual_servo_config.json')
                         .read_text(encoding='utf-8'))
    payload['calibrated'] = calibrated
    p = tmp_path / 'servo.json'
    p.write_text(json.dumps(payload), encoding='utf-8')
    return load_config(p)


def _sample(now, wheels, seq=None, age=0.):
    payload = {'captured_at': now, 'age_s': age}
    payload['wheel_speeds'] = wheels if isinstance(wheels, str) else (
        wheels if wheels is None else list(wheels))
    if seq is not None:
        payload['seq'] = seq
    return payload


# --- still-stand detector -------------------------------------------------

def test_declares_stopped_only_after_consecutive_zero_samples():
    gate = api().StopConfirm(required_samples=3, max_speed=0.01)
    assert gate.update(_sample(0.0, [0, 0, 0, 0])) is False
    assert gate.update(_sample(0.05, [0, 0, 0, 0])) is False
    assert gate.update(_sample(0.10, [0, 0, 0, 0])) is True
    assert gate.stopped is True


def test_one_moving_sample_resets_the_confirm_count():
    gate = api().StopConfirm(required_samples=3, max_speed=0.01)
    gate.update(_sample(0.0, [0, 0, 0, 0]))
    gate.update(_sample(0.05, [0, 0, 0, 0]))
    gate.update(_sample(0.10, [0.05, 0, 0, 0]))
    assert gate.stopped is False
    gate.update(_sample(0.15, [0, 0, 0, 0]))
    assert gate.stopped is False, 'the count restarts after motion'


def test_zero_commands_with_motion_still_in_flight_are_not_stopped():
    """Commanded zero does not prove the wheels stopped."""
    gate = api().StopConfirm(required_samples=2, max_speed=0.01)
    for i in range(5):
        assert gate.update(_sample(i * .05, [0.08, 0.08, 0.08, 0.08])) is False
    assert gate.stopped is False


def test_stale_feedback_is_not_accepted():
    gate = api().StopConfirm(required_samples=1, max_speed=0.01, max_age_s=0.2)
    with pytest.raises(ValueError):
        gate.update(_sample(0.0, [0, 0, 0, 0], age=0.5))


def test_feedback_needs_exactly_four_finite_speeds():
    gate = api().StopConfirm(required_samples=1, max_speed=0.01)
    for bad in ([0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, float('nan')],
                [0, 0, 0, float('inf')], None, 'zero'):
        with pytest.raises(ValueError):
            gate.update(_sample(0.0, bad))


def test_two_sided_speed_limit_is_enforced():
    gate = api().StopConfirm(required_samples=1, max_speed=0.01)
    assert gate.update(_sample(0.0, [0.02, 0, 0, 0])) is False
    gate = api().StopConfirm(required_samples=1, max_speed=0.01)
    assert gate.update(_sample(0.0, [-0.02, 0, 0, 0])) is False
    gate = api().StopConfirm(required_samples=1, max_speed=0.01)
    assert gate.update(_sample(0.0, [-0.005, 0, 0, 0])) is True


def test_regressing_feedback_sequence_is_refused():
    gate = api().StopConfirm(required_samples=2, max_speed=0.01)
    gate.update(_sample(0.0, [0, 0, 0, 0], seq=5))
    with pytest.raises(ValueError):
        gate.update(_sample(0.05, [0, 0, 0, 0], seq=4))


def test_duplicate_feedback_sequence_does_not_advance_the_count():
    gate = api().StopConfirm(required_samples=2, max_speed=0.01)
    assert gate.update(_sample(0.0, [0, 0, 0, 0], seq=1)) is False
    assert gate.update(_sample(0.05, [0, 0, 0, 0], seq=1)) is False
    assert gate.stopped is False
    assert gate.update(_sample(0.10, [0, 0, 0, 0], seq=2)) is True


def test_dropout_of_feedback_longer_than_timeout_reports_unavailable():
    gate = api().StopConfirm(required_samples=1, max_speed=0.01, feedback_timeout_s=0.3)
    gate.update(_sample(0.0, [0, 0, 0, 0]))
    assert gate.stopped is True
    # Silence for longer than the timeout means the proof is no longer current.
    assert gate.feedback_expired(0.5) is True
    assert gate.feedback_expired(0.1) is False


def test_invalid_configuration_is_refused():
    with pytest.raises(ValueError):
        api().StopConfirm(required_samples=0, max_speed=0.01)
    with pytest.raises(ValueError):
        api().StopConfirm(required_samples=1, max_speed=0.0)
    with pytest.raises(ValueError):
        api().StopConfirm(required_samples=1, max_speed=float('nan'))
