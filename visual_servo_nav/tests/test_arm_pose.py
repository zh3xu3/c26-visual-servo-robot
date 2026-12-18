"""P1 arm cruise pose: verify the pose from feedback instead of sleeping.

Sending ``arm_cruise_pwm`` returns "bytes written", not "the arm is in the
cruise pose". Before chassis motion the pose must be confirmed from trustworthy
joint feedback, or the run must refuse.
"""
import importlib
import json
from pathlib import Path

import pytest


def api():
    return importlib.import_module('visual_servo_nav.arm_pose')


def _config(tmp_path, calibrated=True):
    from visual_servo_nav.config import load_config
    payload = json.loads((Path(__file__).resolve().parents[2] / 'visual_servo_config.json')
                         .read_text(encoding='utf-8'))
    payload['calibrated'] = calibrated
    p = tmp_path / 'servo.json'
    p.write_text(json.dumps(payload), encoding='utf-8')
    return load_config(p)


class FakeLink:
    def __init__(self, armed=True, accept=True):
        self.armed = armed
        self.accept = accept
        self.servo_calls = []

    def send_servos(self, targets, time_ms):
        self.servo_calls.append((dict(targets), time_ms))
        return self.accept


class FakeClock:
    """Advances only when ``sleep`` is called, so tests never block."""

    def __init__(self, step=.05):
        self.now = 0.0
        self.step = step

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += max(seconds, self.step)


def _feedback(**overrides):
    payload = {'captured_at': 1.0, 'age_s': 0.0, 'seq': 1,
               'positions': {str(ch): 1500 for ch in range(6)}}
    payload.update(overrides)
    return payload


def test_pose_confirmed_when_feedback_matches_every_channel(tmp_path):
    cfg = _config(tmp_path)
    verifier = api().PoseVerifier(cfg, tolerance_pwm=25)
    assert verifier.check(_feedback()) is True
    assert verifier.confirmed is True


def test_pose_not_confirmed_while_the_arm_is_still_moving(tmp_path):
    cfg = _config(tmp_path)
    verifier = api().PoseVerifier(cfg, tolerance_pwm=25)
    moving = _feedback(positions={'0': 1200, '1': 1500, '2': 1500, '3': 1500,
                                  '4': 1500, '5': 1500})
    assert verifier.check(moving) is False
    assert verifier.confirmed is False


def test_pose_confirmation_requires_a_fresh_sample(tmp_path):
    cfg = _config(tmp_path)
    verifier = api().PoseVerifier(cfg, tolerance_pwm=25, max_age_s=.2)
    with pytest.raises(ValueError):
        verifier.check(_feedback(age_s=.9))


def test_missing_channels_are_not_assumed_correct(tmp_path):
    cfg = _config(tmp_path)
    verifier = api().PoseVerifier(cfg, tolerance_pwm=25)
    partial = _feedback()
    del partial['positions']['5']
    assert verifier.check(partial) is False


def test_non_finite_positions_are_refused(tmp_path):
    cfg = _config(tmp_path)
    verifier = api().PoseVerifier(cfg, tolerance_pwm=25)
    with pytest.raises(ValueError):
        verifier.check(_feedback(positions={'0': float('nan'), '1': 1500, '2': 1500,
                                            '3': 1500, '4': 1500, '5': 1500}))


def test_repeated_feedback_sequence_is_not_new_proof(tmp_path):
    cfg = _config(tmp_path)
    verifier = api().PoseVerifier(cfg, tolerance_pwm=25)
    assert verifier.check(_feedback(seq=1)) is True
    assert verifier.check(_feedback(seq=1)) is True
    with pytest.raises(ValueError):
        verifier.check(_feedback(seq=0))


def test_arm_cruise_command_waits_for_confirmation_not_a_fixed_sleep(tmp_path):
    cfg = _config(tmp_path)
    link = FakeLink()
    clock = FakeClock()
    verifier = api().PoseVerifier(cfg, tolerance_pwm=25)
    ok = api().command_and_verify_cruise(
        link, cfg, verifier, motion_enabled=True, duration_ms=800,
        feedback_stream=lambda: _feedback(captured_at=clock()),
        clock=clock, sleep=clock.sleep, timeout_s=1.0, poll_s=.05)
    assert ok is True
    assert link.servo_calls == [(cfg.arm_cruise_pwm, 800)]


def test_arm_cruise_times_out_when_feedback_never_confirms(tmp_path):
    cfg = _config(tmp_path)
    link = FakeLink()
    clock = FakeClock()
    verifier = api().PoseVerifier(cfg, tolerance_pwm=25)
    moving = {'0': 1100, '1': 1500, '2': 1500, '3': 1500, '4': 1500, '5': 1500}
    with pytest.raises(ValueError):
        api().command_and_verify_cruise(
            link, cfg, verifier, motion_enabled=True, duration_ms=800,
            feedback_stream=lambda: _feedback(captured_at=clock(), positions=moving),
            clock=clock, sleep=clock.sleep, timeout_s=.3, poll_s=.05)


def test_dry_run_never_commands_the_arm(tmp_path):
    cfg = _config(tmp_path)
    link = FakeLink()
    verifier = api().PoseVerifier(cfg, tolerance_pwm=25)
    clock = FakeClock()
    assert api().command_and_verify_cruise(
        link, cfg, verifier, motion_enabled=False, duration_ms=800,
        feedback_stream=lambda: _feedback(), clock=clock, sleep=clock.sleep) is False
    assert link.servo_calls == []


def test_absent_feedback_source_is_treated_as_unverified(tmp_path):
    cfg = _config(tmp_path)
    link = FakeLink()
    clock = FakeClock()
    verifier = api().PoseVerifier(cfg, tolerance_pwm=25)
    with pytest.raises(ValueError):
        api().command_and_verify_cruise(
            link, cfg, verifier, motion_enabled=True, duration_ms=800,
            feedback_stream=lambda: None, clock=clock, sleep=clock.sleep,
            timeout_s=.2, poll_s=.02)


def test_rejected_cruise_command_is_refused(tmp_path):
    cfg = _config(tmp_path)
    link = FakeLink(accept=False)
    clock = FakeClock()
    verifier = api().PoseVerifier(cfg, tolerance_pwm=25)
    with pytest.raises(ValueError):
        api().command_and_verify_cruise(
            link, cfg, verifier, motion_enabled=True, duration_ms=800,
            feedback_stream=lambda: _feedback(), clock=clock, sleep=clock.sleep)
