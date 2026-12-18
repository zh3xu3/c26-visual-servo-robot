"""TDD coverage for pure offline response-matrix fitting."""

from dataclasses import asdict, replace
import hashlib
import importlib
import importlib.util
import json

import numpy as np
import pytest

from visual_alignment.geometry import PoseEstimate
from visual_alignment.observations import TargetEstimate


CHANNELS = (0, 1, 2, 3, 4)
GRIPPER = 5
LIMITS = {channel: (1000, 2000) for channel in CHANNELS}
SCALES = (0.003, 0.003, 0.005, 0.087, 0.087)
CAMERA_HASH = "c" * 64
REFERENCE = "manual-reference-synthetic-v1"
MATRIX = np.array([
    [0.015, 0.001, 0.000, 0.000, 0.000],
    [0.000, 0.018, 0.001, 0.000, 0.000],
    [0.001, 0.000, 0.020, 0.001, 0.000],
    [0.000, 0.001, 0.000, 0.025, 0.001],
    [0.000, 0.000, 0.001, 0.000, 0.030],
], dtype=float)
DRIFT = np.array((0.0002, -0.0001, 0.0003, 0.0001, -0.0002), dtype=float)


@pytest.fixture
def api():
    if importlib.util.find_spec("visual_alignment.response_fit") is None:
        pytest.skip("offline response-matrix fitter has not been implemented")
    return importlib.import_module("visual_alignment.response_fit")


def _estimate(session, frame_id):
    pose = PoseEstimate(
        True,
        "ok",
        translation_m=(0.0, 0.0, 0.5),
        rotation_matrix=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        reprojection_rms_px=0.1,
        visible_count=8,
    )
    return TargetEstimate(
        session_id=session,
        frame_id=frame_id,
        corners_xy=tuple((float(i * 5), float(i * 4)) for i in range(8)),
        visible=(True,) * 8,
        corner_confidence=(0.99,) * 8,
        presence_confidence=0.99,
        pose=pose,
        valid=True,
        reason="ok",
    )


def _make_samples(api):
    rng = np.random.default_rng(41009)
    samples = []
    for session_index, session in enumerate(("fit-a", "fit-b", "holdout-c")):
        elapsed_session = 0.0
        row_index = 0
        for channel in CHANNELS:
            for sign in (-1, 1):
                for repeat, magnitude in enumerate((2, 3, 4)):
                    before_time = elapsed_session + 1.0
                    dt = 0.3 + float(rng.uniform(0.0, 0.8))
                    after_time = before_time + dt
                    elapsed_session = after_time
                    before_frame = row_index * 2
                    after_frame = before_frame + 1
                    before_error = rng.uniform(-0.2, 0.2, size=5)
                    delta = sign * magnitude
                    pulse = np.zeros(5, dtype=float)
                    pulse[channel] = delta
                    after_error = before_error + MATRIX @ pulse + DRIFT * dt
                    before_commands = {joint: 1500 for joint in CHANNELS}
                    after_commands = dict(before_commands)
                    after_commands[channel] += delta
                    sample_hash = hashlib.sha256(
                        f"synthetic:{session}:{row_index}".encode()).hexdigest()
                    samples.append(api.ResponseSample(
                        session_id=session,
                        pair_id=f"{session}-pair-{row_index}",
                        before_frame_id=before_frame,
                        after_frame_id=after_frame,
                        before_captured_at=before_time,
                        commanded_at=before_time + 0.05,
                        action_completed_at=before_time + 0.15,
                        after_captured_at=after_time,
                        before_estimate=_estimate(session, before_frame),
                        after_estimate=_estimate(session, after_frame),
                        before_error=tuple(before_error),
                        after_error=tuple(after_error),
                        error_scales=SCALES,
                        before_commands=before_commands,
                        after_commands=after_commands,
                        changed_channel=channel,
                        gripper_channel=GRIPPER,
                        initial_commands_known=True,
                        stable_before=True,
                        stable_after=True,
                        target_static=True,
                        duration_ms=100,
                        camera_config_hash=CAMERA_HASH,
                        reference_id=REFERENCE,
                        provenance="synthetic",
                        source_sha256=sample_hash,
                    ))
                    row_index += 1
    return tuple(samples)


def _fit(api, samples, **overrides):
    parameters = dict(
        motion_channels=CHANNELS,
        gripper_channel=GRIPPER,
        pwm_limits=LIMITS,
        train_sessions=("fit-a", "fit-b"),
        holdout_sessions=("holdout-c",),
        min_train_samples=50,
        min_samples_per_direction=2,
        min_pulse_us=2,
        max_pair_span_s=2.0,
        time_scale_s=1.0,
        max_design_condition=20.0,
        max_response_condition=10.0,
        max_fit_rmse=1e-9,
        max_holdout_rmse=1e-9,
        max_directional_disagreement=1e-8,
    )
    parameters.update(overrides)
    return api.fit_response_matrix(samples, **parameters)


def test_offline_response_fit_module_exists():
    assert importlib.util.find_spec("visual_alignment.response_fit") is not None


def test_recovers_matrix_and_drift_with_whole_session_holdout(api):
    result = _fit(api, _make_samples(api))

    assert result.matrix == pytest.approx(MATRIX, abs=1e-10)
    assert result.drift_per_second == pytest.approx(DRIFT, abs=1e-10)
    assert result.error_scales == SCALES
    assert result.train_sessions == ("fit-a", "fit-b")
    assert result.holdout_rmse < 1e-10
    assert result.fit_rmse < 1e-10
    assert result.condition_number == pytest.approx(np.linalg.cond(MATRIX))
    assert result.support_by_channel == tuple((channel, 6, 6) for channel in CHANNELS)
    assert len(result.input_sha256) == 64


def test_small_noise_fit_emits_finite_json_report(api):
    rng = np.random.default_rng(41109)
    samples = list(_make_samples(api))
    for index, sample in enumerate(samples):
        after_error = np.asarray(sample.after_error) + rng.normal(0.0, 1e-5, size=5)
        samples[index] = replace(sample, after_error=tuple(after_error))

    result = _fit(
        api, samples, max_fit_rmse=5e-5, max_holdout_rmse=5e-5,
        max_directional_disagreement=0.1)
    report = asdict(result)
    decoded = json.loads(json.dumps(report, allow_nan=False, sort_keys=True))

    assert np.allclose(decoded["matrix"], MATRIX, atol=1e-3)
    assert 0 < decoded["fit_rmse"] < 5e-5
    assert 0 < decoded["holdout_rmse"] < 5e-5
    assert decoded["train_sample_count"] == 60
    assert decoded["holdout_sample_count"] == 30
    assert decoded["holdout_rmse_by_session"][0][0] == "holdout-c"


def test_rejects_gripper_in_command_history(api):
    samples = list(_make_samples(api))
    contaminated = dict(samples[0].after_commands)
    contaminated[GRIPPER] = 1501
    samples[0] = replace(samples[0], after_commands=contaminated)

    with pytest.raises(ValueError, match="gripper"):
        _fit(api, samples)


def test_rejects_unknown_initial_command_state(api):
    sample = _make_samples(api)[0]
    with pytest.raises(ValueError, match="initial"):
        replace(sample, initial_commands_known=False)


def test_rejects_negative_capture_clock(api):
    sample = _make_samples(api)[0]
    with pytest.raises(ValueError, match="nonnegative"):
        replace(sample, before_captured_at=-1.0)


def test_rejects_estimate_bound_to_another_session(api):
    samples = list(_make_samples(api))
    samples[0] = replace(samples[0], after_estimate=_estimate("other-session", 1))

    with pytest.raises(ValueError, match="estimate"):
        _fit(api, samples)


def test_rejects_pair_outside_frozen_freshness_window(api):
    samples = list(_make_samples(api))
    sample = samples[0]
    samples[0] = replace(
        sample, after_captured_at=sample.before_captured_at + 2.1)

    with pytest.raises(ValueError, match="max_pair_span_s"):
        _fit(api, samples)


def test_rejects_out_of_range_command_history(api):
    samples = list(_make_samples(api))
    sample = samples[0]
    before = dict(sample.before_commands)
    before[CHANNELS[0]] = LIMITS[CHANNELS[0]][0] - 1
    samples[0] = replace(sample, before_commands=before)

    with pytest.raises(ValueError, match="exceeds caller limits"):
        _fit(api, samples)


def test_rejects_multiple_joint_changes_in_one_pair(api):
    samples = list(_make_samples(api))
    sample = samples[0]
    after = dict(sample.after_commands)
    after[CHANNELS[1]] += 1
    samples[0] = replace(sample, after_commands=after)

    with pytest.raises(ValueError, match="exactly its declared single joint"):
        _fit(api, samples)


def test_rejects_mixed_camera_configurations(api):
    samples = list(_make_samples(api))
    samples[0] = replace(samples[0], camera_config_hash="d" * 64)

    with pytest.raises(ValueError, match="camera configuration changed"):
        _fit(api, samples)


def test_rejects_nonfinite_task_error_at_record_boundary(api):
    sample = _make_samples(api)[0]
    with pytest.raises(ValueError, match="finite values"):
        replace(sample, before_error=(float("nan"), *sample.before_error[1:]))


def test_rejects_missing_negative_excitation_for_a_channel(api):
    samples = tuple(
        sample for sample in _make_samples(api)
        if sample.session_id == "holdout-c"
        or (sample.session_id in ("fit-a", "fit-b")
            and sample.changed_channel == CHANNELS[0]
            and dict(sample.after_commands)[CHANNELS[0]] < 1500)
    )

    with pytest.raises(ValueError, match="directional excitation"):
        _fit(api, samples, min_train_samples=6)


def test_rejects_holdout_session_leakage(api):
    with pytest.raises(ValueError, match="disjoint"):
        api.fit_response_matrix(
            _make_samples(api),
            motion_channels=CHANNELS,
            gripper_channel=GRIPPER,
            pwm_limits=LIMITS,
            train_sessions=("fit-a", "fit-b", "holdout-c"),
            holdout_sessions=("holdout-c",),
            min_train_samples=50,
            min_samples_per_direction=2,
            min_pulse_us=2,
            max_pair_span_s=2.0,
            time_scale_s=1.0,
            max_design_condition=20.0,
            max_response_condition=10.0,
            max_fit_rmse=1e-9,
            max_holdout_rmse=1e-9,
            max_directional_disagreement=1e-8,
        )


def test_rejects_corrupt_whole_session_holdout(api):
    samples = list(_make_samples(api))
    index = next(i for i, item in enumerate(samples) if item.session_id == "holdout-c")
    corrupt = list(samples[index].after_error)
    corrupt[0] += 0.05
    samples[index] = replace(samples[index], after_error=tuple(corrupt))

    with pytest.raises(ValueError, match="holdout residual"):
        _fit(api, samples)


def test_input_digest_covers_action_duration(api):
    samples = list(_make_samples(api))
    baseline = _fit(api, samples)
    samples[0] = replace(samples[0], duration_ms=samples[0].duration_ms + 1)

    changed = _fit(api, samples)

    assert changed.input_sha256 != baseline.input_sha256


def test_input_digest_covers_bound_visual_estimates(api):
    samples = list(_make_samples(api))
    baseline = _fit(api, samples)
    sample = samples[0]
    changed_estimate = replace(sample.before_estimate, presence_confidence=0.98)
    samples[0] = replace(sample, before_estimate=changed_estimate)

    changed = _fit(api, samples)

    assert changed.input_sha256 != baseline.input_sha256
