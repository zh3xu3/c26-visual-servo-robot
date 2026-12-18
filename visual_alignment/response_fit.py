"""Pure offline fitting of a local five-channel visual response matrix.

This module only consumes recorded estimates and command histories. It has no
transport, command-emission, encoder, or ground-truth pose interface. PWM values
are commanded pulse widths, not measured joint positions.
"""
from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
import math
from types import MappingProxyType

import numpy as np

from .observations import TargetEstimate
from .safety import finite_number, integer


_MAX_PULSE_US = 5
_ESTIMATE_DIM = 5


def _vector(values, name, *, positive=False):
    try:
        result = tuple(values)
    except TypeError:
        raise ValueError(f'{name} must contain five finite values') from None
    if (len(result) != _ESTIMATE_DIM
            or not all(finite_number(value) for value in result)
            or (positive and any(value <= 0 for value in result))):
        qualifier = 'positive ' if positive else ''
        raise ValueError(f'{name} must contain five {qualifier}finite values')
    return tuple(float(value) for value in result)


def _commands(values, name):
    if not isinstance(values, Mapping):
        raise ValueError(f'{name} must be an explicit channel-to-command mapping')
    copied = dict(values)
    if (not all(integer(channel) and 0 <= channel < 255 for channel in copied)
            or not all(integer(command) for command in copied.values())):
        raise ValueError(f'{name} must contain integer channels and commands')
    return MappingProxyType(copied)


@dataclass(frozen=True)
class ResponseSample:
    """One audited pre/post observation pair from a single recorded action."""

    session_id: str
    pair_id: str
    before_frame_id: int
    after_frame_id: int
    before_captured_at: float
    commanded_at: float
    action_completed_at: float
    after_captured_at: float
    before_estimate: TargetEstimate
    after_estimate: TargetEstimate
    before_error: tuple
    after_error: tuple
    error_scales: tuple
    before_commands: Mapping
    after_commands: Mapping
    changed_channel: int
    gripper_channel: int
    initial_commands_known: bool
    stable_before: bool
    stable_after: bool
    target_static: bool
    duration_ms: int
    camera_config_hash: str
    reference_id: str
    provenance: str
    source_sha256: str

    def __post_init__(self):
        if (not isinstance(self.session_id, str) or not self.session_id.strip()
                or not isinstance(self.pair_id, str) or not self.pair_id.strip()):
            raise ValueError('session_id and pair_id are required')
        if (not integer(self.before_frame_id) or not integer(self.after_frame_id)
                or self.before_frame_id < 0 or self.after_frame_id <= self.before_frame_id):
            raise ValueError('strictly increasing nonnegative frame ids are required')
        times = (self.before_captured_at, self.commanded_at,
                 self.action_completed_at, self.after_captured_at)
        if (not all(finite_number(value) for value in times)
                or self.before_captured_at < 0
                or not self.before_captured_at <= self.commanded_at
                <= self.action_completed_at < self.after_captured_at):
            raise ValueError('ordered nonnegative finite capture and action times are required')
        if not isinstance(self.before_estimate, TargetEstimate) or not isinstance(
                self.after_estimate, TargetEstimate):
            raise ValueError('frame-bound before and after estimates are required')
        object.__setattr__(self, 'before_error', _vector(self.before_error, 'before_error'))
        object.__setattr__(self, 'after_error', _vector(self.after_error, 'after_error'))
        object.__setattr__(self, 'error_scales', _vector(
            self.error_scales, 'error_scales', positive=True))
        object.__setattr__(self, 'before_commands', _commands(
            self.before_commands, 'before_commands'))
        object.__setattr__(self, 'after_commands', _commands(
            self.after_commands, 'after_commands'))
        if (not integer(self.changed_channel) or not 0 <= self.changed_channel < 255
                or not integer(self.gripper_channel)
                or not 0 <= self.gripper_channel < 255
                or self.changed_channel == self.gripper_channel):
            raise ValueError('separate integer motion and gripper channels are required')
        if type(self.initial_commands_known) is not bool or not self.initial_commands_known:
            raise ValueError('known initial command state is required')
        if any(type(flag) is not bool for flag in (
                self.stable_before, self.stable_after, self.target_static)):
            raise ValueError('explicit stability and static-target flags are required')
        if not integer(self.duration_ms) or self.duration_ms < 1:
            raise ValueError('positive integer action duration is required')
        if (not isinstance(self.camera_config_hash, str)
                or not self.camera_config_hash.strip()
                or not isinstance(self.reference_id, str) or not self.reference_id.strip()):
            raise ValueError('camera configuration and reference identities are required')
        if self.provenance not in {'synthetic', 'simulation', 'recorded_hardware'}:
            raise ValueError('explicit response-sample provenance is required')
        if (not isinstance(self.source_sha256, str) or len(self.source_sha256) != 64
                or any(char not in '0123456789abcdef' for char in self.source_sha256)):
            raise ValueError('source_sha256 must be a lowercase SHA-256 digest')


@dataclass(frozen=True)
class ResponseFitResult:
    """Immutable fit and whole-session validation summary."""

    matrix: tuple
    drift_per_second: tuple
    error_scales: tuple
    condition_number: float
    design_condition_number: float
    fit_rmse: float
    holdout_rmse: float
    holdout_rmse_by_session: tuple
    support_by_channel: tuple
    directional_disagreement_by_channel: tuple
    train_sessions: tuple
    holdout_sessions: tuple
    train_sample_count: int
    holdout_sample_count: int
    provenance: str
    input_sha256: str


def _validate_configuration(motion_channels, gripper_channel, pwm_limits,
                            train_sessions, holdout_sessions, *,
                            min_train_samples, min_samples_per_direction,
                            min_pulse_us, max_pair_span_s, time_scale_s,
                            max_design_condition, max_response_condition,
                            max_fit_rmse, max_holdout_rmse,
                            max_directional_disagreement):
    channels = tuple(motion_channels)
    if (len(channels) != _ESTIMATE_DIM or len(set(channels)) != _ESTIMATE_DIM
            or not all(integer(channel) and 0 <= channel < 255 for channel in channels)
            or not integer(gripper_channel) or not 0 <= gripper_channel < 255
            or gripper_channel in channels):
        raise ValueError('exactly five ordered motion channels separate from gripper required')
    if not isinstance(pwm_limits, Mapping) or set(pwm_limits) != set(channels):
        raise ValueError('explicit limits for exactly five motion channels required')
    limits = {}
    for channel in channels:
        try:
            low, high = pwm_limits[channel]
        except (TypeError, ValueError):
            raise ValueError('each motion channel requires an explicit command limit pair') from None
        if not integer(low) or not integer(high) or low >= high:
            raise ValueError('each motion channel requires increasing integer command limits')
        limits[channel] = (low, high)

    train = tuple(train_sessions)
    holdout = tuple(holdout_sessions)
    if (len(train) < 2 or not all(isinstance(value, str) and value.strip() for value in train)
            or len(set(train)) != len(train)
            or not holdout or not all(isinstance(value, str) and value.strip() for value in holdout)
            or len(set(holdout)) != len(holdout)):
        raise ValueError('at least two train sessions and one explicit holdout session required')
    if set(train) & set(holdout):
        raise ValueError('train and holdout sessions must be disjoint')

    if not integer(min_train_samples) or min_train_samples < 6:
        raise ValueError('min_train_samples must be an integer of at least six')
    if not integer(min_samples_per_direction) or min_samples_per_direction < 1:
        raise ValueError('positive min_samples_per_direction required')
    if (not finite_number(min_pulse_us) or not 0 < min_pulse_us <= _MAX_PULSE_US
            or not finite_number(max_pair_span_s) or max_pair_span_s <= 0
            or not finite_number(time_scale_s) or time_scale_s <= 0
            or not finite_number(max_design_condition) or max_design_condition <= 1
            or not finite_number(max_response_condition) or max_response_condition <= 1
            or not finite_number(max_fit_rmse) or max_fit_rmse < 0
            or not finite_number(max_holdout_rmse) or max_holdout_rmse < 0
            or not finite_number(max_directional_disagreement)
            or max_directional_disagreement < 0):
        raise ValueError('finite caller-specified fit thresholds are required')
    return channels, gripper_channel, limits, train, holdout


def _validate_samples(samples, channels, gripper, limits, train, holdout, *,
                      min_train_samples, min_samples_per_direction,
                      min_pulse_us, max_pair_span_s):
    records = tuple(samples)
    if not records or any(not isinstance(item, ResponseSample) for item in records):
        raise ValueError('nonempty ResponseSample collection required')
    pair_ids = set()
    frames = set()
    common_camera = records[0].camera_config_hash
    common_reference = records[0].reference_id
    common_scales = records[0].error_scales
    common_provenance = records[0].provenance
    expected_sessions = set(train) | set(holdout)
    support = {channel: [0, 0] for channel in channels}

    for sample in records:
        if sample.pair_id in pair_ids:
            raise ValueError(f'duplicate pair_id: {sample.pair_id}')
        pair_ids.add(sample.pair_id)
        if sample.session_id not in expected_sessions:
            raise ValueError(f'unassigned response session: {sample.session_id}')
        if sample.session_id not in set(train) | set(holdout):
            raise ValueError('session split mismatch')
        if sample.camera_config_hash != common_camera:
            raise ValueError('camera configuration changed within response data')
        if sample.reference_id != common_reference:
            raise ValueError('reference changed within response data')
        if sample.error_scales != common_scales:
            raise ValueError('error scales changed within response data')
        if sample.provenance != common_provenance:
            raise ValueError('mixed response-sample provenance')
        if sample.gripper_channel != gripper:
            raise ValueError('gripper channel identity mismatch')
        if gripper in sample.before_commands or gripper in sample.after_commands:
            raise ValueError('gripper channel must be absent from command history')
        if (set(sample.before_commands) != set(channels)
                or set(sample.after_commands) != set(channels)):
            raise ValueError('command histories must contain exactly the five motion channels')
        if sample.changed_channel not in channels:
            raise ValueError('changed channel is not an allowed motion channel')
        if not sample.initial_commands_known:
            raise ValueError('known initial command state is required')
        if not sample.stable_before or not sample.stable_after or not sample.target_static:
            raise ValueError('stable before/after observations and a static target are required')
        if (not sample.before_estimate.valid or not sample.after_estimate.valid
                or sample.before_estimate.session_id != sample.session_id
                or sample.after_estimate.session_id != sample.session_id
                or sample.before_estimate.frame_id != sample.before_frame_id
                or sample.after_estimate.frame_id != sample.after_frame_id):
            raise ValueError('valid estimates must match their exact session and frame')
        if sample.after_captured_at - sample.before_captured_at > max_pair_span_s:
            raise ValueError('observation pair exceeds max_pair_span_s')
        if (sample.action_completed_at - sample.commanded_at
                > sample.duration_ms / 1000.0 + 1e-6):
            raise ValueError('command timing exceeds recorded action duration')
        frame_ids = ((sample.session_id, sample.before_frame_id),
                     (sample.session_id, sample.after_frame_id))
        if any(frame in frames for frame in frame_ids):
            raise ValueError('a frame cannot be reused across response pairs')
        frames.update(frame_ids)

        for channel in channels:
            before = sample.before_commands[channel]
            after = sample.after_commands[channel]
            low, high = limits[channel]
            if not low <= before <= high or not low <= after <= high:
                raise ValueError(f'command for channel {channel} exceeds caller limits')
        changed = [channel for channel in channels
                   if sample.before_commands[channel] != sample.after_commands[channel]]
        if changed != [sample.changed_channel]:
            raise ValueError('each pair must change exactly its declared single joint')
        pulse = (sample.after_commands[sample.changed_channel]
                 - sample.before_commands[sample.changed_channel])
        if abs(pulse) > _MAX_PULSE_US or abs(pulse) < min_pulse_us:
            raise ValueError('single-joint command delta must meet the caller minimum and be <= 5 us')
        if sample.session_id in train:
            support[sample.changed_channel][0 if pulse > 0 else 1] += 1

    sessions_present = {sample.session_id for sample in records}
    if sessions_present != expected_sessions:
        raise ValueError('every declared train and holdout session must have samples')
    train_records = tuple(sample for sample in records if sample.session_id in train)
    holdout_records = tuple(sample for sample in records if sample.session_id in holdout)
    if len(train_records) < min_train_samples:
        raise ValueError('insufficient training sample count')
    if not holdout_records:
        raise ValueError('whole-session holdout samples are required')
    if any(min(values) < min_samples_per_direction for values in support.values()):
        raise ValueError('insufficient directional excitation for a motion channel')
    return records, train_records, holdout_records, support


def _sample_payload(sample):
    def estimate_payload(estimate):
        pose = estimate.pose
        return {
            'session_id': estimate.session_id,
            'frame_id': estimate.frame_id,
            'corners_xy': estimate.corners_xy,
            'visible': estimate.visible,
            'corner_confidence': estimate.corner_confidence,
            'presence_confidence': estimate.presence_confidence,
            'valid': estimate.valid,
            'reason': estimate.reason,
            'pose': {
                'valid': pose.valid,
                'reason': pose.reason,
                'translation_m': pose.translation_m,
                'rotation_matrix': pose.rotation_matrix,
                'reprojection_rms_px': pose.reprojection_rms_px,
                'visible_count': pose.visible_count,
            },
        }

    return {
        'session_id': sample.session_id,
        'pair_id': sample.pair_id,
        'frames': [sample.before_frame_id, sample.after_frame_id],
        'estimates': [estimate_payload(sample.before_estimate),
                      estimate_payload(sample.after_estimate)],
        'times': [sample.before_captured_at, sample.commanded_at,
                  sample.action_completed_at, sample.after_captured_at],
        'errors': [sample.before_error, sample.after_error],
        'scales': sample.error_scales,
        'commands': [sorted(sample.before_commands.items()),
                     sorted(sample.after_commands.items())],
        'changed_channel': sample.changed_channel,
        'gripper_channel': sample.gripper_channel,
        'initial_commands_known': sample.initial_commands_known,
        'stable_before': sample.stable_before,
        'stable_after': sample.stable_after,
        'target_static': sample.target_static,
        'duration_ms': sample.duration_ms,
        'reference_id': sample.reference_id,
        'camera_config_hash': sample.camera_config_hash,
        'provenance': sample.provenance,
        'source_sha256': sample.source_sha256,
    }


def fit_response_matrix(samples, *, motion_channels, gripper_channel, pwm_limits,
                        train_sessions, holdout_sessions, min_train_samples,
                        min_samples_per_direction, min_pulse_us, max_pair_span_s,
                        time_scale_s, max_design_condition, max_response_condition,
                        max_fit_rmse, max_holdout_rmse,
                        max_directional_disagreement):
    """Fit ``delta_error = J @ commanded_delta_pwm + drift * elapsed``.

    Every policy threshold, command limit, session split, and error scale is
    supplied by the caller. This function cannot send commands or infer a
    hardware configuration. Calibration pulses in the records are limited to
    five microseconds per one motion joint.
    """
    channels, gripper, limits, train, holdout = _validate_configuration(
        motion_channels, gripper_channel, pwm_limits, train_sessions, holdout_sessions,
        min_train_samples=min_train_samples,
        min_samples_per_direction=min_samples_per_direction,
        min_pulse_us=min_pulse_us,
        max_pair_span_s=max_pair_span_s,
        time_scale_s=time_scale_s,
        max_design_condition=max_design_condition,
        max_response_condition=max_response_condition,
        max_fit_rmse=max_fit_rmse,
        max_holdout_rmse=max_holdout_rmse,
        max_directional_disagreement=max_directional_disagreement,
    )
    records, train_records, holdout_records, support = _validate_samples(
        samples, channels, gripper, limits, train, holdout,
        min_train_samples=min_train_samples,
        min_samples_per_direction=min_samples_per_direction,
        min_pulse_us=min_pulse_us,
        max_pair_span_s=max_pair_span_s,
    )

    def design_and_target(group):
        commands = np.zeros((len(group), _ESTIMATE_DIM), dtype=np.float64)
        elapsed = np.zeros(len(group), dtype=np.float64)
        target = np.zeros((len(group), _ESTIMATE_DIM), dtype=np.float64)
        for index, sample in enumerate(group):
            for column, channel in enumerate(channels):
                commands[index, column] = (
                    sample.after_commands[channel] - sample.before_commands[channel])
            elapsed[index] = sample.after_captured_at - sample.before_captured_at
            target[index] = np.asarray(sample.after_error) - np.asarray(sample.before_error)
        normalized_design = np.column_stack((
            commands / _MAX_PULSE_US, elapsed / time_scale_s))
        return normalized_design, target

    design, target = design_and_target(train_records)
    singular_values = np.linalg.svd(design, compute_uv=False)
    if (len(singular_values) != 6 or singular_values[-1] <= 0
            or not np.isfinite(singular_values).all()):
        raise ValueError('insufficient excitation: normalized design is rank deficient')
    design_condition = float(singular_values[0] / singular_values[-1])
    if design_condition > max_design_condition:
        raise ValueError('normalized design condition exceeds caller threshold')
    coefficients, _, rank, _ = np.linalg.lstsq(design, target, rcond=None)
    if rank != 6 or not np.isfinite(coefficients).all():
        raise ValueError('insufficient excitation: regression is rank deficient')
    matrix = coefficients[:5, :].T / _MAX_PULSE_US
    drift = coefficients[5, :] / time_scale_s
    response_condition = float(np.linalg.cond(matrix))
    if not math.isfinite(response_condition) or response_condition > max_response_condition:
        raise ValueError('response matrix condition exceeds caller threshold')

    fitted = design @ coefficients
    fit_rmse = float(np.sqrt(np.mean((fitted - target) ** 2)))
    if not math.isfinite(fit_rmse) or fit_rmse > max_fit_rmse:
        raise ValueError('training residual exceeds caller threshold')

    directional = []
    for column, channel in enumerate(channels):
        slopes = []
        for sign in (1, -1):
            selected = [sample for sample in train_records
                        if sample.changed_channel == channel
                        and (sample.after_commands[channel]
                             - sample.before_commands[channel]) * sign > 0]
            pwm = np.asarray([
                sample.after_commands[channel] - sample.before_commands[channel]
                for sample in selected], dtype=np.float64)
            observed = np.asarray([
                np.asarray(sample.after_error) - np.asarray(sample.before_error)
                - drift * (sample.after_captured_at - sample.before_captured_at)
                for sample in selected], dtype=np.float64)
            slopes.append((pwm[:, None] * observed).sum(axis=0) / (pwm @ pwm))
        mean_slope = (slopes[0] + slopes[1]) / 2.0
        disagreement = float(np.linalg.norm(slopes[0] - slopes[1])
                             / max(float(np.linalg.norm(mean_slope)), 1e-15))
        if not math.isfinite(disagreement) or disagreement > max_directional_disagreement:
            raise ValueError(f'directional response disagreement on channel {channel}')
        directional.append((channel, tuple(float(v) for v in slopes[0]),
                            tuple(float(v) for v in slopes[1]), disagreement))

    holdout_scores = []
    for session in holdout:
        session_records = tuple(item for item in holdout_records if item.session_id == session)
        holdout_design, holdout_target = design_and_target(session_records)
        predicted = holdout_design @ coefficients
        score = float(np.sqrt(np.mean((predicted - holdout_target) ** 2)))
        if not math.isfinite(score) or score > max_holdout_rmse:
            raise ValueError(f'holdout residual exceeds caller threshold for {session}')
        holdout_scores.append((session, score))
    holdout_rmse = float(math.sqrt(sum(score ** 2 * len(
        [item for item in holdout_records if item.session_id == session])
        for session, score in holdout_scores) / len(holdout_records)))

    scales = records[0].error_scales
    digest_payload = {
        'samples': [_sample_payload(item) for item in records],
        'motion_channels': channels,
        'gripper_channel': gripper,
        'pwm_limits': sorted(limits.items()),
        'train_sessions': train,
        'holdout_sessions': holdout,
        'error_scales': scales,
        'fit_policy': {
            'min_train_samples': min_train_samples,
            'min_samples_per_direction': min_samples_per_direction,
            'min_pulse_us': min_pulse_us,
            'max_pair_span_s': max_pair_span_s,
            'time_scale_s': time_scale_s,
            'max_design_condition': max_design_condition,
            'max_response_condition': max_response_condition,
            'max_fit_rmse': max_fit_rmse,
            'max_holdout_rmse': max_holdout_rmse,
            'max_directional_disagreement': max_directional_disagreement,
        },
    }
    try:
        canonical = json.dumps(digest_payload, sort_keys=True, separators=(',', ':'),
                               allow_nan=False).encode('utf-8')
    except (TypeError, ValueError):
        raise ValueError('response fit input is not canonical finite JSON') from None
    input_sha256 = hashlib.sha256(canonical).hexdigest()

    return ResponseFitResult(
        matrix=tuple(tuple(float(value) for value in row) for row in matrix),
        drift_per_second=tuple(float(value) for value in drift),
        error_scales=scales,
        condition_number=response_condition,
        design_condition_number=design_condition,
        fit_rmse=fit_rmse,
        holdout_rmse=holdout_rmse,
        holdout_rmse_by_session=tuple(holdout_scores),
        support_by_channel=tuple((channel, *support[channel]) for channel in channels),
        directional_disagreement_by_channel=tuple(directional),
        train_sessions=train,
        holdout_sessions=holdout,
        train_sample_count=len(train_records),
        holdout_sample_count=len(holdout_records),
        provenance=records[0].provenance,
        input_sha256=input_sha256,
    )
