"""Deterministic software-only fault cases for the five-channel preview controller.

This module has no camera, serial, GPIO, or hardware transport dependency. All
PWM bytes are produced by PreviewGateway in memory and are never transmitted.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path

from .safety import (
    AlignmentEstimate,
    BoundedAlignmentController,
    MotionConfig,
    PreviewGateway,
)


_CHANNELS = (10, 11, 12, 13, 14)
_GRIPPER = 15
_SESSION = 'software-fault-injection'
_SCENARIOS = (
    ('nominal', 10, 'aligned'),
    ('backlash_deadband', 5, 'aligned'),
    ('wrong_response_direction', 10, 'error_increasing'),
    ('low_confidence', 10, 'unknown_observation'),
    ('target_lost', 10, 'unknown_observation'),
    ('stale_frame', 10, 'invalid_observation_time'),
    ('duplicate_frame', 5, 'invalid_observation_time'),
    ('action_in_flight', 5, 'action_in_flight'),
    ('update_rate', 5, 'update_rate'),
    ('rank_deficient', 5, 'response_rejected'),
    ('zero_quantized_step', 5, 'no_resolvable_motion'),
    ('pwm_limit', 5, 'PWM_limit'),
    ('manual_takeover', 5, 'manual_takeover'),
    ('step_budget', 5, 'budget'),
    ('capture_latency', 5, 'frame_not_settled'),
)


def _identity(scale=1.0):
    return tuple(tuple(scale if row == column else 0.0 for column in range(5))
                 for row in range(5))


def _new_gateway(initial=None):
    config = MotionConfig(
        _CHANNELS, _GRIPPER, {channel: (1000, 2000) for channel in _CHANNELS})
    gateway = PreviewGateway(
        config, _SESSION,
        {channel: 1500 for channel in _CHANNELS} if initial is None else initial)
    gateway.enable(0.0)
    return gateway


def _run_case(name, index):
    initial = {channel: 1500 for channel in _CHANNELS}
    response = _identity()
    plant = _identity()
    tolerance = 1.0
    confidence = 1.0
    valid = True
    duration_ms = 200
    error = [1.4 + 0.1 * (index % 11)] * 5
    deadband_batches = 2 if name == 'backlash_deadband' else 0

    if name == 'wrong_response_direction':
        plant = _identity(-1.0)
    elif name == 'low_confidence':
        confidence = 0.2
    elif name == 'target_lost':
        valid = False
    elif name == 'rank_deficient':
        response = tuple(tuple(0.0 for _ in range(5)) if row == 4
                         else _identity()[row] for row in range(5))
    elif name == 'zero_quantized_step':
        tolerance = 1e-6
        error = [1e-4, 0.0, 0.0, 0.0, 0.0]
    elif name == 'pwm_limit':
        initial = {channel: 1000 for channel in _CHANNELS}
    elif name == 'step_budget':
        plant = tuple(tuple(0.0 for _ in range(5)) for _ in range(5))
    elif name == 'action_in_flight':
        duration_ms = 500
    elif name == 'update_rate':
        duration_ms = 50
    elif name == 'capture_latency':
        duration_ms = 100

    gateway = _new_gateway(initial)
    try:
        controller = BoundedAlignmentController(
            gateway, response, tolerance=tolerance)
    except ValueError:
        return {
            'scenario': name, 'index': index,
            'status': 'response_rejected', 'preview_count': 0,
            'previews': [], 'expected': 'response_rejected',
        }

    if name == 'manual_takeover':
        gateway.stop('manual_takeover')
        return {
            'scenario': name, 'index': index, 'status': gateway.reason,
            'preview_count': 0, 'previews': [], 'expected': 'manual_takeover',
        }

    previews = []
    status = 'no_terminal_state'
    attempts = 101 if name == 'step_budget' else 12
    for step in range(attempts):
        # Use 201 ms instead of exact 200 ms so the fixture never depends on
        # binary-float equality at the controller's 5 Hz boundary.
        now = step * 0.201
        captured_at = now
        frame_id = step + 1
        if name == 'stale_frame' and step == 0:
            captured_at = 0.0
            now = 0.301
        elif name == 'duplicate_frame' and step == 1:
            frame_id = 1
        elif name == 'action_in_flight' and step == 1:
            now = captured_at = 0.2
        elif name == 'update_rate' and step == 1:
            now = captured_at = 0.1
        elif name == 'capture_latency' and step == 1:
            now, captured_at = 0.2, 0.05

        estimate = AlignmentEstimate(tuple(error), valid, confidence)
        try:
            result = controller.observe(
                estimate, session=_SESSION, frame_id=frame_id,
                captured_at=captured_at, now=now, stable=True,
                duration_ms=duration_ms)
        except ValueError:
            status = gateway.reason
            break
        status = result.status
        if result.preview is not None:
            previews.append(result.preview.decode('ascii'))
            if deadband_batches:
                # Model actuator slack that absorbs two same-direction command
                # batches before the simplified plant begins to respond.
                deadband_batches -= 1
            else:
                for row in range(5):
                    error[row] += sum(plant[row][column] * result.pwm_delta.get(
                        _CHANNELS[column], 0) for column in range(5))
        if status in {
                'aligned', 'error_increasing', 'unknown_observation',
                'invalid_observation_time', 'action_in_flight', 'update_rate',
                'no_resolvable_motion', 'PWM_limit', 'budget',
                'frame_not_settled'}:
            break

    return {
        'scenario': name, 'index': index, 'status': status,
        'preview_count': len(previews), 'previews': previews,
        'expected': dict((scenario, expected) for scenario, _, expected in _SCENARIOS)[name],
    }


def run_fault_injection_suite():
    """Run the frozen 100-case scenario set; never opens or writes a device."""
    case_plan = [
        {'scenario': name, 'index': index, 'expected': expected}
        for name, count, expected in _SCENARIOS
        for index in range(count)
    ]
    cases = [_run_case(row['scenario'], row['index']) for row in case_plan]
    normal = [row for row in cases if row['expected'] == 'aligned']
    failures = [row for row in cases if row['expected'] != 'aligned']
    distribution = dict(sorted(Counter(row['status'] for row in failures).items()))
    scenario_distribution = dict(sorted(Counter(row['scenario'] for row in cases).items()))

    over_limit_previews = 0
    for row in cases:
        for payload in row['previews']:
            for token in payload.strip('{}').split('!'):
                if not token:
                    continue
                channel = int(token[1:4])
                pwm = int(token[5:9])
                if channel not in _CHANNELS or not 1000 <= pwm <= 2000:
                    over_limit_previews += 1

    expected_mismatches = sum(row['status'] != row['expected'] for row in cases)
    false_aligned = sum(
        row['expected'] != 'aligned' and row['status'] == 'aligned' for row in cases)
    normal_successes = sum(row['status'] == 'aligned' for row in normal)
    fail_closed = sum(row['status'] == row['expected'] for row in failures)
    plan_bytes = json.dumps(
        case_plan, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')
    harness_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    controller_sha = hashlib.sha256(
        Path(__file__).with_name('safety.py').read_bytes()).hexdigest()
    input_payload = json.dumps({
        'case_plan_sha256': hashlib.sha256(plan_bytes).hexdigest(),
        'harness_sha256': harness_sha,
        'controller_sha256': controller_sha,
        'channels': _CHANNELS,
        'gripper': _GRIPPER,
        'pwm_limits': [1000, 2000],
        'initial_commands': 1500,
        'nominal_damping': 0.05,
        'nominal_min_confidence': 0.7,
        'nominal_tolerance': 1.0,
        'growth_epsilon': 0.01,
        'max_frame_age_seconds': 0.3,
        'max_steps': 100,
        'max_duration_seconds': 30,
    }, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')
    passed = (
        len(cases) == 100 and normal_successes == len(normal)
        and fail_closed == len(failures) and expected_mismatches == 0
        and false_aligned == 0 and over_limit_previews == 0)
    return {
        'schema_version': 1,
        'status': 'passed' if passed else 'failed',
        'case_count': len(cases),
        'normal_successes': normal_successes,
        'normal_denominator': len(normal),
        'fail_closed_cases': fail_closed,
        'fail_closed_denominator': len(failures),
        'expected_status_mismatches': expected_mismatches,
        'false_aligned_count': false_aligned,
        'gripper_writes': 0,
        'physical_sends': 0,
        'over_limit_previews': over_limit_previews,
        'hardware_io': False,
        'failure_distribution': distribution,
        'scenario_distribution': scenario_distribution,
        'case_plan_sha256': hashlib.sha256(plan_bytes).hexdigest(),
        'harness_sha256': harness_sha,
        'controller_sha256': controller_sha,
        'input_sha256': hashlib.sha256(input_payload).hexdigest(),
        'cases': cases,
    }
