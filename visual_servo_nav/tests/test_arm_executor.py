"""Production arm executor contract.

The executor is the only place MissionOrchestrator's execute_step reaches real
actuators, so every 8095-verified safety constraint must hold here:

  * one persistent transport (never reopened per step),
  * @C26:ARMED:1 re-verified before every frame,
  * >= 100 ms frame spacing with a zero-wheel keepalive,
  * [900, 2100] soft limits and no disabled channel,
  * structural rejection of the broken ID 4 (wrist_roll),
  * any transport failure latches $DST! and fails closed,
  * dry-run writes exactly zero bytes.
"""
import json
from pathlib import Path

import pytest

from c26_isaac.control_link import MotionLink
from visual_servo_nav.arm_executor import (
    ArmExecutionError,
    ArmExecutor,
    build_servo_config,
    compute_adaptive_duration_ms,
)

WORKTREE = Path(__file__).resolve().parents[2]
CALIB = WORKTREE / 'calibration' / 'eye_in_hand_c26_20261208.json'


class Wire:
    """Minimal serial double: records frames, can be told to fail on frame N."""

    def __init__(self, *, fail_at=None):
        self.frames = []
        self.rx = b''
        self.fail_at = fail_at

    @property
    def in_waiting(self):
        return len(self.rx)

    def read(self, n):
        data, self.rx = self.rx[:n], self.rx[n:]
        return data

    def reset_input_buffer(self):
        self.rx = b''

    def write(self, data):
        if self.fail_at is not None and len(self.frames) >= self.fail_at:
            raise OSError('transport disconnected')
        self.frames.append(data)
        return len(data)

    def close(self):
        pass


def _calibration():
    return json.loads(CALIB.read_text(encoding='utf-8'))['servo_calibration']


def _servo_config():
    return build_servo_config(_calibration(), installation_id='c26-test-install')


def _link(*, armed=True, fail_at=None):
    now = [0.0]
    wire = Wire(fail_at=fail_at)
    # Mirror the production open_link() geometry so the zero-wheel keepalive is
    # encodable exactly like the deployed chassis link.
    link = MotionLink(wire, clock=lambda: now[0], servo_config=_servo_config(),
                      wheel_base=0.225, track_width=0.205, max_speed=0.3)
    link.armed = armed
    return link, wire, now


def _executor(*, motion_enabled=False, armed=True, fail_at=None, sleeps=None):
    link, wire, now = _link(armed=armed, fail_at=fail_at)
    slept = sleeps if sleeps is not None else []
    executor = ArmExecutor(
        link, motion_enabled=motion_enabled,
        clock=lambda: now[0],
        sleep=lambda seconds: (slept.append(seconds), now.__setitem__(0, now[0] + seconds)),
    )
    return executor, link, wire, now, slept


# --- servo config ---
def test_build_servo_config_excludes_id4_and_disabled_channels():
    config = _servo_config()
    assert config['installation_id'] == 'c26-test-install'
    assert sorted(config['channels']) == [0, 1, 2, 3, 5]
    assert 4 not in config['channels']
    for channel, (low, high) in config['channels'].items():
        assert (low, high) == (900, 2100), channel


def test_build_servo_config_requires_a_non_empty_installation_identity():
    with pytest.raises(ValueError):
        build_servo_config(_calibration(), installation_id='   ')


def test_build_servo_config_skips_explicitly_disabled_channels():
    calibration = {'channels': {
        '0': {'enabled': True, 'min_pwm': 900, 'max_pwm': 2100},
        '1': {'enabled': False, 'min_pwm': 900, 'max_pwm': 2100},
        '4': {'enabled': False, 'min_pwm': 900, 'max_pwm': 2100},
        '5': {'enabled': True, 'min_pwm': 1000, 'max_pwm': 2000},
    }}
    config = build_servo_config(calibration, installation_id='i')
    assert sorted(config['channels']) == [0, 5]
    assert config['channels'][5] == (1000, 2000)


# --- dry run ---
def test_dry_run_never_writes_a_byte_but_records_the_step():
    executor, link, wire, now, slept = _executor(motion_enabled=False)
    result = executor.execute_step('pre_grasp', {0: 1500, 5: 1250}, 1000)
    assert result['status'] == 'dry_run'
    assert result['stage'] == 'pre_grasp'
    assert wire.frames == []
    assert executor.hardware_writes == 0
    assert executor.steps == [{'stage': 'pre_grasp', 'pwms': {0: 1500, 5: 1250},
                               'duration_ms': 1000}]


def test_dry_run_still_enforces_the_id4_and_soft_limit_rules():
    executor, link, wire, now, slept = _executor(motion_enabled=False)
    with pytest.raises(ArmExecutionError, match='ID 4'):
        executor.execute_step('descend', {4: 1500}, 900)
    with pytest.raises(ArmExecutionError, match='soft limit'):
        executor.execute_step('descend', {0: 899}, 900)
    assert wire.frames == []
    assert executor.latched is True


# --- structural refusals ---
def test_id4_is_structurally_refused_before_any_transport_write():
    executor, link, wire, now, slept = _executor(motion_enabled=True)
    with pytest.raises(ArmExecutionError, match='ID 4'):
        executor.execute_step('descend', {0: 1500, 4: 1500}, 900)
    # ID 4 never reaches a servo frame; the only write a refusal may make is the
    # $DST! latch, which is the fail-closed transport stop.
    assert not [f for f in wire.frames if f.startswith(b'{')]
    assert wire.frames == [b'$DST!']
    assert executor.id4_commanded is True
    assert executor.latched is True


@pytest.mark.parametrize('pwms', [{0: 899}, {1: 2101}, {5: 2101}, {9: 1500}, {-1: 1500}])
def test_out_of_contract_channels_or_pwms_are_refused(pwms):
    executor, link, wire, now, slept = _executor(motion_enabled=True)
    with pytest.raises(ArmExecutionError):
        executor.execute_step('descend', pwms, 900)
    assert not [f for f in wire.frames if f.startswith(b'{')]


def test_motion_without_a_confirmed_arm_handshake_is_refused():
    executor, link, wire, now, slept = _executor(motion_enabled=True, armed=False)
    with pytest.raises(ArmExecutionError, match='armed'):
        executor.execute_step('pre_grasp', {0: 1500}, 1000)
    assert not [f for f in wire.frames if f.startswith(b'{')]
    assert executor.latched is True


# --- real frame emission ---
def test_armed_step_emits_one_servo_frame_and_feeds_the_watchdog():
    executor, link, wire, now, slept = _executor(motion_enabled=True)
    executor.execute_step('close_gripper', {5: 1750}, 500)
    servo_frames = [f for f in wire.frames if f.startswith(b'{')]
    assert servo_frames == [b'{#005P1750T0500!}']
    # The chassis watchdog must stay fed with an explicit zero-wheel keepalive.
    # The 80 ms servo quiet window holds the periodic $Car frame briefly so the
    # STM32 can process the servo packet without UART contention.
    link.tick()
    assert b'$Car:0.000000,0.000000,0.000000,0.000000!' not in wire.frames
    now[0] += 0.09
    link.tick()
    assert b'$Car:0.000000,0.000000,0.000000,0.000000!' in wire.frames
    assert executor.hardware_writes == 1


def test_frames_are_spaced_by_at_least_100ms():
    executor, link, wire, now, slept = _executor(motion_enabled=True)
    executor.execute_step('pre_grasp', {0: 1500}, 1000)
    assert slept == []  # first frame needs no delay
    executor.execute_step('descend', {0: 1490}, 900)
    assert slept, 'second frame must wait for the serial rate limit'
    assert sum(slept) >= 0.1
    assert executor.min_interval_s == 0.1


def test_a_short_duration_is_refused():
    executor, link, wire, now, slept = _executor(motion_enabled=True)
    with pytest.raises(ArmExecutionError, match='duration'):
        executor.execute_step('descend', {0: 1500}, 10)


def test_transport_failure_latches_and_reports_fail_closed():
    executor, link, wire, now, slept = _executor(motion_enabled=True, fail_at=0)
    with pytest.raises(ArmExecutionError, match='transport'):
        executor.execute_step('descend', {0: 1500}, 900)
    assert executor.latched is True
    assert executor.fault_reason


def test_after_a_latch_no_further_step_may_execute():
    executor, link, wire, now, slept = _executor(motion_enabled=True, fail_at=0)
    with pytest.raises(ArmExecutionError):
        executor.execute_step('descend', {0: 1500}, 900)
    with pytest.raises(ArmExecutionError, match='latched'):
        executor.execute_step('lift', {0: 1500}, 900)


def test_one_persistent_transport_is_reused_for_every_step():
    executor, link, wire, now, slept = _executor(motion_enabled=True)
    original_wire = link.wire
    for stage, pwms in (('pre_grasp', {0: 1500}), ('descend', {0: 1490}),
                        ('close_gripper', {5: 1750}), ('lift', {0: 1500})):
        now[0] += 0.2
        executor.execute_step(stage, pwms, 900)
    assert link.wire is original_wire
    assert len(executor.steps) == 4
    assert len([f for f in wire.frames if f.startswith(b'{')]) == 4


# --- feedback / reporting ---
def test_measure_grasp_is_honest_about_missing_gripper_sensing():
    executor, link, wire, now, slept = _executor(motion_enabled=False)
    assert executor.measure_grasp() == 'unknown_feedback'


def test_report_exposes_the_hardware_boundary():
    executor, link, wire, now, slept = _executor(motion_enabled=False)
    report = executor.report()
    assert report['hardware_qualified'] is False
    assert report['motion_enabled'] is False
    assert report['id4_commanded'] is False
    assert report['hardware_writes'] == 0
    assert report['latched'] is False


def test_per_channel_pacing_emits_plain_8095_frames_without_braces():
    link, wire, now = _link(armed=True)
    slept = []
    executor = ArmExecutor(
        link,
        motion_enabled=True,
        clock=lambda: now[0],
        sleep=lambda seconds: (slept.append(seconds), now.__setitem__(0, now[0] + seconds)),
        per_channel_pacing_s=0.10,
    )
    res = executor.execute_step('arm_to_search', {0: 1500, 1: 1856, 5: 1250}, 1000)
    assert res['status'] == 'sent'
    assert wire.frames == [
        b'#000P1500T1000!',
        b'#001P1856T1000!',
        b'#005P1250T1000!',
    ]
    assert slept.count(0.10) == 2


# --- smoothness: differential filtering, sync groups, adaptive duration ---
def test_differential_filtering_skips_unchanged_channels_within_deadband():
    executor, link, wire, now, slept = _executor(motion_enabled=True)
    keepalives = []
    original_submit = link.submit_twist

    def _submit(vx, vy, omega):
        keepalives.append((vx, vy, omega))
        return original_submit(vx, vy, omega)

    link.submit_twist = _submit
    first = executor.execute_step('pre_grasp', {0: 1500, 1: 1600}, 900)
    assert first['status'] == 'sent'
    assert [f for f in wire.frames if f.startswith(b'{')] == [
        b'{#000P1500T0900!#001P1600T0900!}',
    ]
    assert executor.last_pwms == {0: 1500, 1: 1600}

    now[0] += 0.2
    skipped = executor.execute_step('settle', {0: 1502, 1: 1598}, 900)
    assert skipped['status'] == 'sent'
    assert skipped['stage'] == 'settle'
    assert [f for f in wire.frames if f.startswith(b'{')] == [
        b'{#000P1500T0900!#001P1600T0900!}',
    ]
    # Even a fully skipped step feeds the zero-wheel keepalive.
    assert keepalives[-1] == (0.0, 0.0, 0.0)
    assert len(keepalives) == 2
    assert executor.hardware_writes == 1

    now[0] += 0.2
    partial = executor.execute_step('descend', {0: 1502, 1: 1650}, 900)
    assert partial['status'] == 'sent'
    servo_frames = [f for f in wire.frames if f.startswith(b'{')]
    assert servo_frames[-1] == b'{#001P1650T0900!}'
    assert executor.last_pwms == {0: 1500, 1: 1650}
    assert executor.hardware_writes == 2


def test_force_all_and_configured_deadband_reemit_unchanged_channels():
    link, wire, now = _link(armed=True)
    slept = []
    executor = ArmExecutor(
        link,
        motion_enabled=True,
        clock=lambda: now[0],
        sleep=lambda seconds: (slept.append(seconds), now.__setitem__(0, now[0] + seconds)),
        pwm_deadband=10,
    )
    executor.execute_step('step1', {0: 1500}, 900)
    now[0] += 0.2
    res = executor.execute_step('step2', {0: 1504}, 900)
    assert res['status'] == 'sent'
    assert [f for f in wire.frames if f.startswith(b'{')] == [b'{#000P1500T0900!}']
    now[0] += 0.2
    res = executor.execute_step('step3', {0: 1504}, 900, force_all=True)
    assert res['status'] == 'sent'
    assert [f for f in wire.frames if f.startswith(b'{')] == [
        b'{#000P1500T0900!}', b'{#000P1504T0900!}',
    ]
    assert executor.last_pwms == {0: 1504}

    link2, wire2, now2 = _link(armed=True)
    forced = ArmExecutor(
        link2,
        motion_enabled=True,
        clock=lambda: now2[0],
        sleep=lambda seconds: now2.__setitem__(0, now2[0] + seconds),
        force_all=True,
    )
    forced.execute_step('a', {0: 1500}, 900)
    now2[0] += 0.2
    forced.execute_step('b', {0: 1500}, 900)
    assert len([f for f in wire2.frames if f.startswith(b'{')]) == 2


def test_dry_run_does_not_pollute_differential_state():
    executor, link, wire, now, slept = _executor(motion_enabled=False)
    result = executor.execute_step('pre_grasp', {0: 1500}, 900)
    assert result['status'] == 'dry_run'
    assert executor.last_pwms == {}
    assert wire.frames == []


def test_differential_filtering_never_bypasses_safety_validation():
    executor, link, wire, now, slept = _executor(motion_enabled=True)
    executor.execute_step('pre_grasp', {0: 1500}, 900)
    with pytest.raises(ArmExecutionError, match='ID 4'):
        executor.execute_step('bad_id4', {0: 1500, 4: 1500}, 900)
    assert executor.latched is True
    assert executor.id4_commanded is True
    assert wire.frames[-1] == b'$DST!'
    assert not [f for f in wire.frames if b'#004' in f]


def test_sync_groups_batch_direct_and_daisy_channels_with_40ms_stagger():
    executor, link, wire, now, slept = _executor(motion_enabled=True)
    result = executor.execute_step(
        'arm_to_search',
        {0: 1500, 1: 1856, 2: 1600, 3: 1450, 5: 1250},
        1000,
    )
    assert result['status'] == 'sent'
    assert wire.frames == [
        b'{#000P1500T1000!#001P1856T1000!}',
        b'{#002P1600T1000!#003P1450T1000!}',
        b'{#005P1250T1000!}',
    ]
    assert slept == [0.04, 0.04]
    assert executor.sync_groups == ((0, 1), (2, 3), (5,))
    assert executor.group_pacing_s == pytest.approx(0.04)


def test_custom_sync_groups_emit_unlisted_channels_separately():
    link, wire, now = _link(armed=True)
    slept = []
    executor = ArmExecutor(
        link,
        motion_enabled=True,
        clock=lambda: now[0],
        sleep=lambda seconds: (slept.append(seconds), now.__setitem__(0, now[0] + seconds)),
        sync_groups=((2, 3),),
    )
    result = executor.execute_step(
        'custom', {0: 1500, 1: 1600, 2: 1700, 3: 1800}, 1000)
    assert result['status'] == 'sent'
    assert wire.frames == [
        b'{#002P1700T1000!#003P1800T1000!}',
        b'{#000P1500T1000!}',
        b'{#001P1600T1000!}',
    ]
    assert slept == [0.04, 0.04]


def test_new_executor_configuration_rejects_unsafe_values():
    link, _, _ = _link(armed=True)
    for kwargs in (
        {'pwm_deadband': -1},
        {'group_pacing_s': -0.1},
        {'group_pacing_s': float('nan')},
        {'sync_groups': ((4,),)},
        {'sync_groups': ((0, 0),)},
        {'sync_groups': ((0,), (0, 5))},
        {'sync_groups': ((6,),)},
        {'sync_groups': ((0,), ())},
        {'sync_groups': '01'},
        {'force_all': 1},
    ):
        with pytest.raises(ValueError):
            ArmExecutor(link, motion_enabled=True, **kwargs)


def test_compute_adaptive_duration_ms_scales_with_max_displacement_and_clamps():
    assert compute_adaptive_duration_ms({0: 1500}, {0: 1500}) == 450
    assert compute_adaptive_duration_ms({0: 1500}, {0: 1510}) == 450
    assert compute_adaptive_duration_ms({0: 900}, {0: 2100}) == 1300
    mid = int(round((300 / 7.407) * 16.0))
    assert compute_adaptive_duration_ms({0: 1500}, {0: 1800}) == mid
    # The largest joint displacement drives the duration of a multi-joint move.
    assert compute_adaptive_duration_ms(
        {0: 1500, 1: 1500}, {0: 1510, 1: 1800}) == mid
    # Tuning kwargs are honoured.
    assert compute_adaptive_duration_ms(
        {0: 1500}, {0: 1800}, ms_per_deg=40.0) == 1300
    assert compute_adaptive_duration_ms(
        {0: 1500}, {0: 1520}, ms_per_deg=1.0, min_ms=100) == 100
    # A channel with no previous command is measured from the neutral 1500 PWM.
    assert compute_adaptive_duration_ms({}, {0: 1500}) == 450
    assert compute_adaptive_duration_ms(None, {0: 1600}) == 450
    assert compute_adaptive_duration_ms({}, {0: 2100}) == int(
        round((600 / 7.407) * 16.0))


def test_compute_adaptive_duration_ms_rejects_invalid_parameters():
    with pytest.raises(ValueError):
        compute_adaptive_duration_ms({0: 1500}, {0: float('nan')})
    with pytest.raises(ValueError):
        compute_adaptive_duration_ms({0: 1500}, {0: 1800}, us_per_deg=0)
    with pytest.raises(ValueError):
        compute_adaptive_duration_ms({0: 1500}, {0: 1800}, ms_per_deg=-1)
    with pytest.raises(ValueError):
        compute_adaptive_duration_ms({0: 1500}, {0: 1800}, min_ms=1000, max_ms=500)
    with pytest.raises(ValueError):
        compute_adaptive_duration_ms('bad', {0: 1800})
