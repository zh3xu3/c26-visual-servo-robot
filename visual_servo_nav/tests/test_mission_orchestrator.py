"""End-to-end mission orchestrator tests: full closed loop + every fault branch.

All tests run offline with injected clocks/streams/links.  ``motion_enabled=False``
dry-run never touches hardware; the motion-enabled paths use a fake link that records
every write so the ``$DST!`` latch can be asserted.
"""
import json
from pathlib import Path

import pytest

from visual_servo_nav.mission_orchestrator import (
    FAULT_STOP,
    MissionConfig,
    MissionOrchestrator,
    MissionState,
)

WORKTREE = Path(__file__).resolve().parents[2]


def _accepted_onnx_path():
    """Resolve the accepted ONNX artifact exactly like the production bridge."""
    from visual_servo_nav.hand_eye_bridge import resolve_onnx_policy_path
    return resolve_onnx_policy_path(None)


ACCEPTED_ONNX = _accepted_onnx_path()
LOOK_POSE = {0: 1559, 1: 1189, 2: 1870, 3: 922, 4: 1500}
onnx_available = pytest.mark.skipif(not ACCEPTED_ONNX.is_file(),
                                    reason='accepted 4-DOF ONNX artifact not present')


def _servo_config(calibrated=False):
    from visual_servo_nav.config import load_config
    payload = json.loads((WORKTREE / 'visual_servo_config.json').read_text(encoding='utf-8'))
    payload['calibrated'] = calibrated
    tmp = Path(__file__).resolve().parent / '.tmp_mission_config.json'
    tmp.write_text(json.dumps(payload), encoding='utf-8')
    try:
        return load_config(tmp)
    finally:
        tmp.unlink(missing_ok=True)


class FakeLink:
    """Records every write; ``stop()`` is the only actuator interaction ever allowed."""

    def __init__(self, *, armed=True, fail_writes=False):
        self.armed = armed
        self.fail_writes = fail_writes
        self.twists = []
        self.stops = 0
        self.frames = []

    def submit_twist(self, vx, vy, omega):
        if self.fail_writes:
            raise OSError('serial disconnected')
        if not self.armed:
            return False
        self.twists.append((vx, vy, omega))
        self.frames.append(('twist', vx, vy, omega))
        return True

    def stop(self):
        self.stops += 1
        self.frames.append(('stop',))
        self.armed = False
        return True


class FakeArm:
    """Servo-side stub: records each commanded step and the measured grasp outcome."""

    def __init__(self, outcomes=None, *, fail_at=None):
        self.outcomes = list(outcomes or ['grasped'])
        self.fail_at = fail_at
        self.step_calls = []
        self.stop_calls = 0

    def execute_step(self, stage, pwms, duration_ms):
        if self.fail_at == stage:
            raise OSError('servo serial lost during ' + stage)
        assert 4 not in pwms, 'ID 4 must never be commanded'
        for ch, pwm in pwms.items():
            assert 900 <= int(pwm) <= 2100
        self.step_calls.append({'stage': stage, 'pwms': dict(pwms),
                                'duration_ms': duration_ms})
        return {'stage': stage, 'ok': True}

    def measure_grasp(self):
        return self.outcomes.pop(0) if self.outcomes else 'grasped'


def _detection(cx=320.0, cy=240.0, color='red'):
    return {'color': color, 'label': color, 'score': 0.9,
            'cx': cx, 'cy': cy, 'box_xywh': [cx - 20, cy - 20, 40, 40]}


def _frame(now, *, dets=None, mode='H', age=0.0, frame_id=None, lidar_m=None):
    return {
        'captured_at': now,
        'age_s': age,
        'mode': mode,
        'frame_id': frame_id,
        'detections': {'accepted': dets if dets is not None else [_detection()],
                       'rejected': []},
        'lidar_front_m': lidar_m,
    }


def _orchestrator(servo_config, *, link=None, arm=None, motion_enabled=False,
                  calibrated=None, armed=None, onnx_path=None, **cfg_kwargs):
    cfg = MissionConfig(**cfg_kwargs)
    return MissionOrchestrator(
        servo_config, cfg, link=link, arm=arm, motion_enabled=motion_enabled,
        calibrated=servo_config.calibrated if calibrated is None else calibrated,
        arm_pose_lookup=lambda: dict(LOOK_POSE),
        onnx_policy_path=onnx_path,
        clock=lambda: 0.0,
    )


# ---------------------------------------------------------------------------
# Contract / construction
# ---------------------------------------------------------------------------
def test_mission_config_validates_bounds():
    cfg = MissionConfig()
    assert cfg.max_grasp_retries == 1
    assert cfg.nav_timeout_s > 0 and cfg.obstacle_stop_m > 0
    with pytest.raises(ValueError):
        MissionConfig(max_grasp_retries=-1)
    with pytest.raises(ValueError):
        MissionConfig(target_loss_timeout_s=0.0)
    with pytest.raises(ValueError):
        MissionConfig(obstacle_stop_m=0.0)
    with pytest.raises(ValueError):
        MissionConfig(solver='magic')


def test_state_enum_matches_required_sequence():
    names = [s.name for s in MissionState]
    for required in ('IDLE', 'NAV_TO_ZONE', 'SEARCH_640', 'BRAKE_SWITCH', 'ALIGN_320',
                     'GRASP_PLAN', 'GRASP_EXEC', 'NAV_TO_DROP', 'RELEASE', 'DONE'):
        assert required in names
    assert FAULT_STOP == MissionState.FAULT_STOP
    assert MissionState.ESTOP_LOCKED in set(MissionState)


# ---------------------------------------------------------------------------
# Happy path: analytic_ik and onnx_4dof, dry-run (motion_enabled=False)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('solver', ['analytic_ik', 'onnx_4dof'])
def test_full_end_to_end_success_dry_run(solver):
    cfg = _servo_config()
    arm = FakeArm(outcomes=['grasped'])
    link = FakeLink()
    orch = _orchestrator(cfg, link=link, arm=arm, motion_enabled=False, solver=solver)
    assert orch.motion_enabled is False

    seq = orch.run_full_mission(detection_stream=[_frame(t) for t in (0.0, 0.2, 0.4)],
                                nav_ticks=[0.1, 0.2, 0.3],
                                lidar_front_m=1.2)
    assert orch.state == MissionState.DONE
    assert seq[0] == MissionState.IDLE
    for required in (MissionState.NAV_TO_ZONE, MissionState.SEARCH_640,
                     MissionState.BRAKE_SWITCH, MissionState.ALIGN_320,
                     MissionState.GRASP_PLAN, MissionState.GRASP_EXEC,
                     MissionState.NAV_TO_DROP, MissionState.RELEASE,
                     MissionState.DONE):
        assert required in seq, f'{required} missing from {seq}'
    # ---- dry run: zero hardware writes ----
    assert link.twists == [] and link.stops == 0
    assert orch.hazard_summary()['hardware_writes'] == 0
    transitions = orch.transitions
    assert all(row['motion_enabled'] is False for row in transitions)
    # plan recorded per stage, no ID 4 anywhere, everything inside soft limits
    stages = [s['stage'] for s in orch.grasp_steps]
    assert stages[:4] == ['pre_grasp', 'descend', 'close_gripper', 'lift']
    for step in orch.grasp_steps:
        assert 4 not in step['pwms']
        assert all(900 <= int(p) <= 2100 for p in step['pwms'].values())
    assert orch.grasp_result['state'] == 'grasped'
    assert orch.summary()['solver'] == solver
    assert orch.summary()['retries_used'] == 0


@onnx_available
def test_onnx_solver_used_in_full_mission_and_keeps_id4_out():
    cfg = _servo_config()
    orch = _orchestrator(cfg, link=FakeLink(), arm=FakeArm(), motion_enabled=False,
                         solver='onnx_4dof', onnx_path=ACCEPTED_ONNX)
    orch.run_full_mission(detection_stream=[_frame(t) for t in (0.0, 0.2, 0.4)],
                          nav_ticks=[0.1, 0.2, 0.3], lidar_front_m=1.2)
    assert orch.state == MissionState.DONE
    assert orch.plan_solver == 'onnx_4dof'
    assert orch.summary()['plan_solver_used'] == 'onnx_4dof'
    for step in orch.grasp_steps:
        assert 4 not in step['pwms']


# ---------------------------------------------------------------------------
# Fail-closed gates
# ---------------------------------------------------------------------------
def test_motion_enabled_requires_calibrated_config():
    cfg = _servo_config(calibrated=False)
    with pytest.raises(ValueError, match='calibrat|校准'):
        _orchestrator(cfg, link=FakeLink(), arm=FakeArm(), motion_enabled=True,
                      calibrated=False)


def test_motion_enabled_requires_armed_link():
    cfg = _servo_config(calibrated=True)
    with pytest.raises(ValueError, match='arm|解锁'):
        _orchestrator(cfg, link=FakeLink(armed=False), arm=FakeArm(),
                      motion_enabled=True, calibrated=True, armed=False)
    # Dry run with an unarmed link is fine and never writes.
    link = FakeLink(armed=False)
    orch = _orchestrator(cfg, link=link, arm=FakeArm(), motion_enabled=False,
                         calibrated=True, armed=False)
    orch.run_full_mission(detection_stream=[_frame(t) for t in (0.0, 0.2, 0.4)],
                          nav_ticks=[0.1, 0.2], lidar_front_m=1.2)
    assert link.twists == [] and link.stops == 0


def test_invalid_or_unreachable_grasp_plan_fails_closed():
    cfg = _servo_config()
    orch = _orchestrator(cfg, link=FakeLink(), arm=FakeArm(), motion_enabled=False)
    # A detection localized far outside the 4-axis reach -> GRASP_PLAN must fault.
    bad = _frame(0.0, dets=[_detection(cx=20.0, cy=30.0)])
    seq = orch.run_full_mission(detection_stream=[bad, bad, bad],
                                nav_ticks=[0.1], lidar_front_m=1.2)
    assert orch.state == MissionState.FAULT_STOP
    assert orch.fault_reason in ('grasp_unreachable', 'localization_failed')
    assert MissionState.GRASP_EXEC not in seq


# ---------------------------------------------------------------------------
# Fault branches
# ---------------------------------------------------------------------------
def test_target_lost_timeout_latches_fault_and_stops():
    cfg = _servo_config(calibrated=True)
    link = FakeLink()
    orch = _orchestrator(cfg, link=link, arm=FakeArm(), motion_enabled=True,
                         calibrated=True, armed=True, target_loss_timeout_s=0.4)
    frames = [_frame(0.0), _frame(0.2), _frame(0.4, dets=[]), _frame(0.9, dets=[])]
    orch.run_full_mission(detection_stream=frames, nav_ticks=[0.1], lidar_front_m=1.2)
    assert orch.state == MissionState.FAULT_STOP
    assert orch.fault_reason == 'target_lost'
    assert link.stops >= 1
    assert link.frames and link.frames[-1][0] == 'stop'


def test_obstacle_close_brakes_and_latches():
    cfg = _servo_config(calibrated=True)
    link = FakeLink()
    orch = _orchestrator(cfg, link=link, arm=FakeArm(), motion_enabled=True,
                         calibrated=True, armed=True, obstacle_stop_m=0.30)
    orch.run_full_mission(detection_stream=[_frame(0.0), _frame(0.2)],
                          nav_ticks=[0.1, 0.2], lidar_front_m=0.12)
    assert orch.state == MissionState.FAULT_STOP
    assert orch.fault_reason == 'obstacle_stop'
    assert link.stops >= 1


def test_stale_vision_frame_fails_closed():
    cfg = _servo_config(calibrated=True)
    link = FakeLink()
    orch = _orchestrator(cfg, link=link, arm=FakeArm(), motion_enabled=True,
                         calibrated=True, armed=True)
    orch.run_full_mission(detection_stream=[_frame(0.0, age=0.0), _frame(0.2, age=5.0)],
                          nav_ticks=[0.1], lidar_front_m=1.2)
    assert orch.state == MissionState.FAULT_STOP
    assert orch.fault_reason == 'stale_frame'
    assert link.stops >= 1


def test_empty_grasp_retries_once_then_succeeds():
    cfg = _servo_config(calibrated=True)
    arm = FakeArm(outcomes=['empty_grasp', 'grasped'])
    link = FakeLink()
    orch = _orchestrator(cfg, link=link, arm=arm, motion_enabled=True,
                         calibrated=True, armed=True, max_grasp_retries=1)
    seq = orch.run_full_mission(detection_stream=[_frame(t) for t in (0.0, 0.2, 0.4)],
                                nav_ticks=[0.1, 0.2], lidar_front_m=1.2)
    assert orch.state == MissionState.DONE
    assert seq.count(MissionState.GRASP_EXEC) == 2
    assert orch.summary()['retries_used'] == 1
    assert orch.grasp_result['state'] == 'grasped'
    assert 4 not in {ch for step in orch.grasp_steps for ch in step['pwms']}


def test_empty_grasp_exceeding_retries_faults_stop():
    cfg = _servo_config(calibrated=True)
    arm = FakeArm(outcomes=['empty_grasp', 'empty_grasp', 'empty_grasp'])
    link = FakeLink()
    orch = _orchestrator(cfg, link=link, arm=arm, motion_enabled=True,
                         calibrated=True, armed=True, max_grasp_retries=1)
    orch.run_full_mission(detection_stream=[_frame(t) for t in (0.0, 0.2, 0.4)],
                          nav_ticks=[0.1, 0.2], lidar_front_m=1.2)
    assert orch.state == MissionState.FAULT_STOP
    assert orch.fault_reason == 'grasp_retries_exhausted'
    assert orch.summary()['retries_used'] == 1
    assert link.stops >= 1


def test_cube_dropped_also_triggers_bounded_retry():
    cfg = _servo_config(calibrated=True)
    arm = FakeArm(outcomes=['cube_dropped', 'grasped'])
    orch = _orchestrator(cfg, link=FakeLink(), arm=arm, motion_enabled=True,
                         calibrated=True, armed=True, max_grasp_retries=1)
    orch.run_full_mission(detection_stream=[_frame(t) for t in (0.0, 0.2, 0.4)],
                          nav_ticks=[0.1, 0.2], lidar_front_m=1.2)
    assert orch.state == MissionState.DONE
    assert orch.summary()['retries_used'] == 1
    assert orch.grasp_result['state'] == 'grasped'


def test_serial_write_failure_latches_fault_stop():
    cfg = _servo_config(calibrated=True)
    link = FakeLink(fail_writes=True)
    orch = _orchestrator(cfg, link=link, arm=FakeArm(), motion_enabled=True,
                         calibrated=True, armed=True)
    orch.run_full_mission(detection_stream=[_frame(t) for t in (0.0, 0.2)],
                          nav_ticks=[0.1, 0.2], lidar_front_m=1.2)
    assert orch.state == MissionState.FAULT_STOP
    assert orch.fault_reason in ('serial_write_failed', 'link_write_failed')
    assert link.stops >= 1


def test_servo_step_failure_latches_fault_stop():
    cfg = _servo_config(calibrated=True)
    arm = FakeArm(fail_at='descend')
    link = FakeLink()
    orch = _orchestrator(cfg, link=link, arm=arm, motion_enabled=True,
                         calibrated=True, armed=True)
    orch.run_full_mission(detection_stream=[_frame(t) for t in (0.0, 0.2, 0.4)],
                         nav_ticks=[0.1, 0.2], lidar_front_m=1.2)
    assert orch.state == MissionState.FAULT_STOP
    assert orch.fault_reason == 'grasp_exec_failed'
    assert link.stops >= 1
    assert [c['stage'] for c in arm.step_calls] == ['pre_grasp']


def test_estop_interrupt_latches_and_never_resumes():
    cfg = _servo_config(calibrated=True)
    link = FakeLink()
    orch = _orchestrator(cfg, link=link, arm=FakeArm(), motion_enabled=True,
                         calibrated=True, armed=True)

    class InterruptingArm(FakeArm):
        def execute_step(self, stage, pwms, duration_ms):
            orch.emergency_stop('operator_estop')
            return super().execute_step(stage, pwms, duration_ms)

    orch.arm = InterruptingArm()
    orch.run_full_mission(detection_stream=[_frame(t) for t in (0.0, 0.2, 0.4)],
                          nav_ticks=[0.1, 0.2], lidar_front_m=1.2)
    assert orch.state in (MissionState.ESTOP_LOCKED, MissionState.FAULT_STOP)
    assert link.stops >= 1
    assert orch.emergency_stop_called is True
    # Nothing may resume after the latch.
    with pytest.raises(RuntimeError, match='estop|locked|locked out'):
        orch.run_full_mission(detection_stream=[], nav_ticks=[], lidar_front_m=1.2)


def test_dry_run_records_every_transition_and_plan():
    cfg = _servo_config()
    orch = _orchestrator(cfg, link=FakeLink(), arm=FakeArm(), motion_enabled=False)
    orch.run_full_mission(detection_stream=[_frame(t) for t in (0.0, 0.2, 0.4)],
                          nav_ticks=[0.1, 0.2, 0.3], lidar_front_m=1.2)
    rows = orch.transitions
    assert len(rows) >= 9
    for row in rows:
        assert set(('from', 'to', 'at', 'reason', 'motion_enabled')) <= set(row)
    assert orch.summary()['states_visited'] >= 9
    assert orch.summary()['motion_enabled'] is False
    assert orch.summary()['hardware_writes'] == 0
    assert orch.plan is not None
    assert orch.plan['motion_enabled'] is False


def test_mission_report_is_json_serialisable_and_fail_closed_flags():
    cfg = _servo_config()
    orch = _orchestrator(cfg, link=FakeLink(), arm=FakeArm(), motion_enabled=False)
    orch.run_full_mission(detection_stream=[_frame(t) for t in (0.0, 0.2, 0.4)],
                          nav_ticks=[0.1, 0.2, 0.3], lidar_front_m=1.2)
    report = orch.report()
    text = json.dumps(report, ensure_ascii=False)
    assert 'DONE' in text
    assert report['task_id'] == 'C26-E2E-GRASP-INTEGRATION-20261208'
    assert report['motion_enabled'] is False
    assert report['hardware_writes'] == 0
    assert report['hardware_qualified'] is False
    assert report['solver'] in ('analytic_ik', 'onnx_4dof')
    assert report['id4_commanded'] is False
