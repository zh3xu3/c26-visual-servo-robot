"""Unit tests for the fused C26 Eye-in-Hand 4-axis kinematics & visual-servo bridge."""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from calibration.arm_hand_eye_tool import (
    DEFAULT_EYE_IN_HAND,
    GRIPPER_CALIB_SCHEMA,
    EyeInHandKinematics,
    load_eye_in_hand_calibration,
    validate_servo_calibration,
)
from visual_servo_nav.hand_eye_bridge import (
    DEFAULT_ONNX_POLICY_SHA256,
    DEFAULT_ONNX_V2_POLICY_SHA256,
    DEFAULT_ONNX_V3_POLICY_SHA256,
    DEFAULT_TIP_X_BIAS_MM,
    GRASP_SOLVERS,
    JOINT_LIMIT_DEG,
    HandEyeGraspBridge,
    Onnx4DofPolicySolver,
    Onnx4DofV2PolicySolver,
    Onnx4DofV3PolicySolver,
    OnnxPolicyError,
    resolve_onnx_policy_path,
    resolve_onnx_v2_policy_path,
    resolve_onnx_v3_policy_path,
    stage_flags_for_stage,
    stage_flags_for_z_mm,
    stage_flags_v3_for_stage,
    stage_flags_v3_for_z_mm,
)

# Accepted 4-DOF grasp policy artifact (read-only reuse of the prior task's delivery).
# Resolved through the production path finder so the very same tests exercise the
# Windows delivery copy and the Raspberry Pi deployment copy.
ACCEPTED_ONNX = resolve_onnx_policy_path(None)
# Verified real-arm "camera looking down at the desk" pose used by the accepted session.
LOOK_POSE = {0: 1559, 1: 1189, 2: 1870, 3: 922, 4: 1500}
DISK_DET = {'label': 'red', 'score': 0.95, 'cx': 320.0, 'cy': 240.0}


def test_verified_c26_eye_in_hand_artifact_loads_and_validates():
    calib = load_eye_in_hand_calibration(DEFAULT_EYE_IN_HAND, require_passed=True)
    assert calib['session_id'] == 'eih_20261208T085843Z'
    assert calib['stationary_board_gate']['passed'] is True
    assert calib['stationary_board_gate']['median_err_mm'] <= 2.0
    assert calib['stationary_board_gate']['max_err_mm'] <= 3.0

    kin = EyeInHandKinematics(calib=calib)
    assert 4 not in kin.enabled_channels()
    assert kin.enabled_channels() == [0, 1, 2, 3, 5]
    v = validate_servo_calibration(kin.to_validator_servo_config())
    assert v['valid'] is True, v['issues']


def test_search640_and_grasp320_project_to_same_base_point_and_plan_4axis_grasp():
    bridge = HandEyeGraspBridge()
    # Realistic camera-looking-down pose (from verified calibration session sample #2)
    look_pose = {0: 1559, 1: 1189, 2: 1870, 3: 922, 4: 1500}

    # Same physical target pixel in 640x480 (search640) vs 320x240 (grasp320)
    det_640 = {'label': 'red', 'score': 0.96, 'cx': 320.0, 'cy': 240.0}
    det_320 = {'label': 'red', 'score': 0.94, 'cx': 160.0, 'cy': 120.0}

    loc_640 = bridge.localize_detection(det_640, look_pose, image_size=(640, 480))
    loc_320 = bridge.localize_detection(det_320, look_pose, image_size=(320, 240))
    assert np.allclose(loc_640['base_xyz_mm'], loc_320['base_xyz_mm'], atol=1e-2)
    # Target should land in front of robot (+X ~ 180-240 mm) on desk+15mm plane
    assert 150.0 <= loc_640['base_xyz_mm'][0] <= 260.0
    assert abs(loc_640['base_xyz_mm'][2] - (bridge.kin.desk_z_mm + 15.0)) < 0.1

    plan = bridge.plan_4axis_grasp(det_640, look_pose, image_size=(640, 480))
    assert plan['motion_enabled'] is False
    assert plan['reachable'] is True
    assert plan['grasp']['fk_err_mm'] < 1.0
    assert plan['pre_grasp']['fk_err_mm'] < 1.0
    assert len(plan['steps']) == 4
    # Broken ID 4 must NEVER appear in any commanded PWM step
    for step in plan['steps']:
        assert 4 not in step['pwms']
        for ch, pwm in step['pwms'].items():
            assert 900 <= pwm <= 2100


def test_unreachable_target_fails_closed():
    kin = EyeInHandKinematics()
    ik = kin.solve_4axis_ik_pwms([800.0, 0.0, 0.0])
    assert ik['reachable'] is False
    assert ik['pwms'] is None


def _servo_calibration_payload(gripper=None):
    calib = load_eye_in_hand_calibration(DEFAULT_EYE_IN_HAND, require_passed=True)
    payload = {
        'schema': 'c26-arm-servo-calib-v1',
        'verified_by_operator': True,
        'channels': {k: dict(v) for k, v in calib['servo_calibration']['channels'].items()},
    }
    if gripper is not None:
        payload['gripper'] = gripper
    return payload


def test_persisted_gripper_calibration_feeds_grasp_plan(tmp_path):
    """The 8095 UI writes servo_calibration.json; the bridge must read the same file."""
    path = tmp_path / 'servo_calibration.json'
    path.write_text(json.dumps(_servo_calibration_payload({
        'schema': GRIPPER_CALIB_SCHEMA,
        'open_pwm': 1300,
        'close_pwm': 1700,
        'tip_z_offset_mm': 12.5,
    })), encoding='utf-8')

    bridge = HandEyeGraspBridge(servo_calibration_path=path)
    assert bridge.gripper_cfg['open_pwm'] == 1300
    assert bridge.gripper_cfg['close_pwm'] == 1700
    assert bridge.summary['gripper']['tip_z_offset_mm'] == 12.5

    look_pose = {0: 1559, 1: 1189, 2: 1870, 3: 922, 4: 1500}
    det = {'label': 'red', 'score': 0.95, 'cx': 320.0, 'cy': 240.0}
    plan = bridge.plan_4axis_grasp(det, look_pose)
    assert plan['motion_enabled'] is False
    assert plan['reachable'] is True
    assert plan['tip_z_offset_mm'] == 12.5
    assert plan['gripper_open_pwm'] == 1300
    assert plan['gripper_close_pwm'] == 1700
    grasp_z = plan['localization']['base_xyz_mm'][2]
    # Fingertip is 12.5 mm below the FK tip origin: the commanded tip is raised.
    assert plan['grasp']['target_xyz_mm'][2] == pytest.approx(grasp_z + 12.5, abs=0.06)
    assert plan['pre_grasp']['target_xyz_mm'][2] == pytest.approx(grasp_z + 12.5 + 55.0, abs=0.06)
    assert plan['steps'][0]['pwms'][5] == 1300
    assert plan['steps'][2]['pwms'] == {5: 1700}
    assert plan['steps'][3]['pwms'][5] == 1700
    for step in plan['steps']:
        assert 4 not in step['pwms']

    # Bridge defaults stay backwards compatible when the file is absent.
    plain = HandEyeGraspBridge(servo_calibration_path=tmp_path / 'absent.json')
    assert plain.gripper_cfg['open_pwm'] == 1250
    assert plain.gripper_cfg['close_pwm'] == 1750
    assert plain.gripper_cfg['tip_z_offset_mm'] == 0.0

    # A corrupt persisted calibration must fail closed instead of silently planning.
    path.write_text(json.dumps(_servo_calibration_payload({
        'schema': GRIPPER_CALIB_SCHEMA, 'open_pwm': 1000, 'close_pwm': 5000,
        'tip_z_offset_mm': 0.0})), encoding='utf-8')
    with pytest.raises(ValueError, match='close_pwm'):
        HandEyeGraspBridge(servo_calibration_path=path)


# ---------------------------------------------------------------------------
# Module 1: ONNX 4-DOF solver integration, solver switch and comparison
# ---------------------------------------------------------------------------
onnx_available = pytest.mark.skipif(
    not ACCEPTED_ONNX.is_file(),
    reason='accepted 4-DOF ONNX artifact is not present on this machine')


def _bridge(**kwargs):
    return HandEyeGraspBridge(servo_calibration_path=kwargs.pop(
        'servo_calibration_path', Path('nonexistent-servo-calibration.json')), **kwargs)


@onnx_available
def test_onnx_solver_loads_accepted_artifact_and_reports_contract():
    solver = Onnx4DofPolicySolver(ACCEPTED_ONNX)
    assert solver.available is True
    assert solver.load_error is None
    assert solver.sha256 == DEFAULT_ONNX_POLICY_SHA256
    assert solver.io_contract['input_shape'] == [1, 10]
    assert solver.io_contract['target_shape'] == [1, 5]
    assert solver.io_contract['output_shape'] == [1, 5]

    # The policy output for a grasp-stage target keeps ID 4 pinned at exactly zero.
    out = solver.solve([205.0, 10.0, -64.4], stage=0)
    assert out['solver'] == 'onnx_4dof'
    assert out['id4_rad'] == 0.0
    assert len(out['angles_deg']) == 5
    assert out['angles_deg'][4] == 0.0
    assert sorted(out['pwms']) == [0, 1, 2, 3]
    assert all(900 <= pwm <= 2100 for pwm in out['pwms'].values())
    assert out['stage'] == 0


@onnx_available
def test_onnx_solver_rejects_unreachable_target_and_never_returns_id4():
    solver = Onnx4DofPolicySolver(ACCEPTED_ONNX)
    # Far outside the verified desk workspace envelope -> fail closed, no PWM at all.
    with pytest.raises(OnnxPolicyError, match='workspace|envelope|可达'):
        solver.solve([800.0, 0.0, 0.0], stage=0)
    # Even a "valid-looking" target keeps the disabled channel out of every result.
    far_z = solver.solve([200.0, 0.0, 35.0], stage=2)
    assert 4 not in far_z['pwms']


def test_onnx_solver_missing_file_fails_closed(tmp_path):
    solver = Onnx4DofPolicySolver(tmp_path / 'absent.onnx')
    assert solver.available is False
    assert solver.load_error is not None
    assert 'absent' in str(solver.load_error) or 'not found' in solver.load_error.lower()
    with pytest.raises(OnnxPolicyError):
        solver.solve([205.0, 10.0, -64.4], stage=0)


def test_onnx_solver_sha_mismatch_fails_closed(tmp_path):
    tampered = tmp_path / 's2_ff_target_4dof.onnx'
    tampered.write_bytes(b'not an onnx model')
    solver = Onnx4DofPolicySolver(tampered)
    assert solver.available is False
    with pytest.raises(OnnxPolicyError):
        solver.solve([205.0, 10.0, -64.4], stage=0)


def test_resolve_onnx_policy_path_prefers_explicit_then_env_then_local(monkeypatch, tmp_path):
    explicit = tmp_path / 'explicit.onnx'
    assert resolve_onnx_policy_path(explicit) == explicit
    env_path = tmp_path / 'env.onnx'
    monkeypatch.setenv('C26_GRASP_ONNX_PATH', str(env_path))
    assert resolve_onnx_policy_path(None) == env_path
    monkeypatch.delenv('C26_GRASP_ONNX_PATH')
    resolved = resolve_onnx_policy_path(None)
    assert resolved.name == 's2_ff_target_4dof.onnx'


@onnx_available
def test_plan_4axis_grasp_solver_switch_and_compare_solvers():
    bridge = _bridge(onnx_policy_path=ACCEPTED_ONNX)
    assert bridge.onnx_solver.available is True

    analytic = bridge.plan_4axis_grasp(DISK_DET, LOOK_POSE, solver='analytic_ik')
    onnx = bridge.plan_4axis_grasp(DISK_DET, LOOK_POSE, solver='onnx_4dof')
    assert analytic['solver'] == 'analytic_ik'
    assert onnx['solver'] == 'onnx_4dof'
    assert analytic['motion_enabled'] is False and onnx['motion_enabled'] is False
    assert onnx['fallback_used'] is False
    assert analytic['reachable'] is True and onnx['reachable'] is True
    # Both solvers must reach the same localized cube point; the FK error of the
    # ONNX path is measured on the same scale as the analytic one.
    assert np.allclose(analytic['localization']['base_xyz_mm'],
                       onnx['localization']['base_xyz_mm'], atol=1e-9)
    assert onnx['grasp']['fk_err_mm'] <= 2.5
    assert onnx['pre_grasp']['fk_err_mm'] <= 2.5
    for plan in (analytic, onnx):
        assert [s['stage'] for s in plan['steps']] == \
            ['pre_grasp', 'descend', 'close_gripper', 'lift']
        for step in plan['steps']:
            assert 4 not in step['pwms']
            assert all(900 <= pwm <= 2100 for pwm in step['pwms'].values())

    comparison = bridge.compare_solvers(DISK_DET, LOOK_POSE)
    assert comparison['motion_enabled'] is False
    assert comparison['analytic']['solver'] == 'analytic_ik'
    assert comparison['onnx']['solver'] == 'onnx_4dof'
    assert comparison['onnx']['available'] is True
    assert comparison['onnx']['fallback_used'] is False
    assert comparison['agreement']['pwm_delta_max'] <= 200
    assert comparison['agreement']['fk_err_delta_mm'] <= 3.0
    assert comparison['agreement']['both_reachable'] is True
    assert comparison['agreement']['id4_present'] is False
    assert comparison['onnx']['end_effector_error_mm'] < 4.0
    assert comparison['analytic']['end_effector_error_mm'] < 2.0
    # Explicit per-axis PWM table for the operator (channels 0..3 only).
    assert sorted(comparison['agreement']['pwm_by_channel']) == ['0', '1', '2', '3']
    for ch, row in comparison['agreement']['pwm_by_channel'].items():
        assert row['analytic'] is not None and row['onnx'] is not None
        assert row['delta'] == row['onnx'] - row['analytic']


def test_compare_solvers_without_onnx_reports_unavailable_not_silent():
    bridge = _bridge(onnx_policy_path=Path('definitely-missing/s2_ff_target_4dof.onnx'))
    assert bridge.onnx_solver.available is False
    comparison = bridge.compare_solvers(DISK_DET, LOOK_POSE)
    assert comparison['onnx']['available'] is False
    assert comparison['onnx']['reason']
    # The analytic side is still fully usable and never contains ID 4.
    assert comparison['analytic']['reachable'] is True
    for step in comparison['analytic']['steps']:
        assert 4 not in step['pwms']


def test_plan_with_onnx_solver_and_missing_model_falls_back_explicitly():
    bridge = _bridge(onnx_policy_path=Path('definitely-missing/s2_ff_target_4dof.onnx'))
    plan = bridge.plan_4axis_grasp(DISK_DET, LOOK_POSE, solver='onnx_4dof',
                                   allow_fallback=True)
    assert plan['solver'] == 'analytic_ik'
    assert plan['requested_solver'] == 'onnx_4dof'
    assert plan['fallback_used'] is True
    assert plan['fallback_reason']
    # Without allow_fallback the same request must fail closed instead.
    with pytest.raises(OnnxPolicyError):
        bridge.plan_4axis_grasp(DISK_DET, LOOK_POSE, solver='onnx_4dof')


def test_plan_rejects_unknown_solver_name():
    bridge = _bridge(onnx_policy_path=Path('definitely-missing/s2_ff_target_4dof.onnx'))
    with pytest.raises(ValueError, match='solver'):
        bridge.plan_4axis_grasp(DISK_DET, LOOK_POSE, solver='magic')
    with pytest.raises(ValueError, match='solver'):
        bridge.compare_solvers(DISK_DET, LOOK_POSE, solvers=('analytic_ik', 'magic'))


@onnx_available
def test_onnx_plan_and_analytic_plan_both_keep_soft_limits_on_grasp320():
    bridge = _bridge(onnx_policy_path=ACCEPTED_ONNX)
    det320 = {'label': 'red', 'score': 0.93, 'cx': 160.0, 'cy': 120.0}
    analytic = bridge.plan_4axis_grasp(det320, LOOK_POSE, image_size=(320, 240))
    onnx = bridge.plan_4axis_grasp(det320, LOOK_POSE, image_size=(320, 240),
                                   solver='onnx_4dof')
    assert analytic['reachable'] is True and onnx['reachable'] is True
    assert np.allclose(analytic['localization']['base_xyz_mm'],
                       onnx['localization']['base_xyz_mm'], atol=1e-9)
    for plan in (analytic, onnx):
        for step in plan['steps']:
            assert 4 not in step['pwms']
            assert all(900 <= pwm <= 2100 for pwm in step['pwms'].values())


# ---------------------------------------------------------------------------
# Module 2: v2 solver (180 deg vertical priority + axial tip offset, 6-wide target)
# ---------------------------------------------------------------------------
ACCEPTED_ONNX_V2 = resolve_onnx_v2_policy_path(None)
V1_MISSING = Path('definitely-missing/s2_ff_target_4dof.onnx')
# Targets where the STRICT 180 deg vertical wrist is reachable for all three
# accepted tip offsets (-20 / -10 / 0 mm) — the vertical-priority core region.
VERTICAL_TARGETS = (
    (168.0, 0.0, -64.4),
    (175.0, 0.0, -64.4),
    (175.0, 30.0, -49.4),
    (175.0, -30.0, -64.4),
    (182.0, 0.0, -29.4),
)
# Workspace-edge targets where the analytic expert leaves the vertical branch.
EDGE_TARGETS = (
    (205.0, 0.0, -64.4),
    (205.0, 40.0, -29.4),
    (230.0, -40.0, -64.4),
)
OFFICIAL_TIP_OFFSETS_MM = (0.0, -10.0, -20.0)
ACTIVE_JOINT_ORDER = ('base_yaw', 'shoulder_pitch', 'elbow_pitch', 'wrist_pitch')

v2_available = pytest.mark.skipif(
    not ACCEPTED_ONNX_V2.is_file(),
    reason='accepted v2 4-DOF ONNX artifact is not present on this machine')


def _v2_bridge(**kwargs):
    """Bridge with the v1 model deliberately absent so v2 is proven independent."""
    kwargs.setdefault('onnx_policy_path', V1_MISSING)
    return HandEyeGraspBridge(
        servo_calibration_path=kwargs.pop('servo_calibration_path',
                                          Path('nonexistent-servo-calibration.json')),
        **kwargs)


def _fingertip_fk_error_mm(kin, pwms, target_xyz_mm, tip_off_mm, tip_x_bias_mm=0.0):
    """Physical fingertip error: FK tip + axial offset along Z - X bias in base frame."""
    pose = {int(ch): int(pwm) for ch, pwm in pwms.items()}
    pose.setdefault(4, 1500)
    pose.setdefault(5, 1500)
    T = kin.forward_kinematics_mm(pose)
    tip = T[:3, 3] + float(tip_off_mm) * T[:3, 2]
    tip = np.asarray(tip, dtype=np.float64) - np.array(
        [float(tip_x_bias_mm), 0.0, 0.0])
    return float(np.linalg.norm(tip - np.asarray(target_xyz_mm, dtype=np.float64)))


def test_grasp_solver_names_keep_v1_and_add_v2():
    assert GRASP_SOLVERS == ('analytic_ik', 'onnx_4dof', 'onnx_4dof_v2', 'onnx_4dof_v3')
    # The v1 contract must stay untouched by the v2 integration.
    assert DEFAULT_ONNX_POLICY_SHA256 == \
        '5b1d349cd3ac6da7b219059bb086c0d7dbed4a412bec1be3158d2d9f1e252d3d'
    assert DEFAULT_ONNX_V2_POLICY_SHA256 == \
        '231a9535779ce7e2b230f341fd96e03f981e69ed03bc2731d56b40d97e8e603f'
    assert DEFAULT_ONNX_V3_POLICY_SHA256 == \
        '18d4babb22d671d50d37965e688682e0efa770ab96b54637bfe099e88eafa938'
    assert JOINT_LIMIT_DEG == pytest.approx(81.00445524503847)


def test_v2_stage_flag_encoding_matches_the_trained_model_card():
    # model-card stage_flags: grasp=(1,0), hover=(0,1), approach=(0,0), thresholds -55/-15 mm
    assert stage_flags_for_z_mm(-64.4) == (1.0, 0.0)
    assert stage_flags_for_z_mm(-55.0) == (1.0, 0.0)
    assert stage_flags_for_z_mm(-29.4) == (0.0, 1.0)
    assert stage_flags_for_z_mm(-15.0) == (0.0, 1.0)
    assert stage_flags_for_z_mm(20.0) == (0.0, 0.0)
    assert stage_flags_for_stage(0) == (1.0, 0.0)
    assert stage_flags_for_stage(1) == (0.0, 1.0)
    assert stage_flags_for_stage(2) == (0.0, 0.0)
    for bad in (3, -1, 'grasp', True, 1.5):
        with pytest.raises(ValueError, match='stage'):
            stage_flags_for_stage(bad)


@v2_available
def test_v2_solver_loads_pinned_artifact_and_reports_target6_contract():
    solver = Onnx4DofV2PolicySolver(ACCEPTED_ONNX_V2)
    assert solver.available is True
    assert solver.load_error is None
    assert solver.sha256 == DEFAULT_ONNX_V2_POLICY_SHA256
    assert solver.io_contract['input_shape'] == [1, 10]
    assert solver.io_contract['target_shape'] == [1, 6]
    assert solver.io_contract['output_shape'] == [1, 5]
    assert solver.io_contract['target_columns'] == [
        'x_m', 'y_m', 'z_m', 'is_grasp', 'is_hover', 'tip_axial_offset_m']
    assert solver.io_contract['id4_pinned_zero'] is True
    assert solver.io_contract['soft_limits'] == [900, 2100]

    out = solver.solve([175.0, 0.0, -64.4], tip_axial_offset_mm=-10.0)
    assert out['solver'] == 'onnx_4dof_v2'
    assert out['id4_rad'] == 0.0
    assert out['angles_deg'][4] == 0.0
    assert sorted(out['pwms']) == [0, 1, 2, 3]
    assert all(900 <= pwm <= 2100 for pwm in out['pwms'].values())
    assert out['stage_flags'] == [1.0, 0.0]
    assert out['tip_axial_offset_mm'] == -10.0


def test_v2_solver_missing_and_tampered_artifacts_fail_closed(tmp_path):
    missing = Onnx4DofV2PolicySolver(tmp_path / 'absent_v2.onnx')
    assert missing.available is False
    assert missing.load_error
    with pytest.raises(OnnxPolicyError, match='unavailable|not found'):
        missing.solve([175.0, 0.0, -64.4])

    tampered = tmp_path / 's2_ff_target_4dof_v2.onnx'
    tampered.write_bytes(b'not an onnx model')
    solver = Onnx4DofV2PolicySolver(tampered)
    assert solver.available is False
    assert 'SHA256' in (solver.load_error or '')
    with pytest.raises(OnnxPolicyError):
        solver.solve([175.0, 0.0, -64.4])


def test_v2_output_gate_rejects_nan_id4_and_out_of_range_pwm():
    solver = Onnx4DofV2PolicySolver(Path('definitely-missing/s2_ff_target_4dof_v2.onnx'))
    good = np.array([[0.10, 0.20, -0.70, 0.0, 0.0]], dtype=np.float32)
    angles_deg, pwms = solver.validate_output(good)
    assert sorted(pwms) == [0, 1, 2, 3]
    assert angles_deg[4] == 0.0
    assert all(900 <= v <= 2100 for v in pwms.values())

    with pytest.raises(OnnxPolicyError, match='shape'):
        solver.validate_output(np.zeros((1, 4), dtype=np.float32))
    bad = good.copy()
    bad[0, 1] = np.nan
    with pytest.raises(OnnxPolicyError, match='NaN|finite'):
        solver.validate_output(bad)
    id4 = good.copy()
    id4[0, 4] = 0.25
    with pytest.raises(OnnxPolicyError, match='wrist_roll|ID 4'):
        solver.validate_output(id4)
    over = good.copy()
    over[0, 0] = math.radians(120.0)  # 120 deg -> PWM far outside [900, 2100]
    with pytest.raises(OnnxPolicyError, match='soft limits|joint limit'):
        solver.validate_output(over)


@v2_available
def test_v2_input_gate_rejects_envelope_nan_and_bad_stage():
    solver = Onnx4DofV2PolicySolver(ACCEPTED_ONNX_V2)
    # Envelope is METRES in the trained contract: 0.9 m is 900 mm, far outside.
    with pytest.raises(OnnxPolicyError, match='envelope|workspace'):
        solver.solve([900.0, 0.0, -64.4])
    with pytest.raises(OnnxPolicyError, match='finite|envelope|workspace'):
        solver.solve([175.0, 0.0, float('nan')])
    with pytest.raises(OnnxPolicyError, match='tip|envelope'):
        solver.solve([175.0, 0.0, -64.4], tip_axial_offset_mm=-50.0)
    with pytest.raises(OnnxPolicyError, match='proprio'):
        solver.solve([175.0, 0.0, -64.4], proprio_rad=[0.0] * 9)
    bad_proprio = np.zeros(10, dtype=np.float64)
    bad_proprio[2] = np.inf
    with pytest.raises(OnnxPolicyError, match='proprio'):
        solver.solve([175.0, 0.0, -64.4], proprio_rad=bad_proprio)
    with pytest.raises(OnnxPolicyError, match='stage'):
        solver.solve([175.0, 0.0, -64.4], stage=3)


@v2_available
@pytest.mark.parametrize('tip_off_mm', OFFICIAL_TIP_OFFSETS_MM)
def test_v2_matches_180deg_vertical_priority_analytic_ik(tip_off_mm):
    """Every official tip offset must land the physical fingertip within 2.0 mm."""
    solver = Onnx4DofV2PolicySolver(ACCEPTED_ONNX_V2)
    kin = EyeInHandKinematics()
    strict_180_rows = 0
    for target in VERTICAL_TARGETS + EDGE_TARGETS:
        out = solver.solve(list(target), tip_axial_offset_mm=tip_off_mm)
        assert sorted(out['pwms']) == [0, 1, 2, 3]
        assert out['angles_deg'][4] == 0.0 and 4 not in out['pwms']
        err = _fingertip_fk_error_mm(kin, out['pwms'], target,
                                     out['tip_axial_offset_mm'])
        assert err <= 2.0, (target, tip_off_mm, err)

        strict = kin.solve_4axis_ik_pwms(
            list(target), preferred_pitch_deg=180.0, pitch_candidates_deg=[180.0],
            tip_axial_offset_mm=tip_off_mm)
        if not strict['reachable']:
            continue
        strict_180_rows += 1
        assert strict['fk_err_mm'] <= 2.0
        ref = [float(strict['angles_deg'][j]) for j in ACTIVE_JOINT_ORDER]
        # 180 deg vertical priority: the policy stays on the vertical wrist branch.
        pitch = out['angles_deg'][1] + out['angles_deg'][2] + out['angles_deg'][3]
        assert abs(pitch - 180.0) <= 3.0, (target, pitch)
        for i, joint in enumerate(ACTIVE_JOINT_ORDER):
            assert abs(out['angles_deg'][i] - ref[i]) <= 3.0, (target, tip_off_mm, joint)
        # base_yaw is geometrically pinned to atan2(y, x) for both solvers.
        assert abs(out['angles_deg'][0] - math.degrees(math.atan2(target[1], target[0]))) <= 0.5
    assert strict_180_rows >= 3, 'vertical-priority region did not exercise any strict-180 row'


@v2_available
def test_v2_plan_uses_axial_tip_offset_as_model_input_and_keeps_id4_hidden():
    bridge = _v2_bridge(onnx_v2_policy_path=ACCEPTED_ONNX_V2)
    assert bridge.onnx_v2_solver.available is True
    assert bridge.onnx_solver.available is False  # v1 missing on purpose

    desk_z = bridge.kin.desk_z_mm
    grasp_z = desk_z + 15.0
    plan = bridge.plan_4axis_grasp(
        DISK_DET, LOOK_POSE, solver='onnx_4dof_v2', tip_z_offset_mm=-10.0,
        grasp_z_mm=grasp_z)
    assert plan['solver'] == 'onnx_4dof_v2'
    assert plan['requested_solver'] == 'onnx_4dof_v2'
    assert plan['fallback_used'] is False
    assert plan['reachable'] is True
    # v2 consumes the tip offset as a model input: the commanded target is the
    # physical grasp point, not the offset-shifted FK origin.
    assert plan['grasp']['target_xyz_mm'][2] == pytest.approx(grasp_z, abs=0.01)
    assert plan['grasp']['tip_axial_offset_mm'] == -10.0
    assert plan['grasp']['fingertip_compensated'] is True
    assert plan['pre_grasp']['fingertip_compensated'] is True
    # The reported FK error is the physical fingertip error, same metric as the
    # accepted axial-compensated analytic expert.
    assert plan['grasp']['fk_err_mm'] <= 2.0
    assert plan['pre_grasp']['fk_err_mm'] <= 2.0

    analytic = bridge.plan_4axis_grasp(
        DISK_DET, LOOK_POSE, solver='analytic_ik', tip_z_offset_mm=-10.0,
        grasp_z_mm=grasp_z, axial_tip_compensation=True)
    assert analytic['grasp']['target_xyz_mm'][2] == pytest.approx(grasp_z, abs=0.01)

    for row in (plan, analytic):
        assert [s['stage'] for s in row['steps']] == \
            ['pre_grasp', 'descend', 'close_gripper', 'lift']
        for step in row['steps']:
            assert 4 not in step['pwms']
            assert all(900 <= pwm <= 2100 for pwm in step['pwms'].values())


@v2_available
def test_compare_solvers_reports_v2_block_next_to_untouched_v1_block():
    bridge = _v2_bridge(onnx_v2_policy_path=ACCEPTED_ONNX_V2,
                        onnx_policy_path=ACCEPTED_ONNX)
    assert bridge.onnx_solver.available is True
    comparison = bridge.compare_solvers(DISK_DET, LOOK_POSE,
                                        axial_tip_compensation=True,
                                        tip_z_offset_mm=-10.0)
    assert comparison['motion_enabled'] is False
    assert comparison['analytic']['solver'] == 'analytic_ik'
    assert comparison['onnx']['solver'] == 'onnx_4dof'
    assert comparison['onnx_v2']['solver'] == 'onnx_4dof_v2'
    assert comparison['onnx_v2']['available'] is True
    assert comparison['onnx_v2']['reachable'] is True
    assert comparison['onnx_v2']['fallback_used'] is False
    assert comparison['onnx_v2']['tip_axial_offset_mm'] == -10.0
    assert comparison['onnx_v2']['end_effector_error_mm'] <= 2.0
    assert 'onnx_v2' in comparison['summary_text']
    agr = comparison['agreement']
    assert agr['id4_present'] is False
    assert agr['v2_both_reachable'] is True
    assert agr['v2_pwm_by_channel']['0']['v2'] is not None
    for name in ('pwm_delta_max', 'pwm_delta_mean', 'fk_err_delta_mm'):
        assert name in agr  # v1 agreement keys stay untouched
    status = bridge.summary
    assert status['solvers'] == ['analytic_ik', 'onnx_4dof', 'onnx_4dof_v2',
                                 'onnx_4dof_v3']
    assert status['onnx_v2_policy']['available'] is True


def test_plan_with_v2_missing_model_fails_closed_and_falls_back_explicitly():
    bridge = _v2_bridge(
        onnx_v2_policy_path=Path('definitely-missing/s2_ff_target_4dof_v2.onnx'))
    assert bridge.onnx_v2_solver.available is False
    with pytest.raises(OnnxPolicyError):
        bridge.plan_4axis_grasp(DISK_DET, LOOK_POSE, solver='onnx_4dof_v2')
    plan = bridge.plan_4axis_grasp(DISK_DET, LOOK_POSE, solver='onnx_4dof_v2',
                                   allow_fallback=True)
    assert plan['solver'] == 'analytic_ik'
    assert plan['requested_solver'] == 'onnx_4dof_v2'
    assert plan['fallback_used'] is True
    assert 'v2' in plan['fallback_reason'] or 'unavailable' in plan['fallback_reason']
    # The v1 solver keeps its own independent fail-closed behaviour.
    with pytest.raises(OnnxPolicyError):
        bridge.plan_4axis_grasp(DISK_DET, LOOK_POSE, solver='onnx_4dof')


def test_resolve_v2_policy_path_prefers_explicit_then_env_then_local(monkeypatch, tmp_path):
    explicit = tmp_path / 'explicit_v2.onnx'
    assert resolve_onnx_v2_policy_path(explicit) == explicit
    env_path = tmp_path / 'env_v2.onnx'
    monkeypatch.setenv('C26_GRASP_ONNX_V2_PATH', str(env_path))
    assert resolve_onnx_v2_policy_path(None) == env_path
    monkeypatch.delenv('C26_GRASP_ONNX_V2_PATH')
    resolved = resolve_onnx_v2_policy_path(None)
    assert resolved.name == 's2_ff_target_4dof_v2.onnx'
    assert resolved.parent.name == 'arm-4dof-grasp-v2-20261212'


def test_plan_separates_click_top_plane_from_grasp_waist_z():
    bridge = _bridge(onnx_policy_path=Path('definitely-missing/s2_ff_target_4dof.onnx'))
    desk_z = bridge.kin.desk_z_mm
    top_z = desk_z + 30.0
    waist_z = desk_z + 15.0
    plan = bridge.plan_4axis_grasp(
        DISK_DET, LOOK_POSE, plane_z_mm=top_z, grasp_z_mm=waist_z,
        tip_z_offset_mm=4.0, pregrasp_clearance_mm=55.0)
    assert plan['reachable'] is True
    assert abs(plan['localization']['base_xyz_mm'][2] - top_z) < 0.05
    assert abs(plan['grasp_z_mm'] - waist_z) < 0.05
    assert abs(plan['command_z_mm'] - (waist_z + 4.0)) < 0.05
    # Grasp XY comes from top-face projection, grasp Z comes from waist_z + tip_offset.
    assert abs(plan['grasp']['target_xyz_mm'][0] - plan['localization']['base_xyz_mm'][0]) < 0.05
    assert abs(plan['grasp']['target_xyz_mm'][1] - plan['localization']['base_xyz_mm'][1]) < 0.05
    assert abs(plan['grasp']['target_xyz_mm'][2] - (waist_z + 4.0)) < 0.05
    # Pre-grasp stays at least 30 mm above the clicked top face as well.
    assert plan['pre_grasp']['target_xyz_mm'][2] >= top_z + 4.0 + 30.0 - 0.05
    with pytest.raises(ValueError, match='grasp_z_mm'):
        bridge.plan_4axis_grasp(DISK_DET, LOOK_POSE, grasp_z_mm=float('nan'))


# ---------------------------------------------------------------------------
# Module 3: v3 solver (zero-manual-offset tip_x_bias_m, 7-wide target)
# ---------------------------------------------------------------------------
ACCEPTED_ONNX_V3 = resolve_onnx_v3_policy_path(None)
V3_MISSING = Path('definitely-missing/s2_ff_target_4dof_v3.onnx')
V3_OFFICIAL_BIASES_MM = (0.0, 25.0, 35.0)

v3_available = pytest.mark.skipif(
    not ACCEPTED_ONNX_V3.is_file(),
    reason='accepted v3 4-DOF ONNX artifact is not present on this machine')


def _v3_bridge(**kwargs):
    """Bridge with v1/v2 models deliberately absent so v3 is proven independent."""
    kwargs.setdefault('onnx_policy_path', V1_MISSING)
    kwargs.setdefault('onnx_v2_policy_path', Path('definitely-missing/s2_ff_target_4dof_v2.onnx'))
    return HandEyeGraspBridge(
        servo_calibration_path=kwargs.pop('servo_calibration_path',
                                          Path('nonexistent-servo-calibration.json')),
        **kwargs)


def test_v3_stage_flag_encoding_matches_the_trained_model_card():
    # v3 model-card stage_flags: [is_pregrasp, is_grasp], thresholds -55/-15 mm
    assert stage_flags_v3_for_z_mm(-64.4) == (0.0, 1.0)
    assert stage_flags_v3_for_z_mm(-55.0) == (0.0, 1.0)
    assert stage_flags_v3_for_z_mm(-29.4) == (1.0, 0.0)
    assert stage_flags_v3_for_z_mm(-15.0) == (1.0, 0.0)
    assert stage_flags_v3_for_z_mm(20.0) == (0.0, 0.0)
    assert stage_flags_v3_for_stage(0) == (0.0, 1.0)
    assert stage_flags_v3_for_stage(1) == (1.0, 0.0)
    assert stage_flags_v3_for_stage(2) == (0.0, 0.0)
    for bad in (3, -1, 'grasp', True, 1.5):
        with pytest.raises(ValueError, match='stage'):
            stage_flags_v3_for_stage(bad)
    with pytest.raises(ValueError, match='finite'):
        stage_flags_v3_for_z_mm(float('nan'))


@v3_available
def test_v3_solver_loads_pinned_artifact_and_reports_target7_contract():
    solver = Onnx4DofV3PolicySolver(ACCEPTED_ONNX_V3)
    assert solver.available is True
    assert solver.load_error is None
    assert solver.sha256 == DEFAULT_ONNX_V3_POLICY_SHA256
    assert solver.io_contract['schema'] == 'c26-s2-ff-target-4dof-v3'
    assert solver.io_contract['input_shape'] == [1, 10]
    assert solver.io_contract['target_shape'] == [1, 7]
    assert solver.io_contract['output_shape'] == [1, 5]
    assert solver.io_contract['target_columns'] == [
        'x_m', 'y_m', 'z_m', 'is_pregrasp', 'is_grasp',
        'tip_axial_offset_m', 'tip_x_bias_m']
    assert solver.io_contract['target_envelope_m']['tip_x_bias'] == [-0.01, 0.04]
    assert solver.io_contract['id4_pinned_zero'] is True
    assert solver.io_contract['soft_limits'] == [900, 2100]

    out = solver.solve([175.0, 0.0, -64.4], tip_axial_offset_mm=-10.0,
                       tip_x_bias_mm=25.0)
    assert out['solver'] == 'onnx_4dof_v3'
    assert out['id4_rad'] == 0.0
    assert out['angles_deg'][4] == 0.0
    assert sorted(out['pwms']) == [0, 1, 2, 3]
    assert all(900 <= pwm <= 2100 for pwm in out['pwms'].values())
    assert out['stage_flags'] == [0.0, 1.0]
    assert out['tip_axial_offset_mm'] == -10.0
    assert out['tip_x_bias_mm'] == 25.0
    assert out['effective_target_xyz_mm'] == [200.0, 0.0, -64.4]
    assert out['fingertip_compensated'] is True
    assert out['x_bias_compensated'] is True


@v3_available
@pytest.mark.parametrize('bias_mm', V3_OFFICIAL_BIASES_MM)
def test_v3_physical_tip_stays_within_gate_at_all_official_biases(bias_mm):
    solver = Onnx4DofV3PolicySolver(ACCEPTED_ONNX_V3)
    kin = EyeInHandKinematics()
    # The extreme edge target (230, -40, -64.4) is outside the canonical reach at +35 mm.
    targets = VERTICAL_TARGETS if bias_mm == 35.0 else VERTICAL_TARGETS + EDGE_TARGETS
    for target in targets:
        out = solver.solve(list(target), tip_axial_offset_mm=0.0,
                           tip_x_bias_mm=bias_mm)
        assert sorted(out['pwms']) == [0, 1, 2, 3]
        assert out['angles_deg'][4] == 0.0 and 4 not in out['pwms']
        assert out['effective_target_xyz_mm'][0] == pytest.approx(
            target[0] + bias_mm, abs=0.002)
        err = _fingertip_fk_error_mm(
            kin, out['pwms'], target, out['tip_axial_offset_mm'],
            out['tip_x_bias_mm'])
        assert err <= 2.0, (target, bias_mm, err)
        # v3 keeps the vertical-priority wrist branch near phi=180 on the vertical set.
        pitch = out['angles_deg'][1] + out['angles_deg'][2] + out['angles_deg'][3]
        assert 115.0 <= pitch <= 185.0, (target, bias_mm, pitch)


def test_v3_solver_missing_tampered_and_pin_mismatch_fail_closed(tmp_path):
    missing = Onnx4DofV3PolicySolver(tmp_path / 'absent_v3.onnx')
    assert missing.available is False
    assert 'v3' in (missing.load_error or '')
    with pytest.raises(OnnxPolicyError, match='unavailable|not found'):
        missing.solve([175.0, 0.0, -64.4])

    tampered = tmp_path / 's2_ff_target_4dof_v3.onnx'
    tampered.write_bytes(b'not an onnx model')
    bad = Onnx4DofV3PolicySolver(tampered)
    assert bad.available is False
    assert 'SHA256' in (bad.load_error or '')
    with pytest.raises(OnnxPolicyError):
        bad.solve([175.0, 0.0, -64.4])

    if ACCEPTED_ONNX_V3.is_file():
        wrong_pin = Onnx4DofV3PolicySolver(
            ACCEPTED_ONNX_V3, expected_sha256='0' * 64)
        assert wrong_pin.available is False
        assert 'SHA256 mismatch' in (wrong_pin.load_error or '')
        with pytest.raises(OnnxPolicyError, match='unavailable'):
            wrong_pin.solve([175.0, 0.0, -64.4])


def test_v3_output_gate_rejects_nan_id4_and_out_of_range_pwm():
    solver = Onnx4DofV3PolicySolver(V3_MISSING)
    good = np.array([[0.10, 0.20, -0.70, 0.0, 0.0]], dtype=np.float32)
    angles_deg, pwms = solver.validate_output(good)
    assert sorted(pwms) == [0, 1, 2, 3]
    assert angles_deg[4] == 0.0
    assert all(900 <= v <= 2100 for v in pwms.values())

    with pytest.raises(OnnxPolicyError, match='shape'):
        solver.validate_output(np.zeros((1, 7), dtype=np.float32))
    bad = good.copy()
    bad[0, 1] = np.nan
    with pytest.raises(OnnxPolicyError, match='NaN|finite'):
        solver.validate_output(bad)
    id4 = good.copy()
    id4[0, 4] = 0.25
    with pytest.raises(OnnxPolicyError, match='wrist_roll|ID 4'):
        solver.validate_output(id4)
    over = good.copy()
    over[0, 0] = math.radians(120.0)
    with pytest.raises(OnnxPolicyError, match='soft limits|joint limit'):
        solver.validate_output(over)


@v3_available
def test_v3_input_gate_rejects_envelope_nan_bad_bias_and_bad_stage():
    solver = Onnx4DofV3PolicySolver(ACCEPTED_ONNX_V3)
    with pytest.raises(OnnxPolicyError, match='envelope|workspace'):
        solver.solve([900.0, 0.0, -64.4], tip_x_bias_mm=25.0)
    with pytest.raises(OnnxPolicyError, match='finite|envelope|workspace'):
        solver.solve([175.0, 0.0, float('nan')], tip_x_bias_mm=25.0)
    with pytest.raises(OnnxPolicyError, match='tip|envelope'):
        solver.solve([175.0, 0.0, -64.4], tip_axial_offset_mm=-50.0)
    with pytest.raises(OnnxPolicyError, match='tip|bias|envelope'):
        solver.solve([175.0, 0.0, -64.4], tip_x_bias_mm=60.0)
    with pytest.raises(OnnxPolicyError, match='tip|bias|envelope'):
        solver.solve([175.0, 0.0, -64.4], tip_x_bias_mm=-20.0)
    with pytest.raises(OnnxPolicyError, match='finite'):
        solver.solve([175.0, 0.0, -64.4], tip_x_bias_mm='25')
    with pytest.raises(OnnxPolicyError, match='finite'):
        solver.solve([175.0, 0.0, -64.4], tip_x_bias_mm=True)
    with pytest.raises(OnnxPolicyError, match='proprio'):
        solver.solve([175.0, 0.0, -64.4], proprio_rad=[0.0] * 9)
    bad_proprio = np.zeros(10, dtype=np.float64)
    bad_proprio[2] = np.inf
    with pytest.raises(OnnxPolicyError, match='proprio'):
        solver.solve([175.0, 0.0, -64.4], proprio_rad=bad_proprio)
    with pytest.raises(OnnxPolicyError, match='stage'):
        solver.solve([175.0, 0.0, -64.4], stage=3)


@v3_available
def test_v3_bias_plus_25_equals_legacy_manual_delta_x_on_v2():
    """The v3 +25 mm bias must reproduce the manual UI ΔX=+25 command point."""
    v3 = Onnx4DofV3PolicySolver(ACCEPTED_ONNX_V3)
    target = (175.0, 0.0, -64.4)
    out_v3 = v3.solve(list(target), tip_axial_offset_mm=0.0, tip_x_bias_mm=25.0)
    assert out_v3['effective_target_xyz_mm'] == [200.0, 0.0, -64.4]
    if ACCEPTED_ONNX_V2.is_file():
        v2 = Onnx4DofV2PolicySolver(ACCEPTED_ONNX_V2)
        out_v2 = v2.solve([200.0, 0.0, -64.4], tip_axial_offset_mm=0.0)
        kin = EyeInHandKinematics()
        err_v3 = _fingertip_fk_error_mm(kin, out_v3['pwms'], target, 0.0, 25.0)
        err_v2 = _fingertip_fk_error_mm(
            kin, out_v2['pwms'], [200.0, 0.0, -64.4], 0.0, 0.0)
        assert err_v3 <= 2.0 and err_v2 <= 2.0
        # Both policies target the same nominal FK point (manual +25 == bias +25).
        assert out_v3['angles_deg'][0] == pytest.approx(
            out_v2['angles_deg'][0], abs=1.5)
        assert max(abs(int(out_v3['pwms'][ch]) - int(out_v2['pwms'][ch]))
                   for ch in range(4)) <= 80


def test_tip_x_bias_resolution_defaults_persisted_absent_and_configurable(tmp_path):
    assert DEFAULT_TIP_X_BIAS_MM == 25.0
    absent = HandEyeGraspBridge(servo_calibration_path=tmp_path / 'absent.json',
                                onnx_policy_path=V1_MISSING,
                                onnx_v2_policy_path=V1_MISSING,
                                onnx_v3_policy_path=V3_MISSING)
    assert absent.tip_x_bias_mm == 0.0
    assert absent.tip_x_bias_source == 'absent_default'
    assert absent.summary['tip_x_bias_mm'] == 0.0
    assert absent.summary['tip_x_bias_source'] == 'absent_default'

    # Persisted gripper block without explicit key -> real bench default 25.0 mm.
    persisted = tmp_path / 'persisted.json'
    persisted.write_text(json.dumps(_servo_calibration_payload({
        'schema': GRIPPER_CALIB_SCHEMA, 'open_pwm': 1250, 'close_pwm': 1750,
        'tip_z_offset_mm': 0.0})), encoding='utf-8')
    default_persisted = HandEyeGraspBridge(
        servo_calibration_path=persisted, onnx_policy_path=V1_MISSING,
        onnx_v2_policy_path=V1_MISSING, onnx_v3_policy_path=V3_MISSING)
    assert default_persisted.tip_x_bias_mm == 25.0
    assert default_persisted.tip_x_bias_source == 'persisted_default'

    # Explicit config key wins over the default.
    configured = tmp_path / 'configured.json'
    configured.write_text(json.dumps(_servo_calibration_payload({
        'schema': GRIPPER_CALIB_SCHEMA, 'open_pwm': 1250, 'close_pwm': 1750,
        'tip_z_offset_mm': 0.0, 'tip_x_bias_mm': 18.5})), encoding='utf-8')
    cfg_bridge = HandEyeGraspBridge(
        servo_calibration_path=configured, onnx_policy_path=V1_MISSING,
        onnx_v2_policy_path=V1_MISSING, onnx_v3_policy_path=V3_MISSING)
    assert cfg_bridge.tip_x_bias_mm == 18.5
    assert cfg_bridge.tip_x_bias_source == 'servo_calibration'

    # Constructor kwarg wins over the config file.
    kw_bridge = HandEyeGraspBridge(
        servo_calibration_path=configured, onnx_policy_path=V1_MISSING,
        onnx_v2_policy_path=V1_MISSING, onnx_v3_policy_path=V3_MISSING,
        tip_x_bias_mm=7.0)
    assert kw_bridge.tip_x_bias_mm == 7.0
    assert kw_bridge.tip_x_bias_source == 'kwarg'

    # Invalid config / kwarg values fail closed.
    corrupt_bias = tmp_path / 'bad_bias.json'
    corrupt_bias.write_text(json.dumps(_servo_calibration_payload({
        'schema': GRIPPER_CALIB_SCHEMA, 'open_pwm': 1250, 'close_pwm': 1750,
        'tip_z_offset_mm': 0.0, 'tip_x_bias_mm': 60.0})), encoding='utf-8')
    with pytest.raises(ValueError, match='tip_x_bias_mm'):
        HandEyeGraspBridge(servo_calibration_path=corrupt_bias,
                           onnx_policy_path=V1_MISSING,
                           onnx_v2_policy_path=V1_MISSING,
                           onnx_v3_policy_path=V3_MISSING)
    for bad in (True, float('nan'), '25', 60.0, -20.0):
        with pytest.raises(ValueError, match='tip_x_bias_mm'):
            HandEyeGraspBridge(servo_calibration_path=tmp_path / 'absent.json',
                               onnx_policy_path=V1_MISSING,
                               onnx_v2_policy_path=V1_MISSING,
                               onnx_v3_policy_path=V3_MISSING,
                               tip_x_bias_mm=bad)


@v3_available
def test_v3_plan_uses_tip_x_bias_zero_manual_offset_and_keeps_id4_hidden(tmp_path):
    persisted = tmp_path / 'servo.json'
    persisted.write_text(json.dumps(_servo_calibration_payload({
        'schema': GRIPPER_CALIB_SCHEMA, 'open_pwm': 1250, 'close_pwm': 1750,
        'tip_z_offset_mm': 0.0})), encoding='utf-8')
    bridge = _v3_bridge(onnx_v3_policy_path=ACCEPTED_ONNX_V3,
                        servo_calibration_path=persisted)
    assert bridge.onnx_v3_solver.available is True
    assert bridge.onnx_v3_solver.sha256 == DEFAULT_ONNX_V3_POLICY_SHA256
    assert bridge.onnx_v2_solver.available is False
    assert bridge.onnx_solver.available is False
    assert bridge.tip_x_bias_mm == 25.0  # persisted default

    desk_z = bridge.kin.desk_z_mm
    grasp_z = desk_z + 15.0
    plan = bridge.plan_4axis_grasp(
        DISK_DET, LOOK_POSE, solver='onnx_4dof_v3', tip_z_offset_mm=-10.0,
        grasp_z_mm=grasp_z)
    assert plan['solver'] == 'onnx_4dof_v3'
    assert plan['requested_solver'] == 'onnx_4dof_v3'
    assert plan['fallback_used'] is False
    assert plan['reachable'] is True
    assert plan['tip_x_bias_mm'] == 25.0
    assert plan['tip_x_bias_source'] == 'persisted_default'
    assert plan['x_bias_compensated'] is True
    # v3 consumes axial offset + X bias as model inputs: the commanded target stays the
    # physical grasp point itself.
    assert plan['grasp']['target_xyz_mm'][2] == pytest.approx(grasp_z, abs=0.01)
    assert plan['grasp']['tip_axial_offset_mm'] == -10.0
    assert plan['grasp']['tip_x_bias_mm'] == 25.0
    assert plan['grasp']['x_bias_compensated'] is True
    assert plan['grasp']['fingertip_compensated'] is True
    assert plan['pre_grasp']['x_bias_compensated'] is True
    assert plan['grasp']['fk_err_mm'] <= 2.0
    assert plan['pre_grasp']['fk_err_mm'] <= 2.0

    # Zero-bias plan commands a different X point; both are valid physical plans.
    plan0 = bridge.plan_4axis_grasp(
        DISK_DET, LOOK_POSE, solver='onnx_4dof_v3', tip_z_offset_mm=-10.0,
        grasp_z_mm=grasp_z, tip_x_bias_mm=0.0)
    assert plan0['reachable'] is True and plan0['tip_x_bias_mm'] == 0.0
    assert plan0['grasp']['fk_err_mm'] <= 2.0
    assert plan0['grasp']['pwms'] != plan['grasp']['pwms']
    assert plan0['grasp']['target_xyz_mm'][:2] == plan['grasp']['target_xyz_mm'][:2]

    # Per-call kwarg override works and is reported.
    plan35 = bridge.plan_4axis_grasp(
        DISK_DET, LOOK_POSE, solver='onnx_4dof_v3', tip_z_offset_mm=-10.0,
        grasp_z_mm=grasp_z, tip_x_bias_mm=35.0)
    assert plan35['tip_x_bias_mm'] == 35.0
    assert plan35['tip_x_bias_source'] == 'kwarg'
    assert plan35['reachable'] is True
    assert plan35['grasp']['fk_err_mm'] <= 2.0

    for row in (plan, plan0, plan35):
        assert [s['stage'] for s in row['steps']] == \
            ['pre_grasp', 'descend', 'close_gripper', 'lift']
        for step in row['steps']:
            assert 4 not in step['pwms']
            assert all(900 <= pwm <= 2100 for pwm in step['pwms'].values())


def test_v3_missing_model_fails_closed_and_falls_back_explicitly():
    bridge = _v3_bridge(onnx_v3_policy_path=V3_MISSING)
    assert bridge.onnx_v3_solver.available is False
    with pytest.raises(OnnxPolicyError):
        bridge.plan_4axis_grasp(DISK_DET, LOOK_POSE, solver='onnx_4dof_v3')
    plan = bridge.plan_4axis_grasp(DISK_DET, LOOK_POSE, solver='onnx_4dof_v3',
                                   allow_fallback=True)
    assert plan['solver'] == 'analytic_ik'
    assert plan['requested_solver'] == 'onnx_4dof_v3'
    assert plan['fallback_used'] is True
    assert 'v3' in plan['fallback_reason'] or 'unavailable' in plan['fallback_reason']
    assert plan['reachable'] is True
    assert plan['x_bias_compensated'] is False
    for step in plan['steps']:
        assert 4 not in step['pwms']


def test_resolve_v3_policy_path_prefers_explicit_then_env_then_local(monkeypatch, tmp_path):
    explicit = tmp_path / 'explicit_v3.onnx'
    assert resolve_onnx_v3_policy_path(explicit) == explicit
    env_path = tmp_path / 'env_v3.onnx'
    monkeypatch.setenv('C26_GRASP_ONNX_V3_PATH', str(env_path))
    assert resolve_onnx_v3_policy_path(None) == env_path
    monkeypatch.delenv('C26_GRASP_ONNX_V3_PATH')
    resolved = resolve_onnx_v3_policy_path(None)
    assert resolved.name == 's2_ff_target_4dof_v3.onnx'
    assert resolved.parent.name == 'arm-4dof-grasp-v3-20261218'


@v3_available
def test_compare_solvers_reports_v3_block_next_to_untouched_v1_v2_blocks():
    bridge = _v3_bridge(onnx_v3_policy_path=ACCEPTED_ONNX_V3,
                        onnx_v2_policy_path=ACCEPTED_ONNX_V2,
                        onnx_policy_path=ACCEPTED_ONNX)
    assert bridge.onnx_v3_solver.available is True
    comparison = bridge.compare_solvers(
        DISK_DET, LOOK_POSE, axial_tip_compensation=True, tip_z_offset_mm=-10.0,
        tip_x_bias_mm=25.0)
    assert comparison['motion_enabled'] is False
    assert comparison['analytic']['solver'] == 'analytic_ik'
    assert comparison['onnx']['solver'] == 'onnx_4dof'
    assert comparison['onnx_v2']['solver'] == 'onnx_4dof_v2'
    assert comparison['onnx_v3']['solver'] == 'onnx_4dof_v3'
    assert comparison['onnx_v3']['available'] is True
    assert comparison['onnx_v3']['reachable'] is True
    assert comparison['onnx_v3']['fallback_used'] is False
    assert comparison['onnx_v3']['tip_x_bias_mm'] == 25.0
    assert comparison['onnx_v3']['x_bias_compensated'] is True
    assert comparison['onnx_v3']['end_effector_error_mm'] <= 2.0
    assert comparison['tip_x_bias_mm'] == 25.0
    assert 'onnx_v3' in comparison['summary_text']
    agr = comparison['agreement']
    assert agr['id4_present'] is False
    assert agr['v3_both_reachable'] is True
    assert agr['v3_pwm_by_channel']['0']['v3'] is not None
    for name in ('pwm_delta_max', 'pwm_delta_mean', 'fk_err_delta_mm',
                 'v2_pwm_delta_max', 'v3_pwm_delta_max', 'v3_fk_err_delta_mm'):
        assert name in agr
    status = bridge.summary
    assert status['solvers'] == ['analytic_ik', 'onnx_4dof', 'onnx_4dof_v2',
                                 'onnx_4dof_v3']
    assert status['onnx_v3_policy']['available'] is True
    assert status['onnx_v3_policy']['expected_sha256'] == DEFAULT_ONNX_V3_POLICY_SHA256
