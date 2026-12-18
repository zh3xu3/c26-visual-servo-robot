"""Unit tests for 640x480 intrinsics, hand-eye 2-3 mm gate, 5-axis limits, and grasp states."""
import json

import numpy as np
import pytest

from calibration import arm_hand_eye_tool as tool


def test_real_640_intrinsics_contract_loads_cleanly():
    intr = tool.load_intrinsics_640()
    assert intr['image_size'] == (640, 480)
    assert intr['rotation_degrees'] == 180
    assert intr['rms_px'] < 0.6
    assert intr['K'].shape == (3, 3)


def test_rigid_cam_to_base_passes_under_2mm_and_rejects_over_3mm():
    rng = np.random.default_rng(2026)
    angle = np.deg2rad(35.0)
    R_true = np.array([
        [np.cos(angle), -np.sin(angle), 0.0],
        [np.sin(angle), np.cos(angle), 0.0],
        [0.0, 0.0, 1.0],
    ])
    t_true = np.array([140.0, -25.0, 95.0])
    cam_train = rng.uniform(-100, 100, size=(12, 3))
    base_train = (R_true @ cam_train.T).T + t_true
    T = tool.solve_rigid_transform_mm(cam_train, base_train)

    cam_hold = rng.uniform(-100, 100, size=(10, 3))
    base_hold_good = (R_true @ cam_hold.T).T + t_true + rng.normal(0, 0.5, size=(10, 3))
    ok = tool.evaluate_base_frame_accuracy(T, cam_hold, base_hold_good)
    assert ok['passed'] is True
    assert ok['median_err_mm'] <= 2.0 and ok['max_err_mm'] <= 3.0

    # Inject a 5 mm calibration drift -> must fail closed!
    base_hold_bad = base_hold_good.copy()
    base_hold_bad[0] += np.array([5.0, 0.0, 0.0])
    bad = tool.evaluate_base_frame_accuracy(T, cam_hold, base_hold_bad)
    assert bad['passed'] is False
    assert bad['max_err_mm'] > 3.0


def test_5axis_servo_calibration_validator_and_grasp_outcome_classifier():
    good = {
        'installation_id': 'c26-arm-20261126',
        'joints': {
            'base': {'channel': 0, 'sign': 1, 'zero_pwm': 1500, 'min_pwm': 900, 'max_pwm': 2100, 'ticks_per_rad': 636.6},
            'shoulder': {'channel': 1, 'sign': -1, 'zero_pwm': 1500, 'min_pwm': 1000, 'max_pwm': 2000, 'ticks_per_rad': 636.6},
            'elbow': {'channel': 2, 'sign': 1, 'zero_pwm': 1500, 'min_pwm': 1000, 'max_pwm': 2000, 'ticks_per_rad': 636.6},
            'wrist_pitch': {'channel': 3, 'sign': 1, 'zero_pwm': 1500, 'min_pwm': 950, 'max_pwm': 2050, 'ticks_per_rad': 636.6},
            'wrist_roll': {'channel': 4, 'sign': 1, 'zero_pwm': 1500, 'min_pwm': 800, 'max_pwm': 2200, 'ticks_per_rad': 636.6},
            'gripper': {'channel': 5, 'sign': 1, 'zero_pwm': 1500, 'min_pwm': 1100, 'max_pwm': 1900},
        },
    }
    assert tool.validate_servo_calibration(good)['valid'] is True

    bad = dict(good, joints=dict(good['joints'], elbow=dict(good['joints']['elbow'], channel=1)))
    res = tool.validate_servo_calibration(bad)
    assert res['valid'] is False and any('duplicate' in i for i in res['issues'])

    # Grasp / empty / drop / release states
    assert tool.classify_grasp_outcome(commanded_close=True, gripper_width_mm=29.5, load_current_ma=210.0) == {
        'state': 'grasped', 'grasp_verified': True}
    assert tool.classify_grasp_outcome(commanded_close=True, gripper_width_mm=10.0, load_current_ma=90.0) == {
        'state': 'empty_grasp', 'grasp_verified': False}
    assert tool.classify_grasp_outcome(commanded_close=True, gripper_width_mm=10.0, load_current_ma=90.0, prev_grasped=True) == {
        'state': 'cube_dropped', 'grasp_verified': False}
    assert tool.classify_grasp_outcome(commanded_close=False, gripper_width_mm=42.0) == {
        'state': 'released', 'grasp_verified': False}
    assert tool.classify_grasp_outcome(commanded_close=True, gripper_width_mm=float('nan')) == {
        'state': 'unknown_feedback', 'grasp_verified': False}


def _servo_cfg_with_gripper_channel(open_pwm=1250, close_pwm=1750):
    return {
        'schema': 'c26-arm-servo-calib-v1',
        'verified_by_operator': True,
        'channels': {
            '5': {'channel': 5, 'joint': 'gripper', 'enabled': True, 'zero_pwm': 1500,
                  'current_pwm': 1500, 'sign': 1, 'us_per_deg': 7.407,
                  'min_pwm': 900, 'max_pwm': 2100},
        },
    }


def test_gripper_calibration_defaults_validate_and_persist_contract(tmp_path):
    """Gripper open/close PWM + tip Z offset: defaults, validation, and file loading."""
    defaults = tool.default_gripper_calibration()
    assert defaults['schema'] == tool.GRIPPER_CALIB_SCHEMA
    assert defaults['open_pwm'] == tool.DEFAULT_GRIPPER_OPEN_PWM == 1250
    assert defaults['close_pwm'] == tool.DEFAULT_GRIPPER_CLOSE_PWM == 1750
    assert defaults['tip_z_offset_mm'] == tool.DEFAULT_TIP_Z_OFFSET_MM == 0.0
    assert tool.validate_gripper_calibration(defaults)['valid'] is True

    # Persisted servo_calibration.json with a gripper block round-trips exactly.
    calib_path = tmp_path / 'servo_calibration.json'
    payload = _servo_cfg_with_gripper_channel()
    payload['gripper'] = {'schema': tool.GRIPPER_CALIB_SCHEMA,
                          'open_pwm': 1300, 'close_pwm': 1700, 'tip_z_offset_mm': 12.5}
    calib_path.write_text(json.dumps(payload), encoding='utf-8')
    loaded = tool.load_gripper_calibration(calib_path)
    assert loaded['open_pwm'] == 1300
    assert loaded['close_pwm'] == 1700
    assert loaded['tip_z_offset_mm'] == 12.5

    # Missing file / missing block -> documented defaults (never a fabricated calibration).
    missing = tool.load_gripper_calibration(tmp_path / 'absent.json')
    assert missing['open_pwm'] == 1250 and missing['close_pwm'] == 1750
    legacy = tmp_path / 'legacy.json'
    legacy.write_text(json.dumps(_servo_cfg_with_gripper_channel()), encoding='utf-8')
    assert tool.load_gripper_calibration(legacy)['tip_z_offset_mm'] == 0.0

    # Invalid values fail closed with an explicit reason.
    for bad, match in (
        ({'open_pwm': 850, 'close_pwm': 1750, 'tip_z_offset_mm': 0.0}, 'open_pwm'),
        ({'open_pwm': 1250, 'close_pwm': 2200, 'tip_z_offset_mm': 0.0}, 'close_pwm'),
        ({'open_pwm': 1500, 'close_pwm': 1500, 'tip_z_offset_mm': 0.0}, 'differ'),
        ({'open_pwm': 1250, 'close_pwm': 1750, 'tip_z_offset_mm': 250.0}, 'tip_z_offset_mm'),
        ({'open_pwm': 1250.5, 'close_pwm': 1750, 'tip_z_offset_mm': 0.0}, 'open_pwm'),
    ):
        with pytest.raises(ValueError, match=match):
            tool.validate_gripper_calibration(dict({'schema': tool.GRIPPER_CALIB_SCHEMA}, **bad))
    bad_path = tmp_path / 'bad.json'
    bad_payload = _servo_cfg_with_gripper_channel()
    bad_payload['gripper'] = {'schema': tool.GRIPPER_CALIB_SCHEMA,
                              'open_pwm': 1000, 'close_pwm': 5000, 'tip_z_offset_mm': 0.0}
    bad_path.write_text(json.dumps(bad_payload), encoding='utf-8')
    with pytest.raises(ValueError, match='close_pwm'):
        tool.load_gripper_calibration(bad_path)
