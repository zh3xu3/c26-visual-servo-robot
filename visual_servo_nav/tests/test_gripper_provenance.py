"""Gripper provenance must be explicit, never a silent default."""
import json

from visual_servo_nav.hand_eye_bridge import HandEyeGraspBridge, gripper_provenance

import pytest

LOOK_POSE = {0: 1559, 1: 1189, 2: 1870, 3: 922, 4: 1500}


def _detection(cx=320.0, cy=240.0):
    return {'color': 'red', 'label': 'red', 'score': 0.9,
            'cx': cx, 'cy': cy, 'box_xywh': [cx - 20, cy - 20, 40, 40]}


def _write(path, payload):
    path.write_text(json.dumps(payload), encoding='utf-8')
    return path


def test_provenance_reports_a_missing_file_as_default_fallback(tmp_path):
    calibrated, source = gripper_provenance(tmp_path / 'absent.json')
    assert calibrated is False
    assert source == 'default_fallback'


def test_provenance_reports_a_persisted_block_as_calibrated(tmp_path):
    path = _write(tmp_path / 'servo.json', {
        'schema': 'c26-arm-servo-calib-v1',
        'channels': {'0': {'enabled': True, 'min_pwm': 900, 'max_pwm': 2100}},
        'gripper': {'schema': 'c26-gripper-calib-v1', 'open_pwm': 1200,
                    'close_pwm': 1800, 'tip_z_offset_mm': 12.5},
    })
    calibrated, source = gripper_provenance(path)
    assert calibrated is True
    assert source == 'calibrated'


def test_provenance_reports_a_legacy_file_without_the_block_as_default(tmp_path):
    path = _write(tmp_path / 'servo.json', {
        'schema': 'c26-arm-servo-calib-v1',
        'channels': {'0': {'enabled': True, 'min_pwm': 900, 'max_pwm': 2100}},
    })
    calibrated, source = gripper_provenance(path)
    assert calibrated is False
    assert source == 'default_fallback'


def test_bridge_summary_exposes_the_gripper_provenance(tmp_path):
    bridge = HandEyeGraspBridge(servo_calibration_path=tmp_path / 'absent.json')
    assert bridge.gripper_calibrated is False
    assert bridge.gripper_source == 'default_fallback'
    assert bridge.summary['gripper_calibrated'] is False
    assert bridge.summary['gripper_source'] == 'default_fallback'


def test_bridge_marks_a_persisted_gripper_block_as_calibrated(tmp_path):
    path = _write(tmp_path / 'servo.json', {
        'channels': {'0': {'enabled': True, 'min_pwm': 900, 'max_pwm': 2100}},
        'gripper': {'schema': 'c26-gripper-calib-v1', 'open_pwm': 1280,
                    'close_pwm': 1720, 'tip_z_offset_mm': 8.0},
    })
    bridge = HandEyeGraspBridge(servo_calibration_path=path)
    assert bridge.gripper_calibrated is True
    assert bridge.gripper_source == 'calibrated'
    assert bridge.summary['gripper_source'] == 'calibrated'


def test_plan_4axis_grasp_carries_the_provenance(tmp_path):
    bridge = HandEyeGraspBridge(servo_calibration_path=tmp_path / 'absent.json')
    plan = bridge.plan_4axis_grasp(_detection(), dict(LOOK_POSE))
    assert plan['gripper_calibrated'] is False
    assert plan['gripper_source'] == 'default_fallback'


def test_compare_solvers_carries_the_provenance(tmp_path):
    bridge = HandEyeGraspBridge(servo_calibration_path=tmp_path / 'absent.json')
    result = bridge.compare_solvers(_detection(), dict(LOOK_POSE))
    assert result['gripper_calibrated'] is False
    assert result['gripper_source'] == 'default_fallback'
