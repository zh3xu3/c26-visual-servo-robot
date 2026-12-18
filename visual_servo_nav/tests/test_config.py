"""Fail-closed configuration contract for the visual servo module."""
import json
from pathlib import Path

import pytest


def api():
    import importlib
    return importlib.import_module('visual_servo_nav.config')


def write(tmp_path, payload):
    path = tmp_path / 'visual_servo_config.json'
    path.write_text(json.dumps(payload), encoding='utf-8')
    return path


def base(**overrides):
    """A structurally valid calibration payload; overrides mutate one leaf."""
    payload = {
        'schema': 'c26-visual-servo-config-v1',
        'calibrated': False,
        'rotation_degrees': 180,
        'arm_cruise_pwm': {'0': 1500, '1': 1500, '2': 1500, '3': 1500, '4': 1500, '5': 1500},
        'target': {'cx_target': 160, 'y_bottom_target': 200, 'y_near_thresh': 150},
        'gains': {'kp_w': 0.004, 'kp_x': 0.003, 'kp_y': 0.003, 'kp_x_slow': 0.002},
        'limits': {'max_vx': 0.12, 'max_vy': 0.08, 'max_omega': 0.25,
                   'max_vx_slow': 0.06, 'tol_x': 12, 'tol_y': 8,
                   'arrived_confirm_frames': 5},
        'safety': {'target_loss_timeout_s': 0.3, 'frame_max_age_s': 0.75,
                   'task_timeout_s': 30, 'max_jump_px': 60, 'min_lidar_m': 0.15},
        'signs': {'vx': 1, 'vy': 1, 'omega': 1},
    }
    for dotted, value in overrides.items():
        node = payload
        parts = dotted.split('.')
        for part in parts[:-1]:
            node = node[part]
        node[parts[-1]] = value
    return payload


def test_valid_config_exposes_calibrated_defaults(tmp_path):
    config = api().load_config(write(tmp_path, base()))
    assert config.calibrated is False
    assert config.rotation_degrees == 180
    assert config.cx_target == 160
    assert config.max_vx == pytest.approx(.12)
    assert config.arrived_confirm_frames == 5
    assert config.arm_cruise_pwm == {0: 1500, 1: 1500, 2: 1500, 3: 1500, 4: 1500, 5: 1500}
    assert (config.vx_sign, config.vy_sign, config.omega_sign) == (1, 1, 1)


def test_calibrated_flag_round_trips(tmp_path):
    config = api().load_config(write(tmp_path, base(calibrated=True)))
    assert config.calibrated is True


@pytest.mark.parametrize('field,value', [
    ('limits.max_vx', .151), ('limits.max_vx', 0.), ('limits.max_vx', -.1),
    ('limits.max_vy', .101), ('limits.max_omega', .301),
    ('limits.max_vx_slow', .5),
    ('limits.max_vx', float('nan')), ('limits.max_vx', float('inf')),
    ('limits.max_vx', True), ('limits.max_vy', False),
    ('limits.arrived_confirm_frames', 0), ('limits.arrived_confirm_frames', 1.5),
    ('limits.tol_x', -1), ('limits.tol_y', -1),
])
def test_unsafe_limits_are_refused(tmp_path, field, value):
    with pytest.raises(ValueError):
        api().load_config(write(tmp_path, base(**{field: value})))


@pytest.mark.parametrize('value', [0, 2, -2, .5, '1', True, None])
def test_only_unit_signs_are_accepted(tmp_path, value):
    with pytest.raises(ValueError):
        api().load_config(write(tmp_path, base(**{'signs.vx': value})))


def test_both_unit_signs_are_accepted(tmp_path):
    for sign in (1, -1):
        config = api().load_config(write(tmp_path, base(**{'signs.vx': sign})))
        assert config.vx_sign == sign


@pytest.mark.parametrize('value', [90, 360, -180, 180.0, '180', True])
def test_rotation_must_be_declared_whole_180_or_zero(tmp_path, value):
    with pytest.raises(ValueError):
        api().load_config(write(tmp_path, base(rotation_degrees=value)))


def test_zero_rotation_is_accepted_for_a_non_inverted_camera(tmp_path):
    config = api().load_config(write(tmp_path, base(rotation_degrees=0)))
    assert config.rotation_degrees == 0


def test_unknown_schema_and_unknown_keys_are_refused(tmp_path):
    with pytest.raises(ValueError):
        api().load_config(write(tmp_path, base(schema='c26-visual-servo-config-v2')))
    payload = base()
    payload['surprise'] = 1
    with pytest.raises(ValueError):
        api().load_config(write(tmp_path, payload))


def test_missing_or_malformed_file_is_refused(tmp_path):
    with pytest.raises(ValueError):
        api().load_config(tmp_path / 'absent.json')
    path = tmp_path / 'visual_servo_config.json'
    path.write_text('{not json', encoding='utf-8')
    with pytest.raises(ValueError):
        api().load_config(path)


@pytest.mark.parametrize('value', [{'0': 1500}, {'6': 1500}, {'0': 400},
                                   {'0': 2600}, {'0': True}, {'0': '1500'}])
def test_arm_cruise_pwm_must_cover_six_channels_within_servo_range(tmp_path, value):
    with pytest.raises(ValueError):
        api().load_config(write(tmp_path, base(**{'arm_cruise_pwm': value})))


def test_target_geometry_must_sit_inside_the_frame(tmp_path):
    with pytest.raises(ValueError):
        api().load_config(write(tmp_path, base(**{'target.cx_target': 400})))
    with pytest.raises(ValueError):
        api().load_config(write(tmp_path, base(**{'target.y_bottom_target': 300})))
    with pytest.raises(ValueError):
        api().load_config(write(tmp_path, base(**{'target.y_near_thresh': 0})))


def test_config_serialises_back_to_the_same_geometry(tmp_path):
    config = api().load_config(write(tmp_path, base()))
    dumped = config.as_dict()
    assert dumped['target']['y_bottom_target'] == 200
    assert dumped['schema'] == 'c26-visual-servo-config-v1'
    assert json.loads(json.dumps(dumped)) == dumped


def test_shipped_template_is_uncalibrated_and_within_limits():
    template = Path(__file__).resolve().parents[2] / 'visual_servo_config.json'
    assert template.is_file(), 'default template must ship next to the repo root'
    config = api().load_config(template)
    assert config.calibrated is False
    assert config.max_vx <= .12 and config.max_vy <= .08 and config.max_omega <= .25
