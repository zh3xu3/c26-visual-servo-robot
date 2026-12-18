import copy
import importlib
import importlib.util
import json

import pytest


def api():
    assert importlib.util.find_spec('visual_alignment.profile'), 'field profile validator missing'
    return importlib.import_module('visual_alignment.profile')


def fixture_profile():
    return {
        'schema': 'c26-alignment-profile-v1', 'data_kind': 'synthetic_engineering_fixture',
        'hardware': {'motion_channels': [10, 11, 12, 13, 14], 'gripper_channel': 15,
                     'limits_us': [[1000, 2000]] * 5, 'initial_commands_us': [1500] * 5,
                     'directions': [1] * 5, 'verified_by': 'synthetic fixture'},
        'camera': {'image_size': [320, 240], 'matrix': [[260, 0, 160], [0, 260, 120], [0, 0, 1]],
                   'distortion': [0] * 5, 'installation_verified': True},
        'target': {'dimensions_mm': [40, 30, 20], 'gripper_open_mm': 50, 'finger_length_mm': 30,
                   'corner_convention': 'fixture-only'},
        'reference': {'translation_m': [0, 0, 0.2], 'rotation_matrix': [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                      'sample_count': 5, 'verified': True},
        'response': {'matrix': [[1 if r == c else 0 for c in range(5)] for r in range(5)],
                     'error_scales': [0.003, 0.003, 0.005, 0.08, 0.08],
                     'source_sha256': 'a' * 64, 'verified': True},
        'evidence': {name: False for name in ('perception_passed', 'rgb_simulation_passed',
                    'pi_replay_passed', 'firmware_stop_passed', 'field_alignment_passed')},
    }


def test_empty_template_never_supplies_default_motion_values():
    template = api().blank_profile()
    report = api().validate_profile(template)
    assert template['hardware']['motion_channels'] is None
    assert template['hardware']['initial_commands_us'] is None
    assert report['status'] == 'blocked' and report['errors']
    assert report['hardware_enabled'] is False


def test_valid_synthetic_profile_remains_fixture_only():
    report = api().validate_profile(fixture_profile())
    assert report['errors'] == []
    assert report['status'] == 'synthetic_fixture_only'
    assert report['hardware_enabled'] is False
    assert report['missing_evidence']


@pytest.mark.parametrize('change,error', [
    (lambda p: p['hardware'].update(gripper_channel=10), 'hardware'),
    (lambda p: p['hardware'].update(initial_commands_us=[1500, 1500, 1500, 1500, 3000]), 'hardware'),
    (lambda p: p['hardware'].update(directions=[True] * 5), 'hardware'),
    (lambda p: p['camera'].update(image_size=[640, 480]), 'camera'),
    (lambda p: p['camera'].update(installation_verified=False), 'camera'),
    (lambda p: p['target'].update(gripper_open_mm=30), 'target'),
    (lambda p: p['reference'].update(sample_count=4), 'reference'),
    (lambda p: p['reference'].update(rotation_matrix=[[1] * 3] * 3), 'reference'),
    (lambda p: p['response'].update(matrix=[[0] * 5] * 5), 'response'),
    (lambda p: p['response'].update(source_sha256='unknown'), 'response'),
    (lambda p: p['evidence'].update(perception_passed='yes'), 'evidence'),
    (lambda p: p.update(data_kind='real'), 'data_kind'),
])
def test_unsafe_or_unknown_field_values_are_blocked(change, error):
    profile = copy.deepcopy(fixture_profile())
    change(profile)
    report = api().validate_profile(profile)
    assert report['status'] == 'blocked'
    assert any(item.startswith(error + ':') for item in report['errors'])


def test_real_declarations_do_not_grant_hardware_enable():
    profile = fixture_profile()
    profile['data_kind'] = 'real_hardware'
    profile['evidence'] = dict.fromkeys(profile['evidence'], True)
    report = api().validate_profile(profile)
    assert report['status'] == 'ready_for_offline_replay'
    assert report['hardware_enabled'] is False
    assert report['claim_scope'] == 'operator declarations; no independent hardware acceptance'


def test_json_loader_rejects_duplicates_and_nonfinite_numbers(tmp_path):
    path = tmp_path / 'profile.json'
    for text in ('{"schema":1,"schema":2}', '{"x":NaN}'):
        path.write_text(text)
        with pytest.raises(ValueError):
            api().load_profile(path)


def test_template_roundtrip_and_unknown_fields_are_rejected(tmp_path):
    path = tmp_path / 'profile.json'
    path.write_text(json.dumps(fixture_profile()))
    assert api().load_profile(path) == fixture_profile()
    profile = fixture_profile()
    profile['hardware']['enable_motion'] = True
    assert api().validate_profile(profile)['status'] == 'blocked'
