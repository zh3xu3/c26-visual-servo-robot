"""Explicit field declarations for offline tools; never enables hardware."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .geometry import CuboidPoseSolver, PoseEstimate
from .safety import MotionConfig, finite_number


SCHEMA = 'c26-alignment-profile-v1'
EVIDENCE = ('perception_passed', 'rgb_simulation_passed', 'pi_replay_passed',
            'firmware_stop_passed', 'field_alignment_passed')
FIELDS = {
    'hardware': ('motion_channels', 'gripper_channel', 'limits_us', 'initial_commands_us',
                 'directions', 'verified_by'),
    'camera': ('image_size', 'matrix', 'distortion', 'installation_verified'),
    'target': ('dimensions_mm', 'gripper_open_mm', 'finger_length_mm', 'corner_convention'),
    'reference': ('translation_m', 'rotation_matrix', 'sample_count', 'verified'),
    'response': ('matrix', 'error_scales', 'source_sha256', 'verified'),
    'evidence': EVIDENCE,
}


def blank_profile():
    result = {'schema': SCHEMA, 'data_kind': 'unconfirmed'}
    result.update({group: dict.fromkeys(fields) for group, fields in FIELDS.items()})
    result['evidence'] = dict.fromkeys(EVIDENCE, False)
    return result


def strict_json(text):
    def unique(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError('duplicate JSON field: ' + key)
            value[key] = item
        return value

    def reject(value):
        raise ValueError('nonfinite JSON number: ' + value)

    return json.loads(text, object_pairs_hook=unique, parse_constant=reject)


def load_profile(path):
    return strict_json(Path(path).read_text(encoding='utf-8-sig'))


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def is_sha256(value):
    return (isinstance(value, str) and len(value) == 64
            and all(c in '0123456789abcdef' for c in value))


def _numbers(values, length, *, positive=False):
    if (not isinstance(values, (list, tuple)) or len(values) != length
            or any(not finite_number(v) or (positive and v <= 0) for v in values)):
        raise ValueError('explicit finite numeric values required')
    return values


def _matrix(values, size):
    if not isinstance(values, (list, tuple)) or len(values) != size:
        raise ValueError('explicit square matrix required')
    for row in values:
        _numbers(row, size)
    return np.asarray(values, dtype=np.float64)


def pose_solver(profile):
    camera, target = profile['camera'], profile['target']
    if camera['image_size'] != [320, 240]:
        raise ValueError('camera image_size must be 320x240')
    return CuboidPoseSolver(
        dimensions_mm=_numbers(target['dimensions_mm'], 3, positive=True),
        camera_matrix=_matrix(camera['matrix'], 3), distortion=camera['distortion'],
        max_reprojection_px=3.0)


def validate_profile(profile):
    errors = []
    if not isinstance(profile, dict):
        profile = {}
    expected = {'schema', 'data_kind', *FIELDS}
    if set(profile) != expected or profile.get('schema') != SCHEMA:
        errors.append('schema: exact profile schema and fields required')
    kind = profile.get('data_kind')
    if kind not in ('unconfirmed', 'real_hardware', 'synthetic_engineering_fixture'):
        errors.append('data_kind: explicit source kind required')
    elif kind == 'unconfirmed':
        errors.append('data_kind: field measurements are unconfirmed')

    for group, fields in FIELDS.items():
        value = profile.get(group)
        if not isinstance(value, dict) or set(value) != set(fields):
            errors.append(group + ': exact fields required')
            continue
        try:
            if group == 'hardware':
                channels = value['motion_channels']
                if not isinstance(channels, list) or len(channels) != 5:
                    raise ValueError('five measured motion channels required')
                limits = value['limits_us']
                if not isinstance(limits, list) or len(limits) != 5:
                    raise ValueError('five measured PWM limit pairs required')
                config = MotionConfig(tuple(channels), value['gripper_channel'],
                                      dict(zip(channels, limits)))
                commands = value['initial_commands_us']
                if (not isinstance(commands, list) or len(commands) != 5
                        or any(type(p) is not int or not config.limits[c][0] <= p <= config.limits[c][1]
                               for c, p in zip(channels, commands))):
                    raise ValueError('known in-range initial commands required')
                directions = value['directions']
                if (not isinstance(directions, list) or len(directions) != 5
                        or any(type(d) is not int or d not in (-1, 1) for d in directions)):
                    raise ValueError('five measured directions required')
                if not isinstance(value['verified_by'], str) or not value['verified_by'].strip():
                    raise ValueError('operator identification required')
            elif group == 'camera':
                if value['image_size'] != [320, 240] or value['installation_verified'] is not True:
                    raise ValueError('verified 320x240 camera installation required')
                matrix = _matrix(value['matrix'], 3)
                if (matrix[0, 0] <= 0 or matrix[1, 1] <= 0
                        or not np.allclose(matrix[2], [0, 0, 1])):
                    raise ValueError('valid camera intrinsics required')
                distortion = value['distortion']
                if not isinstance(distortion, list) or len(distortion) not in (4, 5, 8, 12, 14):
                    raise ValueError('explicit distortion coefficients required')
                _numbers(distortion, len(distortion))
            elif group == 'target':
                dims = _numbers(value['dimensions_mm'], 3, positive=True)
                if (not finite_number(value['gripper_open_mm'])
                        or value['gripper_open_mm'] - dims[1] <= 4
                        or not finite_number(value['finger_length_mm']) or value['finger_length_mm'] <= 0
                        or not isinstance(value['corner_convention'], str)
                        or not value['corner_convention'].strip()):
                    raise ValueError('measured target, corner convention and gripper clearance required')
            elif group == 'reference':
                if type(value['sample_count']) is not int or value['sample_count'] < 5 or value['verified'] is not True:
                    raise ValueError('five independent verified references required')
                translation = _numbers(value['translation_m'], 3)
                rotation = _matrix(value['rotation_matrix'], 3)
                PoseEstimate(True, 'ok', translation, rotation, 0.0, 8)
            elif group == 'response':
                matrix = _matrix(value['matrix'], 5)
                singular = np.linalg.svd(matrix, compute_uv=False)
                if singular[0] <= 0 or singular[-1] / singular[0] < 1e-6:
                    raise ValueError('well-conditioned measured response required')
                _numbers(value['error_scales'], 5, positive=True)
                if not is_sha256(value['source_sha256']) or value['verified'] is not True:
                    raise ValueError('verified response and source SHA required')
            elif any(type(v) is not bool for v in value.values()):
                raise ValueError('evidence declarations must be booleans')
        except (KeyError, TypeError, ValueError, np.linalg.LinAlgError) as exc:
            errors.append(group + ': ' + str(exc))

    evidence = profile.get('evidence', {})
    missing = [name for name in EVIDENCE if not isinstance(evidence, dict) or evidence.get(name) is not True]
    return {
        'status': 'blocked' if errors else ('synthetic_fixture_only' if kind == 'synthetic_engineering_fixture'
                                           else 'ready_for_offline_replay'),
        'errors': errors, 'missing_evidence': missing, 'data_kind': kind,
        'hardware_enabled': False,
        'claim_scope': 'operator declarations; no independent hardware acceptance',
    }
