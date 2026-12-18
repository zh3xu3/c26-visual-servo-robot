"""Fail-closed configuration for the visual servo module.

Every value that reaches a wheel command is validated here, before any session
object exists. An uncalibrated file is usable for dry runs only.
"""
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

SCHEMA = 'c26-visual-servo-config-v1'
FRAME_W, FRAME_H = 320, 240
# First-time-on-hardware caps from the handoff document. Stricter than the
# transport limit, so a bad calibration cannot request a fast chassis.
CAP_VX, CAP_VY, CAP_OMEGA, CAP_VX_SLOW = .12, .08, .25, .06

REQUIRED_TOP_LEVEL = {'schema', 'calibrated', 'rotation_degrees', 'arm_cruise_pwm',
                      'target', 'gains', 'limits', 'safety', 'signs'}
OPTIONAL_TOP_LEVEL = {'color'}
TOP_LEVEL = REQUIRED_TOP_LEVEL | OPTIONAL_TOP_LEVEL
NESTED = {
    'target': {'cx_target', 'y_bottom_target', 'y_near_thresh'},
    'gains': {'kp_w', 'kp_x', 'kp_y', 'kp_x_slow'},
    'limits': {'max_vx', 'max_vy', 'max_omega', 'max_vx_slow', 'tol_x', 'tol_y',
               'arrived_confirm_frames'},
    'safety': {'target_loss_timeout_s', 'frame_max_age_s', 'task_timeout_s',
               'max_jump_px', 'min_lidar_m'},
    'signs': {'vx', 'vy', 'omega'},
}


def _number(value, name, *, low=None, high=None, exclusive_low=False):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f'{name} must be a finite number')
    if low is not None:
        if exclusive_low and not value > low:
            raise ValueError(f'{name} must exceed {low}')
        if not exclusive_low and value < low:
            raise ValueError(f'{name} must be at least {low}')
    if high is not None and value > high:
        raise ValueError(f'{name} must not exceed {high}')
    return float(value)


def _integer(value, name, *, low, high=None):
    if type(value) is not int:
        raise ValueError(f'{name} must be an integer')
    if value < low or (high is not None and value > high):
        raise ValueError(f'{name} outside {low}..{high}')
    return value


@dataclass(frozen=True)
class ServoConfig:
    schema: str
    calibrated: bool
    rotation_degrees: int
    arm_cruise_pwm: dict
    color: str
    cx_target: float
    y_bottom_target: float
    y_near_thresh: float
    kp_w: float
    kp_x: float
    kp_y: float
    kp_x_slow: float
    max_vx: float
    max_vy: float
    max_omega: float
    max_vx_slow: float
    tol_x: float
    tol_y: float
    arrived_confirm_frames: int
    target_loss_timeout_s: float
    frame_max_age_s: float
    task_timeout_s: float
    max_jump_px: float
    min_lidar_m: float
    vx_sign: int
    vy_sign: int
    omega_sign: int
    source_path: str = field(default='', compare=False)

    @property
    def hysteresis_px(self):
        return 15.

    def as_dict(self):
        return {
            'schema': self.schema,
            'calibrated': self.calibrated,
            'rotation_degrees': self.rotation_degrees,
            'arm_cruise_pwm': {str(k): v for k, v in sorted(self.arm_cruise_pwm.items())},
            'color': self.color,
            'target': {'cx_target': self.cx_target,
                       'y_bottom_target': self.y_bottom_target,
                       'y_near_thresh': self.y_near_thresh},
            'gains': {'kp_w': self.kp_w, 'kp_x': self.kp_x,
                      'kp_y': self.kp_y, 'kp_x_slow': self.kp_x_slow},
            'limits': {'max_vx': self.max_vx, 'max_vy': self.max_vy,
                       'max_omega': self.max_omega, 'max_vx_slow': self.max_vx_slow,
                       'tol_x': self.tol_x, 'tol_y': self.tol_y,
                       'arrived_confirm_frames': self.arrived_confirm_frames},
            'safety': {'target_loss_timeout_s': self.target_loss_timeout_s,
                       'frame_max_age_s': self.frame_max_age_s,
                       'task_timeout_s': self.task_timeout_s,
                       'max_jump_px': self.max_jump_px,
                       'min_lidar_m': self.min_lidar_m},
            'signs': {'vx': self.vx_sign, 'vy': self.vy_sign, 'omega': self.omega_sign},
        }


def _reject_unknown(payload, allowed, where):
    unknown = sorted(set(payload) - allowed)
    if unknown:
        raise ValueError(f'unexpected keys in {where}: {unknown}')
    missing = sorted(allowed - set(payload))
    if missing:
        raise ValueError(f'missing keys in {where}: {missing}')


def _section(payload, name):
    block = payload.get(name)
    if not isinstance(block, dict):
        raise ValueError(f'{name} must be an object')
    _reject_unknown(block, NESTED[name], name)
    return block


def _pwm_map(block):
    if not isinstance(block, dict) or len(block) != 6:
        raise ValueError('arm_cruise_pwm must map exactly six servo channels')
    parsed = {}
    for key, value in block.items():
        if type(key) is not str or not key.isdigit():
            raise ValueError('arm_cruise_pwm keys must be channel digits')
        channel = int(key)
        if not 0 <= channel < 6 or channel in parsed:
            raise ValueError('arm_cruise_pwm channels must be unique 0..5')
        parsed[channel] = _integer(value, f'arm_cruise_pwm[{channel}]', low=500, high=2500)
    if sorted(parsed) != list(range(6)):
        raise ValueError('arm_cruise_pwm must cover channels 0..5')
    return parsed


def parse_config(payload, source_path=''):
    """Validate an in-memory config mapping. Never repairs a suspicious value."""
    if not isinstance(payload, dict):
        raise ValueError('config must be a JSON object')
    unknown = sorted(set(payload) - TOP_LEVEL)
    if unknown:
        raise ValueError(f'unexpected keys in config: {unknown}')
    missing = sorted(REQUIRED_TOP_LEVEL - set(payload))
    if missing:
        raise ValueError(f'missing keys in config: {missing}')
    if payload.get('schema') != SCHEMA:
        raise ValueError(f'config schema must be {SCHEMA}')
    if type(payload.get('calibrated')) is not bool:
        raise ValueError('calibrated must be a boolean')

    rotation = payload.get('rotation_degrees')
    if type(rotation) is not int or rotation not in (0, 180):
        raise ValueError('rotation_degrees must be the integer 0 or 180')

    color = payload.get('color', 'red')
    if color not in ('red', 'blue'):
        raise ValueError('color must be red or blue')

    target = _section(payload, 'target')
    gains = _section(payload, 'gains')
    limits = _section(payload, 'limits')
    safety = _section(payload, 'safety')
    signs = _section(payload, 'signs')

    cx_target = _number(target['cx_target'], 'cx_target', low=0, high=FRAME_W)
    y_bottom_target = _number(target['y_bottom_target'], 'y_bottom_target',
                              low=0, high=FRAME_H)
    y_near_thresh = _number(target['y_near_thresh'], 'y_near_thresh',
                            low=1, high=FRAME_H)
    if not y_near_thresh < y_bottom_target:
        raise ValueError('y_near_thresh must sit above the parking line')

    kp_w = _number(gains['kp_w'], 'kp_w', low=0, high=1, exclusive_low=True)
    kp_x = _number(gains['kp_x'], 'kp_x', low=0, high=1, exclusive_low=True)
    kp_y = _number(gains['kp_y'], 'kp_y', low=0, high=1, exclusive_low=True)
    kp_x_slow = _number(gains['kp_x_slow'], 'kp_x_slow', low=0, high=1, exclusive_low=True)

    max_vx = _number(limits['max_vx'], 'max_vx', low=0, high=CAP_VX, exclusive_low=True)
    max_vy = _number(limits['max_vy'], 'max_vy', low=0, high=CAP_VY, exclusive_low=True)
    max_omega = _number(limits['max_omega'], 'max_omega', low=0, high=CAP_OMEGA,
                        exclusive_low=True)
    max_vx_slow = _number(limits['max_vx_slow'], 'max_vx_slow', low=0, high=CAP_VX_SLOW,
                          exclusive_low=True)
    tol_x = _number(limits['tol_x'], 'tol_x', low=0)
    tol_y = _number(limits['tol_y'], 'tol_y', low=0)
    arrived = _integer(limits['arrived_confirm_frames'], 'arrived_confirm_frames',
                       low=1, high=60)

    loss = _number(safety['target_loss_timeout_s'], 'target_loss_timeout_s',
                   low=0, high=2, exclusive_low=True)
    frame_age = _number(safety['frame_max_age_s'], 'frame_max_age_s',
                        low=0, high=2, exclusive_low=True)
    task = _number(safety['task_timeout_s'], 'task_timeout_s', low=1, high=600)
    jump = _number(safety['max_jump_px'], 'max_jump_px', low=1, high=FRAME_W)
    lidar = _number(safety['min_lidar_m'], 'min_lidar_m', low=0, high=5, exclusive_low=False)

    parsed_signs = {}
    for axis in ('vx', 'vy', 'omega'):
        value = signs[axis]
        if type(value) is not int or value not in (1, -1):
            raise ValueError(f'signs.{axis} must be exactly 1 or -1')
        parsed_signs[axis] = value

    return ServoConfig(
        schema=SCHEMA, calibrated=payload['calibrated'], rotation_degrees=rotation,
        arm_cruise_pwm=_pwm_map(payload['arm_cruise_pwm']), color=color,
        cx_target=cx_target, y_bottom_target=y_bottom_target, y_near_thresh=y_near_thresh,
        kp_w=kp_w, kp_x=kp_x, kp_y=kp_y, kp_x_slow=kp_x_slow,
        max_vx=max_vx, max_vy=max_vy, max_omega=max_omega, max_vx_slow=max_vx_slow,
        tol_x=tol_x, tol_y=tol_y, arrived_confirm_frames=arrived,
        target_loss_timeout_s=loss, frame_max_age_s=frame_age, task_timeout_s=task,
        max_jump_px=jump, min_lidar_m=lidar,
        vx_sign=parsed_signs['vx'], vy_sign=parsed_signs['vy'],
        omega_sign=parsed_signs['omega'], source_path=str(source_path))


def load_config(path):
    """Read and validate a config file. Never repairs a suspicious value."""
    try:
        raw = Path(path).read_text(encoding='utf-8')
    except (OSError, TypeError, ValueError) as exc:
        raise ValueError(f'config file unavailable: {exc}') from None
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f'config is not JSON: {exc}') from None
    return parse_config(payload, source_path=str(Path(path).resolve()))
