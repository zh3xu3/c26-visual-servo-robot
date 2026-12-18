"""640x480 camera-to-base hand-eye calibration & 5-axis arm bring-up validator.

Zero hardware actuation: loads verified 640x480 intrinsics, solves or verifies
a rigid camera-to-base transform, enforces the 2-3 mm independent cube
localization accuracy gate, validates 5-axis servo zero/sign/limit configs, and
classifies gripper grasp/drop/release outcomes from real sensor feedback.
It also owns the shared 640x480 circle-grid / ChArUco detection primitives that
both the 8100 hub and the 8095 supervised station import, so the hub never has
to depend back on the station (no circular import).
"""
import argparse
import json
import math
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

import cv2
import numpy as np

DEFAULT_INTRINSICS = Path(__file__).resolve().parent / 'charuco_intrinsics_640x480.json'
DEFAULT_EYE_IN_HAND = Path(__file__).resolve().parent / 'eye_in_hand_c26_20261208.json'
MAX_INTRINSICS_RMS_PX = 1.0
MAX_MEDIAN_ERR_MM = 2.0
MAX_WORST_ERR_MM = 3.0
JOINT_ORDER_ARM = ('base_yaw', 'shoulder_pitch', 'elbow_pitch', 'wrist_pitch', 'wrist_roll', 'gripper')

# --- Verified C26 gripper channel contract (ZX bus servo, 270 deg = 7.407 us/deg) ---
GRIPPER_CALIB_SCHEMA = 'c26-gripper-calib-v1'
DEFAULT_GRIPPER_OPEN_PWM = 1250
DEFAULT_GRIPPER_CLOSE_PWM = 1750
DEFAULT_TIP_Z_OFFSET_MM = 0.0
GRIPPER_PWM_FLOOR, GRIPPER_PWM_CEIL = 900, 2100
MAX_TIP_Z_OFFSET_MM = 200.0


def default_gripper_calibration():
    """Documented defaults for the gripper open/close PWM and fingertip Z offset."""
    return {
        'schema': GRIPPER_CALIB_SCHEMA,
        'open_pwm': DEFAULT_GRIPPER_OPEN_PWM,
        'close_pwm': DEFAULT_GRIPPER_CLOSE_PWM,
        'tip_z_offset_mm': DEFAULT_TIP_Z_OFFSET_MM,
    }


def _gripper_soft_limits(servo_cfg=None):
    """Resolve the gripper channel soft limits from a servo calibration mapping."""
    lo, hi = GRIPPER_PWM_FLOOR, GRIPPER_PWM_CEIL
    if isinstance(servo_cfg, dict):
        channels = servo_cfg.get('channels')
        if isinstance(channels, dict):
            for spec in channels.values():
                if isinstance(spec, dict) and spec.get('joint') == 'gripper':
                    try:
                        lo = int(spec.get('min_pwm', lo))
                        hi = int(spec.get('max_pwm', hi))
                    except (TypeError, ValueError):
                        pass
                    break
    return lo, hi


def validate_gripper_calibration(cfg, *, servo_cfg=None):
    """Validate/normalize gripper open/close PWM and fingertip Z offset.

    ``open_pwm``/``close_pwm`` are integer servo ticks inside the verified gripper
    channel soft limits (default [900, 2100]); they must differ so open/close are
    distinguishable.  ``tip_z_offset_mm`` is the signed vertical distance from the
    FK tip frame origin to the physical fingertip contact centre (positive = the
    fingertip sits BELOW the FK origin, so commanded FK Z must be raised).
    """
    if cfg is None:
        cfg = {}
    if not isinstance(cfg, dict):
        raise ValueError('gripper calibration must be a dict')
    schema = cfg.get('schema')
    if schema not in (None, GRIPPER_CALIB_SCHEMA):
        raise ValueError(f'unexpected gripper calibration schema: {schema!r}')
    lo, hi = _gripper_soft_limits(servo_cfg)
    out = {'valid': True, 'schema': GRIPPER_CALIB_SCHEMA}
    for key in ('open_pwm', 'close_pwm'):
        raw = cfg.get(key, default_gripper_calibration()[key])
        if type(raw) is not int:
            raise ValueError(f'{key} must be an integer PWM tick, got {raw!r}')
        if not (500 <= raw <= 2500):
            raise ValueError(f'{key}={raw} outside absolute PWM range [500, 2500]')
        if not (lo <= raw <= hi):
            raise ValueError(f'{key}={raw} outside gripper soft limits [{lo}, {hi}]')
        out[key] = int(raw)
    if out['open_pwm'] == out['close_pwm']:
        raise ValueError('open_pwm and close_pwm must differ for a distinguishable grasp')
    offset = cfg.get('tip_z_offset_mm', DEFAULT_TIP_Z_OFFSET_MM)
    if type(offset) not in (int, float) or isinstance(offset, bool) or not math.isfinite(offset):
        raise ValueError('tip_z_offset_mm must be a finite number')
    if abs(float(offset)) > MAX_TIP_Z_OFFSET_MM:
        raise ValueError(f'tip_z_offset_mm must satisfy |offset| <= {MAX_TIP_Z_OFFSET_MM} mm')
    out['tip_z_offset_mm'] = round(float(offset), 3)
    return out


def load_gripper_calibration(path, *, servo_cfg=None):
    """Load persisted gripper parameters from ``servo_calibration.json``.

    The 8095 supervised station persists ``{"channels": ..., "gripper": {...}}``;
    this helper is the single shared reader so the visual-servo grasp bridge and
    the web station always use identical open/close PWM and fingertip offset.
    A missing file or a legacy file without the ``gripper`` block yields the
    documented defaults; a corrupt/invalid block raises ``ValueError`` (fail closed).
    """
    p = Path(path)
    if not p.is_file():
        return default_gripper_calibration()
    try:
        data = json.loads(p.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f'cannot read servo calibration file {p}: {exc}') from exc
    if not isinstance(data, dict):
        raise ValueError('servo calibration file must contain a JSON object')
    if data.get('gripper') is None:
        return default_gripper_calibration()
    base_cfg = servo_cfg
    if base_cfg is None and isinstance(data.get('channels'), dict):
        base_cfg = data
    checked = validate_gripper_calibration(data['gripper'], servo_cfg=base_cfg)
    checked.pop('valid', None)
    return checked


def load_intrinsics_640(path=DEFAULT_INTRINSICS):
    """Load and validate the 640x480 ChArUco intrinsics contract."""
    p = Path(path)
    data = json.loads(p.read_text(encoding='utf-8'))
    if data.get('schema') != 'c26-charuco-intrinsics-v1':
        raise ValueError('unexpected intrinsics schema')
    if data.get('image_size') != [640, 480]:
        raise ValueError('intrinsics must be calibrated for 640x480')
    rms = float(data.get('reprojection', {}).get('rms_px', math.inf))
    if not math.isfinite(rms) or rms > MAX_INTRINSICS_RMS_PX:
        raise ValueError(f'intrinsics reprojection RMS {rms} exceeds {MAX_INTRINSICS_RMS_PX} px')
    if data.get('reprojection', {}).get('accepted') is not True:
        raise ValueError('intrinsics record is not accepted')
    K = np.asarray(data['camera_matrix'], dtype=np.float64)
    D = np.asarray(data['distortion_coefficients'], dtype=np.float64)
    if K.shape != (3, 3) or not np.isfinite(K).all() or not np.isfinite(D).all():
        raise ValueError('invalid camera_matrix or distortion_coefficients')
    return {
        'K': K,
        'D': D,
        'image_size': (640, 480),
        'rotation_degrees': int(data.get('rotation_degrees', 180)),
        'rms_px': rms,
        'board': dict(data.get('board', {})),
    }


def solve_rigid_transform_mm(points_cam_mm, points_base_mm):
    """Solve R, t (base = R @ cam + t) in millimetres via Kabsch SVD."""
    P = np.asarray(points_cam_mm, dtype=np.float64)
    Q = np.asarray(points_base_mm, dtype=np.float64)
    if P.ndim != 2 or P.shape[1] != 3 or P.shape != Q.shape or len(P) < 3:
        raise ValueError('at least 3 paired 3D points (Nx3) required')
    if not (np.isfinite(P).all() and np.isfinite(Q).all()):
        raise ValueError('finite 3D calibration points required')
    p_mean = P.mean(axis=0)
    q_mean = Q.mean(axis=0)
    Pc = P - p_mean
    Qc = Q - q_mean
    H = Pc.T @ Qc
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    t = q_mean - R @ p_mean
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def solve_hand_eye_tsai(T_gripper2base_list, T_target2cam_list):
    """Compute camera-to-gripper transform via OpenCV Tsai-Lenz hand-eye."""
    if len(T_gripper2base_list) < 3 or len(T_gripper2base_list) != len(T_target2cam_list):
        raise ValueError('at least 3 matched gripper/target poses required')
    Rg, tg, Rt, tt = [], [], [], []
    for G, C in zip(T_gripper2base_list, T_target2cam_list):
        G = np.asarray(G, dtype=np.float64)
        C = np.asarray(C, dtype=np.float64)
        if G.shape != (4, 4) or C.shape != (4, 4):
            raise ValueError('4x4 homogeneous transforms required')
        Rg.append(G[:3, :3])
        tg.append(G[:3, 3].reshape(3, 1))
        Rt.append(C[:3, :3])
        tt.append(C[:3, 3].reshape(3, 1))
    R_c2g, t_c2g = cv2.calibrateHandEye(Rg, tg, Rt, tt, method=cv2.CALIB_HAND_EYE_TSAI)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R_c2g
    T[:3, 3] = t_c2g.reshape(3)
    return T


def evaluate_base_frame_accuracy(T_cam2base_mm, holdout_cam_mm, holdout_base_mm, *,
                                 max_median_mm=MAX_MEDIAN_ERR_MM,
                                 max_worst_mm=MAX_WORST_ERR_MM):
    """Independent base-frame localization accuracy gate (2-3 mm target)."""
    P = np.asarray(holdout_cam_mm, dtype=np.float64)
    Q = np.asarray(holdout_base_mm, dtype=np.float64)
    T = np.asarray(T_cam2base_mm, dtype=np.float64)
    if T.shape != (4, 4) or P.ndim != 2 or P.shape[1] != 3 or P.shape != Q.shape or len(P) < 3:
        raise ValueError('valid 4x4 transform and at least 3 holdout 3D pairs required')
    pred = (T[:3, :3] @ P.T).T + T[:3, 3]
    errs = np.linalg.norm(pred - Q, axis=1)
    median_mm = float(np.median(errs))
    p95_mm = float(np.percentile(errs, 95))
    max_mm = float(np.max(errs))
    passed = (median_mm <= max_median_mm) and (max_mm <= max_worst_mm)
    return {
        'samples': int(len(P)),
        'median_err_mm': round(median_mm, 3),
        'p95_err_mm': round(p95_mm, 3),
        'max_err_mm': round(max_mm, 3),
        'gate_median_mm': max_median_mm,
        'gate_max_mm': max_worst_mm,
        'passed': bool(passed),
    }


def validate_servo_calibration(config):
    """Validate 5-axis + gripper zero, sign, ticks_per_rad, and soft limits."""
    required_joints = ('base', 'shoulder', 'elbow', 'wrist_pitch', 'wrist_roll', 'gripper')
    if not isinstance(config, dict):
        raise ValueError('servo calibration config must be a dict')
    if not config.get('installation_id') or not isinstance(config['installation_id'], str):
        raise ValueError('non-empty installation_id required')
    joints = config.get('joints')
    if not isinstance(joints, dict):
        raise ValueError('joints mapping required')
    issues = []
    for name in required_joints:
        j = joints.get(name)
        if not isinstance(j, dict):
            issues.append(f'missing joint {name}')
            continue
        ch = j.get('channel')
        if type(ch) is not int or not 0 <= ch <= 5:
            issues.append(f'{name}: invalid channel {ch!r}')
        sign = j.get('sign')
        if sign not in (-1, 1):
            issues.append(f'{name}: sign must be -1 or +1')
        zero = j.get('zero_pwm')
        lo, hi = j.get('min_pwm'), j.get('max_pwm')
        if any(type(v) is not int for v in (zero, lo, hi)):
            issues.append(f'{name}: zero_pwm/min_pwm/max_pwm must be ints')
        elif not (500 <= lo < zero < hi <= 2500):
            issues.append(f'{name}: limits must satisfy 500 <= min < zero < max <= 2500')
        tpr = j.get('ticks_per_rad')
        if name != 'gripper':
            if type(tpr) not in (int, float) or not math.isfinite(tpr) or tpr <= 0:
                issues.append(f'{name}: positive finite ticks_per_rad required')
    channels = [joints[n]['channel'] for n in required_joints if isinstance(joints.get(n), dict) and 'channel' in joints[n]]
    if len(channels) != len(set(channels)):
        issues.append('duplicate servo channel assignment')
    return {'valid': len(issues) == 0, 'issues': issues}


def classify_grasp_outcome(*, commanded_close, gripper_width_mm, cube_width_mm=30.0,
                           load_current_ma=None, prev_grasped=False,
                           min_load_ma=120.0, empty_margin_mm=8.0,
                           release_margin_mm=6.0):
    """Deterministic grasp / empty-grasp / drop / release discriminator.

    Requires real measured gripper width (and optional motor load current);
    never claims success from an open-loop PWM command alone.
    """
    if type(gripper_width_mm) not in (int, float) or not math.isfinite(gripper_width_mm) or gripper_width_mm < 0:
        return {'state': 'unknown_feedback', 'grasp_verified': False}
    if load_current_ma is not None and (type(load_current_ma) not in (int, float) or not math.isfinite(load_current_ma)):
        return {'state': 'unknown_feedback', 'grasp_verified': False}

    if not commanded_close:
        if gripper_width_mm >= cube_width_mm + release_margin_mm:
            return {'state': 'released', 'grasp_verified': False}
        return {'state': 'release_incomplete', 'grasp_verified': False}

    # Commanded closed
    if gripper_width_mm < cube_width_mm - empty_margin_mm:
        return {
            'state': 'cube_dropped' if prev_grasped else 'empty_grasp',
            'grasp_verified': False,
        }
    if gripper_width_mm > cube_width_mm + release_margin_mm:
        return {'state': 'grasp_not_closed', 'grasp_verified': False}
    if load_current_ma is not None and load_current_ma < min_load_ma:
        return {
            'state': 'cube_dropped' if prev_grasped else 'empty_grasp',
            'grasp_verified': False,
        }
    return {'state': 'grasped', 'grasp_verified': True}


def _arm_ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s, 0.0], [0.0, 1.0, 0.0, 0.0], [-s, 0.0, c, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float64)


def _arm_rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0, 0.0], [s, c, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float64)


def _arm_tz(d):
    T = np.eye(4, dtype=np.float64)
    T[2, 3] = float(d)
    return T


def load_eye_in_hand_calibration(path=DEFAULT_EYE_IN_HAND, *, require_passed=True):
    """Load and validate a verified C26 Eye-in-Hand calibration artifact."""
    p = Path(path)
    data = json.loads(p.read_text(encoding='utf-8'))
    if data.get('schema') != 'c26-eye-in-hand-result-v1':
        raise ValueError('unexpected eye-in-hand calibration schema')
    T = np.asarray(data.get('T_cam2gripper_mm'), dtype=np.float64)
    if T.shape != (4, 4) or not np.isfinite(T).all():
        raise ValueError('invalid 4x4 T_cam2gripper_mm matrix')
    if not np.allclose(T[3, :], [0.0, 0.0, 0.0, 1.0], atol=1e-6):
        raise ValueError('T_cam2gripper_mm bottom row must be [0, 0, 0, 1]')
    R = T[:3, :3]
    if abs(float(np.linalg.det(R)) - 1.0) > 1e-3 or not np.allclose(R.T @ R, np.eye(3), atol=1e-3):
        raise ValueError('T_cam2gripper_mm upper-left 3x3 must be a valid rotation matrix')
    gate = data.get('stationary_board_gate') or {}
    if require_passed and gate.get('passed') is not True:
        raise ValueError('eye-in-hand calibration has not passed the 2-3 mm stationary-board gate')
    links = tuple(float(v) for v in (data.get('link_lengths_mm') or (100.0, 105.0, 88.0, 155.0)))
    if len(links) != 4 or any(not math.isfinite(v) or v <= 0 for v in links):
        raise ValueError('link_lengths_mm must contain 4 positive finite lengths')
    servo_cfg = data.get('servo_calibration') or {}
    channels = servo_cfg.get('channels') or {}
    if not all(str(i) in channels for i in range(6)):
        raise ValueError('servo_calibration.channels must cover IDs 0..5')
    mean_board = gate.get('mean_board_base_mm')
    desk_z_mm = float(mean_board[2]) if isinstance(mean_board, (list, tuple)) and len(mean_board) == 3 else -79.4
    return {
        'session_id': str(data.get('session_id', '')),
        'solved_at_utc': str(data.get('solved_at_utc', '')),
        'T_cam2gripper_mm': T,
        'translation_mm': [float(v) for v in T[:3, 3]],
        'euler_xyz_deg': list(data.get('euler_xyz_deg', [])),
        'link_lengths_mm': links,
        'servo_calibration': servo_cfg,
        'stationary_board_gate': gate,
        'desk_z_mm': desk_z_mm,
        'source_path': str(p),
    }


class EyeInHandKinematics:
    """Fused C26 arm kinematics + verified Eye-in-Hand camera projection + 4-axis IK.

    Supports both 5-axis and 4-axis (disabled wrist_roll ID 4) hardware configs,
    and projects 640x480 (`search640`) or 320x240 (`grasp320`) pixel detections
    into exact base-frame 3D millimetre coordinates.
    """

    def __init__(self, *, calib=None, intrinsics=None,
                 calib_path=DEFAULT_EYE_IN_HAND, intrinsics_path=DEFAULT_INTRINSICS):
        self.calib = calib if calib is not None else load_eye_in_hand_calibration(calib_path)
        self.intrinsics = intrinsics if intrinsics is not None else load_intrinsics_640(intrinsics_path)
        self.T_cam2gripper_mm = np.asarray(self.calib['T_cam2gripper_mm'], dtype=np.float64)
        self.link_lengths_mm = tuple(float(v) for v in self.calib['link_lengths_mm'])
        self.channels = {str(k): dict(v) for k, v in self.calib['servo_calibration']['channels'].items()}
        self.desk_z_mm = float(self.calib.get('desk_z_mm', -79.4))

    def _spec_by_joint(self, joint):
        for spec in self.channels.values():
            if spec['joint'] == joint:
                return spec
        raise KeyError(f'unknown joint: {joint}')

    def enabled_channels(self):
        return [int(k) for k in sorted(self.channels, key=int) if self.channels[k].get('enabled', True)]

    def pwms_to_angles_deg(self, pwms):
        """Convert channel PWM dict ({0: 1500, ...} or {'0': 1500, ...}) to 5-axis angles (deg)."""
        out = {}
        for ch_s, spec in self.channels.items():
            j = spec['joint']
            if j == 'gripper':
                continue
            if not spec.get('enabled', True):
                out[j] = 0.0
                continue
            raw = pwms.get(int(ch_s), pwms.get(ch_s, spec.get('current_pwm', spec['zero_pwm'])))
            out[j] = (float(raw) - float(spec['zero_pwm'])) / (int(spec['sign']) * float(spec['us_per_deg']))
        return [out[j] for j in JOINT_ORDER_ARM[:5]]

    def angles_deg_to_pwms(self, angles_deg, *, skip_disabled=True):
        """Convert 4- or 5-element angles_deg list/dict to bounded channel PWM dict."""
        if isinstance(angles_deg, dict):
            amap = {j: float(angles_deg.get(j, 0.0)) for j in JOINT_ORDER_ARM[:5]}
        else:
            vals = list(angles_deg)
            if len(vals) == 4:
                vals.append(0.0)
            if len(vals) != 5:
                raise ValueError('angles_deg must have 4 or 5 elements')
            amap = dict(zip(JOINT_ORDER_ARM[:5], [float(v) for v in vals]))
        pwms = {}
        for ch_s, spec in self.channels.items():
            j = spec['joint']
            if j == 'gripper':
                continue
            if not spec.get('enabled', True):
                if skip_disabled:
                    continue
                pwms[int(ch_s)] = int(spec['zero_pwm'])
                continue
            pwm = int(round(float(spec['zero_pwm']) + int(spec['sign']) * amap[j] * float(spec['us_per_deg'])))
            lo, hi = int(spec['min_pwm']), int(spec['max_pwm'])
            if not (lo <= pwm <= hi):
                raise ValueError(f'{j} (ID {ch_s}) PWM={pwm} outside soft limits [{lo}, {hi}]')
            pwms[int(ch_s)] = pwm
        return pwms

    def forward_kinematics_mm(self, pose):
        """Compute 4x4 T_gripper2base (mm) from either PWM dict or 4/5-axis angles (deg)."""
        if isinstance(pose, dict):
            if any(k in pose for k in JOINT_ORDER_ARM[:5]):
                a5 = [float(pose.get(j, 0.0)) for j in JOINT_ORDER_ARM[:5]]
            else:
                a5 = self.pwms_to_angles_deg(pose)
        else:
            vals = [float(v) for v in pose]
            if len(vals) == 4:
                vals.append(0.0)
            if len(vals) != 5:
                raise ValueError('expected 4 or 5 joint angles or a PWM dict')
            a5 = vals
        yaw, sh, el, wr, rl = [math.radians(v) for v in a5]
        L0, L1, L2, L3 = self.link_lengths_mm
        return (
            _arm_rz(yaw)
            @ _arm_tz(L0)
            @ _arm_ry(sh)
            @ _arm_tz(L1)
            @ _arm_ry(el)
            @ _arm_tz(L2)
            @ _arm_ry(wr)
            @ _arm_tz(L3)
            @ _arm_rz(rl)
        )

    def camera_to_base_mm(self, pose):
        """Return 4x4 T_cam2base (mm) = T_gripper2base(pose) @ T_cam2gripper."""
        return self.forward_kinematics_mm(pose) @ self.T_cam2gripper_mm

    def cam_point_to_base_mm(self, point_cam_mm, pose):
        """Transform a 3D point (mm) from camera frame into robot base frame."""
        pt = np.asarray(point_cam_mm, dtype=np.float64).reshape(3)
        T = self.camera_to_base_mm(pose)
        return (T[:3, :3] @ pt) + T[:3, 3]

    def pixel_to_base_on_plane_mm(self, u_px, v_px, pose, *, plane_z_mm=None, image_size=(640, 480)):
        """Project a pixel (u, v) from 640x480 or 320x240 frame onto horizontal plane z=plane_z_mm."""
        w, h = int(image_size[0]), int(image_size[1])
        if w <= 0 or h <= 0:
            raise ValueError('image_size must be positive')
        # Scale pixel coordinates to native 640x480 calibrated intrinsics frame
        u640 = float(u_px) * (640.0 / float(w))
        v640 = float(v_px) * (480.0 / float(h))
        K = self.intrinsics['K']
        D = self.intrinsics['D']
        pts = np.array([[[u640, v640]]], dtype=np.float64)
        und = cv2.undistortPoints(pts, K, D).reshape(2)
        ray_cam = np.array([und[0], und[1], 1.0], dtype=np.float64)
        ray_cam /= float(np.linalg.norm(ray_cam))

        T_c2b = self.camera_to_base_mm(pose)
        origin_b = T_c2b[:3, 3]
        dir_b = T_c2b[:3, :3] @ ray_cam
        z_plane = self.desk_z_mm if plane_z_mm is None else float(plane_z_mm)
        if abs(float(dir_b[2])) < 1e-6:
            raise ValueError('camera ray is nearly parallel to target plane')
        depth_mm = (z_plane - float(origin_b[2])) / float(dir_b[2])
        if depth_mm <= 10.0 or depth_mm > 2000.0:
            raise ValueError(f'ray-plane intersection depth {depth_mm:.1f} mm is out of valid range')
        pt_b = origin_b + depth_mm * dir_b
        pt_c = depth_mm * ray_cam
        return {
            'base_xyz_mm': [round(float(v), 2) for v in pt_b],
            'cam_xyz_mm': [round(float(v), 2) for v in pt_c],
            'ray_depth_mm': round(float(depth_mm), 2),
            'plane_z_mm': round(z_plane, 2),
            'pixel_640': [round(u640, 2), round(v640, 2)],
        }

    def solve_4axis_ik_pwms(self, target_xyz_mm, *, preferred_pitch_deg=170.0,
                            pitch_candidates_deg=None, tip_axial_offset_mm=0.0):
        """Analytical 4-axis IK (IDs 0..3, skips disabled ID 4) with soft-limit enforcement.

        ``tip_axial_offset_mm`` shifts the solved fingertip along the wrist's own
        axis relative to the nominal FK origin (``L3 = 155 mm``): negative values
        (e.g. ``-20``) model a shorter open-jaw fingertip so the wrist extends
        further along the approach axis (compensating both Z and radial shift
        even when the gripper tilts at 80 deg); positive values model a longer tip.
        """
        x, y, z = [float(v) for v in target_xyz_mm]
        if type(tip_axial_offset_mm) not in (int, float) or isinstance(tip_axial_offset_mm, bool) \
                or not math.isfinite(float(tip_axial_offset_mm)):
            raise ValueError('tip_axial_offset_mm must be a finite number')
        tip_off = float(tip_axial_offset_mm)
        if abs(tip_off) > MAX_TIP_Z_OFFSET_MM:
            raise ValueError(f'tip_axial_offset_mm must satisfy |offset| <= {MAX_TIP_Z_OFFSET_MM} mm')
        L0, L1, L2, L3 = self.link_lengths_mm
        L3_eff = L3 + tip_off
        if L3_eff <= 10.0:
            raise ValueError(f'effective gripper length L3 + tip_axial_offset_mm = {L3_eff:.1f} mm must be > 10 mm')
        yaw_deg = math.degrees(math.atan2(y, x))
        r_target = math.hypot(x, y)

        if pitch_candidates_deg is None:
            # Search outward from preferred downward pitch across practical grasp pitches;
            # prefer forward-leaning (<= 180 deg) over backward-leaning (> 180 deg) on ties.
            cands = sorted(
                range(115, 186, 5),
                key=lambda d: (abs(d - float(preferred_pitch_deg)), 1 if d > 180 else 0),
            )
            if float(preferred_pitch_deg) not in cands:
                cands = [float(preferred_pitch_deg)] + list(cands)
        else:
            cands = [float(v) for v in pitch_candidates_deg]

        best = None
        for phi_deg in cands:
            phi = math.radians(phi_deg)
            r_w = r_target - L3_eff * math.sin(phi)
            z_w = (z - L0) - L3_eff * math.cos(phi)
            d2 = r_w * r_w + z_w * z_w
            cos_el = (d2 - L1 * L1 - L2 * L2) / (2.0 * L1 * L2)
            if abs(cos_el) > 1.0:
                continue
            cos_el = max(-1.0, min(1.0, cos_el))
            for el_sign in (1.0, -1.0):
                el = el_sign * math.acos(cos_el)
                sh = math.atan2(r_w, z_w) - math.atan2(L2 * math.sin(el), L1 + L2 * math.cos(el))
                wr = phi - sh - el
                angs = [yaw_deg, math.degrees(sh), math.degrees(el), math.degrees(wr), 0.0]
                try:
                    pwms = self.angles_deg_to_pwms(angs, skip_disabled=True)
                except ValueError:
                    continue
                # Verify round-trip quantized PWM physical fingertip error
                T_fk = self.forward_kinematics_mm(pwms)
                fk_xyz = T_fk[:3, 3]
                tip_xyz = fk_xyz + tip_off * T_fk[:3, 2]
                err_mm = float(np.linalg.norm(tip_xyz - np.array([x, y, z])))
                score = (
                    abs(phi_deg - float(preferred_pitch_deg)),
                    1 if phi_deg > 180.0 else 0,
                    0 if el_sign > 0 else 1,
                    err_mm,
                )
                if best is None or score < best[0]:
                    best = (score, {
                        'reachable': True,
                        'target_xyz_mm': [round(x, 2), round(y, 2), round(z, 2)],
                        'fk_xyz_mm': [round(float(v), 2) for v in fk_xyz],
                        'tip_xyz_mm': [round(float(v), 2) for v in tip_xyz],
                        'tip_axial_offset_mm': round(tip_off, 3),
                        'fk_err_mm': round(err_mm, 3),
                        'approach_pitch_deg': round(phi_deg, 1),
                        'ground_angle_deg': round(90.0 - abs(180.0 - phi_deg), 1),
                        'angles_deg': {j: round(a, 2) for j, a in zip(JOINT_ORDER_ARM[:5], angs)},
                        'pwms': pwms,
                        'skipped_disabled_channels': [
                            int(k) for k, v in self.channels.items()
                            if not v.get('enabled', True)
                        ],
                    })
        if best is not None:
            return best[1]
        return {
            'reachable': False,
            'target_xyz_mm': [round(x, 2), round(y, 2), round(z, 2)],
            'reason': 'target outside 4-axis reach or servo soft limits [min_pwm, max_pwm]',
            'pwms': None,
        }

    def to_validator_servo_config(self):
        """Export servo calibration in validate_servo_calibration() schema."""
        name_map = {
            'base_yaw': 'base',
            'shoulder_pitch': 'shoulder',
            'elbow_pitch': 'elbow',
            'wrist_pitch': 'wrist_pitch',
            'wrist_roll': 'wrist_roll',
            'gripper': 'gripper',
        }
        joints = {}
        for ch_s, spec in self.channels.items():
            vname = name_map[spec['joint']]
            entry = {
                'channel': int(ch_s),
                'enabled': bool(spec.get('enabled', True)),
                'sign': int(spec['sign']),
                'zero_pwm': int(spec['zero_pwm']),
                'min_pwm': int(spec['min_pwm']),
                'max_pwm': int(spec['max_pwm']),
            }
            if vname != 'gripper':
                entry['ticks_per_rad'] = round(float(spec['us_per_deg']) * 180.0 / math.pi, 4)
            joints[vname] = entry
        return {
            'installation_id': self.calib.get('session_id') or 'c26-eye-in-hand',
            'joints': joints,
        }



# --- Shared 640x480 board detection primitives ------------------------------
# Both the 8100 observation hub and the 8095 supervised station import these
# from this calibration library, so the hub never has to depend back on the
# station (no circular import between c26_test_hub and calibration).
BOARD_SQUARES_X = 7
BOARD_SQUARES_Y = 5
CIRCLE_COLS = 7
CIRCLE_ROWS = 7
DEFAULT_BOARD_TYPE = 'circles_7x7'
DEFAULT_CIRCLE_PITCH_MM = 7.5  # HC070-3.75: outer 70x70mm, dot diam 3.75mm, pitch 7.5mm
DEFAULT_SQUARE_MM = 25.624
DEFAULT_MARKER_RATIO = 0.7
GAMMAS = (1.0, 1.8, 2.5, 3.2)
MIN_CORNERS = 6


def _circle_blob_detector():
    params = cv2.SimpleBlobDetector_Params()
    params.minThreshold = 10
    params.maxThreshold = 240
    params.thresholdStep = 8
    params.filterByColor = True
    params.blobColor = 0
    params.filterByArea = True
    params.minArea = 6
    params.maxArea = 8000
    params.filterByCircularity = True
    params.minCircularity = 0.45
    params.filterByConvexity = True
    params.minConvexity = 0.65
    params.filterByInertia = True
    params.minInertiaRatio = 0.25
    return cv2.SimpleBlobDetector_create(params)


def _solve_planar_pnp_stable(obj_pts, img_pts, K, D):
    """Solve planar PnP without frontal-view pose-flip jitter (IPPE + LM refine)."""
    best = None
    try:
        n_sol, rvecs, tvecs, _ = cv2.solvePnPGeneric(
            obj_pts, img_pts, K, D, flags=cv2.SOLVEPNP_IPPE
        )
        for k in range(int(n_sol)):
            rv, tv = rvecs[k], tvecs[k]
            if float(tv.reshape(3)[2]) <= 0.0:
                continue
            try:
                rv, tv = cv2.solvePnPRefineLM(obj_pts, img_pts, K, D, rv, tv)
            except cv2.error:
                pass
            proj, _ = cv2.projectPoints(obj_pts, rv, tv, K, D)
            rms = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img_pts) ** 2, axis=1))))
            if best is None or rms < best[0]:
                best = (rms, rv.reshape(3), tv.reshape(3))
    except cv2.error:
        best = None
    if best is not None:
        return True, best[1], best[2], best[0]

    ok_pnp, rv, tv = cv2.solvePnP(obj_pts, img_pts, K, D, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok_pnp:
        return False, None, None, None
    proj, _ = cv2.projectPoints(obj_pts, rv, tv, K, D)
    rms = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img_pts) ** 2, axis=1))))
    return True, rv.reshape(3), tv.reshape(3), rms


def _canonicalize_square_grid(centers, cols=CIRCLE_COLS, rows=CIRCLE_ROWS):
    """Order symmetric 7x7 grid consistently: top-to-bottom, left-to-right in image.

    Prevents arbitrary 90/180-degree flips in findCirclesGrid output when the
    operator keeps the physical board orientation fixed.
    """
    pts = centers.reshape(rows, cols, 2)
    # Check 4 valid grid orientations (0, 90, 180, 270 deg) and pick the one where
    # +X points most strongly right (+u) and +Y points most strongly down (+v).
    candidates = [
        pts,
        np.rot90(pts, 1),
        np.rot90(pts, 2),
        np.rot90(pts, 3),
    ]
    best_grid = pts
    best_score = -1e18
    for g in candidates:
        vx = g[0, -1] - g[0, 0]
        vy = g[-1, 0] - g[0, 0]
        # Right-handed in image (u right, v down) => vx.x > 0, vy.y > 0, cross > 0
        cross = vx[0] * vy[1] - vx[1] * vy[0]
        if cross <= 0:
            continue
        score = float(vx[0] + vy[1])
        if score > best_score:
            best_score = score
            best_grid = g
    return np.ascontiguousarray(best_grid.reshape(-1, 1, 2), dtype=np.float32)


def detect_circle_grid_pose(bgr, *, K, D, pitch_mm=DEFAULT_CIRCLE_PITCH_MM,
                            cols=CIRCLE_COLS, rows=CIRCLE_ROWS):
    """Detect a Halcon-style 7x7 symmetric dark-on-white circle grid (e.g. HC070-3.75).

    The 3D origin (0, 0, 0) is placed at the CENTER circle (row 3, col 3) so
    point-to-point camera-to-base alignment is dead-easy and rotation-invariant.
    """
    if bgr is None or bgr.ndim != 3 or bgr.shape[:2] != (480, 640):
        raise ValueError('expected 640x480 BGR image')
    pitch = float(pitch_mm)
    if not (1.0 <= pitch <= 50.0):
        raise ValueError('pitch_mm must be within [1.0, 50.0] mm')

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (0, 0), 1.5)
    sharp = cv2.addWeighted(gray, 1.8, blur, -0.8, 0)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(gray)
    detector = _circle_blob_detector()

    # 3D object points centered at the middle dot (row 3, col 3 => (0, 0, 0))
    cx_idx = (cols - 1) / 2.0
    cy_idx = (rows - 1) / 2.0
    obj_pts = np.zeros((rows * cols, 3), dtype=np.float64)
    for r in range(rows):
        for c in range(cols):
            obj_pts[r * cols + c] = [(c - cx_idx) * pitch, (r - cy_idx) * pitch, 0.0]

    # Prefer SYMMETRIC_GRID without CLUSTERING first: CLUSTERING is easily misled
    # by cluttered desks / cables and produces scrambled high-RMS grids.
    attempts = (
        ('sharp', sharp, cv2.CALIB_CB_SYMMETRIC_GRID),
        ('raw', gray, cv2.CALIB_CB_SYMMETRIC_GRID),
        ('clahe', clahe, cv2.CALIB_CB_SYMMETRIC_GRID),
        ('raw_clust', gray, cv2.CALIB_CB_SYMMETRIC_GRID | cv2.CALIB_CB_CLUSTERING),
        ('sharp_clust', sharp, cv2.CALIB_CB_SYMMETRIC_GRID | cv2.CALIB_CB_CLUSTERING),
    )

    found = False
    centers = None
    rvec = None
    tvec = None
    rms_px = None
    used_variant = 'raw'
    for label, img_g, flags in attempts:
        ok, pts = cv2.findCirclesGrid(img_g, (cols, rows), flags=flags, blobDetector=detector)
        if not (ok and pts is not None and len(pts) == cols * rows):
            continue
        cand_centers = _canonicalize_square_grid(pts, cols=cols, rows=rows)
        cand_img = cand_centers.reshape(-1, 2).astype(np.float64)
        ok_pnp, cand_rv, cand_tv, cand_rms = _solve_planar_pnp_stable(obj_pts, cand_img, K, D)
        if not ok_pnp or cand_rms is None or cand_rms > 2.5:
            continue
        found = True
        centers = cand_centers
        rvec = cand_rv
        tvec = cand_tv
        rms_px = cand_rms
        used_variant = label
        break

    vis = bgr.copy()
    if not found:
        cv2.putText(vis, f'Circle Grid {cols}x{rows} NOT FOUND (HC070-3.75 pitch={pitch:.2f}mm)',
                    (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (90, 110, 255), 2, cv2.LINE_AA)
        ok_enc, enc = cv2.imencode('.jpg', vis, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        return {
            'detected': False,
            'board_type': 'circles_7x7',
            'corners': 0,
            'rms_px': None,
            'gamma': used_variant,
            'rvec': None,
            'tvec_mm': None,
            'T_board2cam': None,
            'T_cam2board': None,
            'preview_jpeg': bytes(enc) if ok_enc else b'',
        }

    img_pts = centers.reshape(-1, 2).astype(np.float64)

    # Draw 49 circle grid + highlight center origin dot + RGB XYZ axes
    cv2.drawChessboardCorners(vis, (cols, rows), centers, True)
    center_px = tuple(int(round(v)) for v in img_pts[(rows // 2) * cols + (cols // 2)])
    first_px = tuple(int(round(v)) for v in img_pts[0])
    cv2.circle(vis, center_px, 9, (0, 235, 255), 2, cv2.LINE_AA)
    cv2.circle(vis, first_px, 6, (255, 190, 0), 2, cv2.LINE_AA)
    cv2.drawFrameAxes(vis, K, D, rvec, tvec, pitch * 3.0, 3)

    R, _ = cv2.Rodrigues(rvec)
    T_b2c = np.eye(4, dtype=np.float64)
    T_b2c[:3, :3] = R
    T_b2c[:3, 3] = tvec
    T_c2b = _invert_se3(T_b2c)

    cv2.putText(
        vis,
        f'OK 7x7(49) pitch={pitch:.2f}mm RMS={rms_px:.2f}px '
        f'center=({tvec[0]:.1f},{tvec[1]:.1f},{tvec[2]:.1f})mm',
        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (120, 255, 190), 2, cv2.LINE_AA,
    )
    ok_enc, enc = cv2.imencode('.jpg', vis, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    return {
        'detected': True,
        'board_type': 'circles_7x7',
        'corners': cols * rows,
        'rms_px': round(rms_px, 4),
        'gamma': used_variant,
        'rvec': [round(float(v), 6) for v in rvec],
        'tvec_mm': [round(float(v), 3) for v in tvec],
        'euler_board2cam_deg': _rot_to_euler_xyz_deg(R),
        'T_board2cam': T_b2c.tolist(),
        'T_cam2board': T_c2b.tolist(),
        'preview_jpeg': bytes(enc) if ok_enc else b'',
    }


def _euler_xyz_deg_to_rot(roll_deg, pitch_deg, yaw_deg):
    rx, ry, rz = np.deg2rad([float(roll_deg), float(pitch_deg), float(yaw_deg)])
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return Rz @ Ry @ Rx


def _rot_to_euler_xyz_deg(R):
    R = np.asarray(R, dtype=np.float64)
    sy = math.hypot(R[0, 0], R[1, 0])
    if sy > 1e-6:
        roll = math.atan2(R[2, 1], R[2, 2])
        pitch = math.atan2(-R[2, 0], sy)
        yaw = math.atan2(R[1, 0], R[0, 0])
    else:
        roll = math.atan2(-R[1, 2], R[1, 1])
        pitch = math.atan2(-R[2, 0], sy)
        yaw = 0.0
    return [round(math.degrees(roll), 3),
            round(math.degrees(pitch), 3),
            round(math.degrees(yaw), 3)]


def _pose6_to_matrix(x_mm, y_mm, z_mm, roll_deg, pitch_deg, yaw_deg):
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = _euler_xyz_deg_to_rot(roll_deg, pitch_deg, yaw_deg)
    T[:3, 3] = [float(x_mm), float(y_mm), float(z_mm)]
    return T


def _invert_se3(T):
    R = T[:3, :3]
    t = T[:3, 3]
    inv = np.eye(4, dtype=np.float64)
    inv[:3, :3] = R.T
    inv[:3, 3] = -(R.T @ t)
    return inv


def _rot_angle_deg(R):
    val = (float(np.trace(R)) - 1.0) * 0.5
    val = max(-1.0, min(1.0, val))
    return math.degrees(math.acos(val))


def _gamma_lut(gamma):
    inv = float(gamma)
    table = np.array([((i / 255.0) ** inv) * 255.0 for i in range(256)], dtype=np.uint8)
    return table


def _make_charuco_board(square_mm, marker_ratio=DEFAULT_MARKER_RATIO, legacy_pattern=True):
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    marker_mm = float(square_mm) * float(marker_ratio)
    board = cv2.aruco.CharucoBoard(
        (BOARD_SQUARES_X, BOARD_SQUARES_Y), float(square_mm), marker_mm, dictionary
    )
    if legacy_pattern and hasattr(board, 'setLegacyPattern'):
        board.setLegacyPattern(True)
    return board, dictionary


def detect_charuco_pose(bgr, *, K, D, square_mm=DEFAULT_SQUARE_MM,
                        marker_ratio=DEFAULT_MARKER_RATIO, legacy_pattern=True):
    """Detect 7x5 ChArUco corners (multi-gamma anti-bloom) and solve board PnP."""
    if bgr is None or bgr.ndim != 3 or bgr.shape[:2] != (480, 640):
        raise ValueError('expected 640x480 BGR image')
    if not (5.0 <= float(square_mm) <= 200.0):
        raise ValueError('square_mm must be within [5, 200] mm')
    if not (0.4 <= float(marker_ratio) <= 0.9):
        raise ValueError('marker_ratio must be within [0.4, 0.9]')

    board, _ = _make_charuco_board(square_mm, marker_ratio, legacy_pattern)
    detector = cv2.aruco.CharucoDetector(board)
    gray_raw = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    best = None
    for gamma in GAMMAS:
        gray = gray_raw if gamma == 1.0 else cv2.LUT(gray_raw, _gamma_lut(gamma))
        corners, ids, marker_corners, marker_ids = detector.detectBoard(gray)
        count = 0 if ids is None else int(len(ids))
        if count < MIN_CORNERS:
            continue
        obj_pts, img_pts = board.matchImagePoints(corners, ids)
        if obj_pts is None or len(obj_pts) < MIN_CORNERS:
            continue
        ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, D, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            continue
        proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, K, D)
        err = np.linalg.norm(proj.reshape(-1, 2) - img_pts.reshape(-1, 2), axis=1)
        rms_px = float(np.sqrt(np.mean(err ** 2)))
        score = (count, -rms_px)
        if best is None or score > best['score']:
            best = {
                'score': score,
                'gamma': float(gamma),
                'corners': corners,
                'ids': ids,
                'marker_corners': marker_corners,
                'marker_ids': marker_ids,
                'count': count,
                'rms_px': rms_px,
                'rvec': rvec.reshape(3),
                'tvec': tvec.reshape(3),
            }

    vis = bgr.copy()
    if best is None:
        cv2.putText(vis, 'ChArUco NOT FOUND (need >=6 corners)', (16, 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.72, (90, 110, 255), 2, cv2.LINE_AA)
        ok_enc, enc = cv2.imencode('.jpg', vis, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        return {
            'detected': False,
            'corners': 0,
            'rms_px': None,
            'gamma': None,
            'rvec': None,
            'tvec_mm': None,
            'T_board2cam': None,
            'T_cam2board': None,
            'preview_jpeg': bytes(enc) if ok_enc else b'',
        }

    # Draw markers, corners, and 50mm XYZ frame axes on preview
    if best['marker_ids'] is not None and len(best['marker_ids']) > 0:
        cv2.aruco.drawDetectedMarkers(vis, best['marker_corners'], best['marker_ids'])
    cv2.aruco.drawDetectedCornersCharuco(vis, best['corners'], best['ids'], (60, 240, 140))
    axis_len = float(square_mm) * 2.0
    cv2.drawFrameAxes(vis, K, D, best['rvec'], best['tvec'], axis_len, 3)

    R, _ = cv2.Rodrigues(best['rvec'])
    T_b2c = np.eye(4, dtype=np.float64)
    T_b2c[:3, :3] = R
    T_b2c[:3, 3] = best['tvec']
    T_c2b = _invert_se3(T_b2c)

    t = best['tvec']
    cv2.putText(
        vis,
        f'OK corners={best["count"]} RMS={best["rms_px"]:.2f}px g={best["gamma"]} '
        f't=({t[0]:.1f},{t[1]:.1f},{t[2]:.1f})mm',
        (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (120, 255, 190), 2, cv2.LINE_AA,
    )
    ok_enc, enc = cv2.imencode('.jpg', vis, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    return {
        'detected': True,
        'corners': best['count'],
        'rms_px': round(best['rms_px'], 4),
        'gamma': best['gamma'],
        'rvec': [round(float(v), 6) for v in best['rvec']],
        'tvec_mm': [round(float(v), 3) for v in best['tvec']],
        'euler_board2cam_deg': _rot_to_euler_xyz_deg(R),
        'T_board2cam': T_b2c.tolist(),
        'T_cam2board': T_c2b.tolist(),
        'preview_jpeg': bytes(enc) if ok_enc else b'',
    }


def _default_frame_fetcher(camera_base='http://127.0.0.1:8092'):
    opener = build_opener(ProxyHandler({}))

    def fetch():
        with opener.open(camera_base.rstrip('/') + '/status', timeout=3) as r:
            st = json.loads(r.read().decode('utf-8'))
        with opener.open(camera_base.rstrip('/') + '/frame', timeout=3) as r:
            jpeg = r.read(2 * 1024 * 1024)
        return {
            'jpeg': jpeg,
            'frame_id': st.get('frame_id'),
            'age_s': st.get('last_frame_age_s'),
            'last_error': st.get('last_error'),
        }

    return fetch


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--intrinsics', default=str(DEFAULT_INTRINSICS))
    parser.add_argument('--pairs-json', help='JSON with train/holdout cam_mm & base_mm pairs')
    args = parser.parse_args(argv)
    intr = load_intrinsics_640(args.intrinsics)
    out = {
        'intrinsics_valid': True,
        'image_size': list(intr['image_size']),
        'rms_px': round(intr['rms_px'], 4),
        'rotation_degrees': intr['rotation_degrees'],
    }
    if args.pairs_json:
        pairs = json.loads(Path(args.pairs_json).read_text(encoding='utf-8'))
        T = solve_rigid_transform_mm(pairs['train_cam_mm'], pairs['train_base_mm'])
        acc = evaluate_base_frame_accuracy(T, pairs['holdout_cam_mm'], pairs['holdout_base_mm'])
        out['T_cam2base_mm'] = T.tolist()
        out['accuracy_gate'] = acc
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
