"""Supervised 5-axis arm station business core (Eye-in-Hand HC070-3.75).

This is the pure-Python core behind the 8095 web UI, split out of the former
single-file ``arm_hand_eye_web.py``:

  * calibration pose capture, Tsai-Lenz solve + robust Huber-LM refinement and
    the stationary-board 2-3 mm gate;
  * click-height offset (``click_z_offset_mm``) re-projection, fingertip axial
    compensation (``tip_z_offset_mm``) and read-only +clearance hover preview;
  * supervised single-step grasp chain with a frozen per-frame plan and the
    structural ID 4 (wrist_roll) refusal;
  * read-only Plan-3 ``/api/cube-pose`` integration (8098 cubes -> base-plane
    theta -> orbit advice), always ``motion_enabled=False``.

Physical safety lives one layer down in ``calibration.arm_serial_session``: this
module can only ever reach the wire through that persistent armed session.
Nothing here imports ``c26_test_hub``; the shared 640x480 detection primitives
are imported from ``calibration.arm_hand_eye_tool``.
"""
from __future__ import annotations

import json
import math
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from calibration.arm_hand_eye_tool import (
    DEFAULT_CIRCLE_PITCH_MM,
    DEFAULT_EYE_IN_HAND,
    DEFAULT_INTRINSICS,
    DEFAULT_SQUARE_MM,
    EyeInHandKinematics,
    _default_frame_fetcher,
    _invert_se3,
    _rot_angle_deg,
    _rot_to_euler_xyz_deg,
    default_gripper_calibration,
    detect_charuco_pose,
    detect_circle_grid_pose,
    load_eye_in_hand_calibration,
    load_intrinsics_640,
    solve_hand_eye_tsai,
    validate_gripper_calibration,
)
from calibration.arm_serial_session import (
    DISABLED_CHANNEL,
    GRIPPER_CHANNEL,
    PWM_ABS_MAX,
    PWM_ABS_MIN,
    DemoSerialWire,
    SerialSession,
    assert_motion_channel,
    expect_reply,
    format_servo_frame,
    read_reply,
)
from visual_servo_nav.cube_yaw_estimator import (
    ALIGN_POSE_PWMS,
    SEARCH_POSE_PWMS,
    analyze_cube_scene,
)
from visual_servo_nav.hand_eye_bridge import (
    GRASP_SOLVERS,
    HandEyeGraspBridge,
    Onnx4DofPolicySolver,
    Onnx4DofV2PolicySolver,
    resolve_onnx_policy_path,
    resolve_onnx_v2_policy_path,
)

JOINT_ORDER = ('base_yaw', 'shoulder_pitch', 'elbow_pitch', 'wrist_pitch', 'wrist_roll', 'gripper')
JOINT_LABELS = {
    'base_yaw': '底座旋转 (base_yaw)',
    'shoulder_pitch': '大臂俯仰 (shoulder_pitch)',
    'elbow_pitch': '小臂俯仰 (elbow_pitch)',
    'wrist_pitch': '手腕俯仰 (wrist_pitch)',
    'wrist_roll': '手腕滚转 (wrist_roll)',
    'gripper': '夹爪开合 (gripper)',
}
# Nominal C26 link lengths in mm (matches five_dof_arm.py setup_kinematics(100,105,88,155))
LINK_MM = (100.0, 105.0, 88.0, 155.0)
# Supervised step-grasp contract (no unattended consecutive blind grasp).
GRASP_STEP_STAGES = ('pre_grasp', 'descend', 'close_gripper', 'lift', 'open_gripper')
GRASP_STEP_ORDER = {'pre_grasp': 0, 'descend': 1, 'close_gripper': 2, 'lift': 3,
                    'open_gripper': 4}
GRASP_STEP_MIN_DURATION_MS = 900
GRASP_STEP_MAX_DURATION_MS = 3000


def _rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1]], dtype=np.float64)


def _ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1]], dtype=np.float64)


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float64)


def _tz(d):
    T = np.eye(4, dtype=np.float64)
    T[2, 3] = float(d)
    return T


def forward_kinematics_mm(angles_deg):
    """Exact 4x4 SE(3) T_gripper2base (mm) matching five_dof_arm.py (+X fwd, +Y left, +Z up)."""
    if len(angles_deg) != 5 or any(not math.isfinite(float(a)) for a in angles_deg):
        raise ValueError('expected 5 finite joint angles in degrees')
    yaw, shoulder, elbow, wrist, roll = [math.radians(float(a)) for a in angles_deg]
    L0, L1, L2, L3 = LINK_MM
    return (
        _rz(yaw)
        @ _tz(L0)
        @ _ry(shoulder)
        @ _tz(L1)
        @ _ry(elbow)
        @ _tz(L2)
        @ _ry(wrist)
        @ _tz(L3)
        @ _rz(roll)
    )


def default_servo_config():
    """Safe default 5-axis servo calibration (270 deg ZX bus servos, ID 4 off).

    ``us_per_deg = 7.407`` is the verified local truth (2000 us over the 270 deg
    servo range).  The old ``11.111`` fallback was an unverified 180 deg
    assumption that silently stretched every commanded angle by 1.5x.

    ID 4 (``wrist_roll``) is permanently broken hardware: it is structurally
    disabled here so no default config can ever arm it.
    """
    return {
        'schema': 'c26-arm-servo-calib-v1',
        'verified_by_operator': False,
        'channels': {
            str(i): {
                'channel': i,
                'joint': JOINT_ORDER[i],
                'enabled': i != DISABLED_CHANNEL,
                'zero_pwm': 1500,
                'current_pwm': 1500,
                'sign': 1,
                'us_per_deg': 7.407,  # 270 deg servo: 2000 us / 270 deg
                'min_pwm': 900,
                'max_pwm': 2100,
            }
            for i in range(6)
        },
        # Persisted gripper open/close PWM + fingertip Z offset (shared with
        # visual_servo_nav.hand_eye_bridge through servo_calibration.json).
        'gripper': default_gripper_calibration(),
    }


def angles_deg_to_pwms(angles_by_joint, servo_cfg):
    """Convert joint angles (deg) to integer PWMs using calibrated zero/sign/scale & limits."""
    ch_map = {}
    for ch_s, spec in servo_cfg['channels'].items():
        joint = spec['joint']
        if joint not in angles_by_joint:
            continue
        ch = int(ch_s)
        if joint == 'gripper':
            pwm = int(round(float(angles_by_joint[joint])))
        else:
            deg = float(angles_by_joint[joint])
            if not math.isfinite(deg):
                raise ValueError(f'non-finite angle for {joint}')
            pwm = int(round(spec['zero_pwm'] + spec['sign'] * deg * float(spec['us_per_deg'])))
        lo, hi = int(spec['min_pwm']), int(spec['max_pwm'])
        if not (PWM_ABS_MIN <= lo <= pwm <= hi <= PWM_ABS_MAX):
            raise ValueError(
                f'{joint} (ID {ch}) 目标 PWM={pwm} 超出安全软限位 [{lo}, {hi}]'
            )
        ch_map[ch] = pwm
    return ch_map


def _refine_eye_in_hand_stationary_board(G_list, C_list, X_init, *, iters=25):
    """Pure-NumPy robust 6-DOF Levenberg-Marquardt refinement on stationary board."""
    X = np.asarray(X_init, dtype=np.float64).copy()
    B0 = G_list[0] @ X @ C_list[0]
    rv_x, _ = cv2.Rodrigues(X[:3, :3])
    rv_b, _ = cv2.Rodrigues(B0[:3, :3])
    p = np.concatenate([rv_x.ravel(), X[:3, 3], rv_b.ravel(), B0[:3, 3]])

    def residuals(vec):
        Rx, _ = cv2.Rodrigues(vec[0:3])
        tx = vec[3:6]
        Rb, _ = cv2.Rodrigues(vec[6:9])
        tb = vec[9:12]
        Xm = np.eye(4, dtype=np.float64)
        Xm[:3, :3] = Rx
        Xm[:3, 3] = tx
        out = np.empty(len(G_list) * 6, dtype=np.float64)
        for i, (G, C) in enumerate(zip(G_list, C_list)):
            P = G @ Xm @ C
            drv, _ = cv2.Rodrigues(Rb.T @ P[:3, :3])
            out[6 * i:6 * i + 3] = P[:3, 3] - tb
            out[6 * i + 3:6 * i + 6] = drv.ravel() * 100.0
        return out

    def huber_weights(r, delta=4.0):
        # Group per-sample 3D position norm & 3D rotation norm
        a = np.abs(r)
        return np.where(a <= delta, 1.0, delta / np.maximum(a, 1e-12))

    lam = 1e-3
    r = residuals(p)
    w = huber_weights(r)
    cost = float(np.sum(w * r * r))
    eps = 1e-6
    for _ in range(iters):
        J = np.empty((len(r), 12), dtype=np.float64)
        for j in range(12):
            dp = np.zeros(12, dtype=np.float64)
            dp[j] = eps
            J[:, j] = (residuals(p + dp) - r) / eps
        Jw = J * w[:, None]
        H = Jw.T @ J + lam * np.eye(12, dtype=np.float64)
        g = Jw.T @ r
        try:
            step = -np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        p_new = p + step
        r_new = residuals(p_new)
        w_new = huber_weights(r_new)
        cost_new = float(np.sum(w_new * r_new * r_new))
        if cost_new < cost:
            p, r, w, cost = p_new, r_new, w_new, cost_new
            lam = max(lam * 0.3, 1e-7)
            if float(np.linalg.norm(step)) < 1e-6:
                break
        else:
            lam = min(lam * 5.0, 1e6)

    Rx, _ = cv2.Rodrigues(p[0:3])
    X_ref = np.eye(4, dtype=np.float64)
    X_ref[:3, :3] = Rx
    X_ref[:3, 3] = p[3:6]
    return X_ref


def pwms_to_angles_deg(servo_cfg):
    """Compute current 5-axis joint angles (deg) from current_pwm and calibration."""
    out = {}
    for spec in servo_cfg['channels'].values():
        j = spec['joint']
        if j == 'gripper':
            out[j] = int(spec['current_pwm'])
        else:
            scale = float(spec['us_per_deg'])
            deg = (int(spec['current_pwm']) - int(spec['zero_pwm'])) / (int(spec['sign']) * scale)
            out[j] = round(deg, 2)
    return out


class ArmHandEyeController:
    """Supervised 5-axis servo controller + Eye-in-Hand HC070-3.75 calibrator."""

    def __init__(self, *, storage_root, wire_opener=None, hardware=False,
                 intrinsics_path=DEFAULT_INTRINSICS, frame_fetcher=None,
                 camera_base='http://127.0.0.1:8092', sleep_fn=time.sleep,
                 onnx_policy_path=None, detector_fetcher=None,
                 onnx_v2_policy_path=None):
        self.storage_root = Path(storage_root)
        self.storage_root.mkdir(parents=True, exist_ok=True)
        self.hardware = bool(hardware)
        self._open_wire = wire_opener or (lambda: DemoSerialWire())
        self._sleep = sleep_fn
        self._fetch = frame_fetcher or _default_frame_fetcher(camera_base)
        # Injected 8098 /detect fetcher (tests supply a double; None = real HTTP).
        self._detector_fetch = detector_fetcher
        self.intrinsics_path = Path(intrinsics_path)

        self._state_lock = threading.RLock()
        self._wire_lock = threading.RLock()
        self._move_lock = threading.Lock()
        self._stop_event = threading.Event()
        # One persistent STM32 session owns the wire lifetime, the $C26ARM!/$DST!
        # latch, >= 100 ms servo pacing, the 20 Hz zero-wheel heartbeat and the
        # structural ID 4 refusal.  The station core only validates and plans.
        self._session = SerialSession(
            self._open_wire,
            hardware=self.hardware,
            sleep_fn=lambda seconds: self._sleep(seconds),
            log_cmd=self._log_cmd,
            state_lock=self._state_lock,
            wire_lock=self._wire_lock,
            idle_timeout_s=600.0,
        )
        self.busy = False
        self.last_cmd_log = []

        self.servo_cfg = default_servo_config()
        self.gripper_cfg = default_gripper_calibration()
        self.gripper_cfg_error = None
        self._load_servo_cfg()

        self._intrinsics = None
        self._intrinsics_err = None
        try:
            self._intrinsics = load_intrinsics_640(self.intrinsics_path)
        except Exception as exc:  # noqa: BLE001
            self._intrinsics_err = str(exc)

        self.session_id = datetime.now(timezone.utc).strftime('eih_%Y%m%dT%H%M%SZ')
        self.board_type = 'circles_7x7'
        self.pitch_mm = DEFAULT_CIRCLE_PITCH_MM
        self.square_mm = DEFAULT_SQUARE_MM
        self.samples = []
        self.next_sample_id = 1
        self.latest_result = None
        self._last_det = None
        self._last_raw_jpeg = None
        self._last_preview_jpeg = None
        self._last_cube_preview_jpeg = None
        self._load_latest_session()

        # --- grasp solver stack (module 1): ONNX 4-DOF policy + step-grasp chain ---
        self.grasp_solver_path = resolve_onnx_policy_path(onnx_policy_path)
        self.grasp_solver_v2_path = resolve_onnx_v2_policy_path(onnx_v2_policy_path)
        self._onnx_solver = None
        self._onnx_v2_solver = None
        self._onnx_v2_error = None
        self._bridge = None
        self._bridge_error = None
        self._grasp_lock = threading.Lock()
        # Supervised step chain: frame_id -> last executed stage index + frozen plan.
        self._grasp_chain = {'frame_id': None, 'last_index': -1, 'log': [], 'plan': None}
        self._init_grasp_stack()

    def _init_grasp_stack(self):
        """Build the 4-DOF ONNX solvers + grasp bridge (never raises; reports status)."""
        try:
            self._onnx_solver = Onnx4DofPolicySolver(self.grasp_solver_path)
        except Exception as exc:  # noqa: BLE001 - a broken policy must not kill 8095
            self._onnx_solver = None
            self._bridge_error = f'ONNX solver init failed: {exc}'
        try:
            self._onnx_v2_solver = Onnx4DofV2PolicySolver(self.grasp_solver_v2_path)
        except Exception as exc:  # noqa: BLE001 - a broken v2 policy must not kill 8095
            self._onnx_v2_solver = None
            self._onnx_v2_error = f'ONNX v2 solver init failed: {exc}'

    def _grasp_bridge(self):
        """Lazily build (and cache) the HandEyeGraspBridge for the current calibration."""
        with self._state_lock:
            if self._bridge is not None:
                return self._bridge
        kin, calib, _ = self._kinematics()
        try:
            bridge = HandEyeGraspBridge(
                kin=kin, servo_calibration_path=self._servo_cfg_path(),
                onnx_policy=self._onnx_solver,
                onnx_v2_policy=self._onnx_v2_solver)
        except Exception as exc:  # noqa: BLE001
            self._bridge_error = f'{exc}'
            raise RuntimeError(f'抓取桥初始化失败：{exc}') from exc
        with self._state_lock:
            self._bridge = bridge
            self._bridge_error = None
        return bridge

    def reset_grasp_bridge(self):
        """Drop the cached bridge (after a re-calibration or a servo-config change)."""
        with self._state_lock:
            self._bridge = None
        if self._onnx_solver is None or self._onnx_v2_solver is None:
            self._init_grasp_stack()

    def _current_pose_pwms(self):
        with self._state_lock:
            return {int(k): int(v['current_pwm'])
                    for k, v in self.servo_cfg['channels'].items()}

    def solver_status(self):
        """Read-only solver availability report for the UI (never raises)."""
        with self._state_lock:
            solver = self._onnx_solver
            solver_v2 = self._onnx_v2_solver
            err = self._bridge_error
            err_v2 = self._onnx_v2_error
        status = {
            'solvers': list(GRASP_SOLVERS),
            'onnx': solver.status if solver is not None else {
                'available': False, 'load_error': err or 'ONNX solver not initialised',
                'path': str(self.grasp_solver_path)},
            'onnx_v2': solver_v2.status if solver_v2 is not None else {
                'available': False,
                'load_error': err_v2 or 'ONNX v2 solver not initialised',
                'path': str(self.grasp_solver_v2_path)},
            'bridge_error': err,
            'allowed_stages': list(GRASP_STEP_STAGES),
            'min_duration_ms': GRASP_STEP_MIN_DURATION_MS,
        }
        return status

    # --- persistence --------------------------------------------------
    def _servo_cfg_path(self):
        return self.storage_root / 'servo_calibration.json'

    def _load_servo_cfg(self):
        p = self._servo_cfg_path()
        if p.is_file():
            try:
                loaded = json.loads(p.read_text(encoding='utf-8'))
                if isinstance(loaded, dict) and isinstance(loaded.get('channels'), dict):
                    for ch_s, spec in loaded['channels'].items():
                        if isinstance(spec, dict) and 'enabled' not in spec:
                            spec['enabled'] = True
                    self.servo_cfg = loaded
            except (OSError, json.JSONDecodeError):
                pass
        # Gripper open/close PWM + tip Z offset: validated persisted block, with
        # documented defaults for legacy files. Corrupt values never silently drive
        # a grasp plan: they are surfaced in state() and replaced by defaults here;
        # HandEyeGraspBridge fails closed when it reads the same corrupt file.
        try:
            checked = validate_gripper_calibration(
                self.servo_cfg.get('gripper'), servo_cfg=self.servo_cfg)
            checked.pop('valid', None)
            self.gripper_cfg = checked
            self.gripper_cfg_error = None
        except ValueError as exc:
            self.gripper_cfg = default_gripper_calibration()
            self.gripper_cfg_error = str(exc)
        self.servo_cfg['gripper'] = dict(self.gripper_cfg)

    def _save_servo_cfg(self):
        self._servo_cfg_path().write_text(
            json.dumps(self.servo_cfg, indent=2, ensure_ascii=False), encoding='utf-8')

    def _session_dir(self):
        return self.storage_root / self.session_id

    def _save_session(self):
        sdir = self._session_dir()
        sdir.mkdir(parents=True, exist_ok=True)
        payload = {
            'schema': 'c26-eye-in-hand-session-v1',
            'session_id': self.session_id,
            'board_type': self.board_type,
            'pitch_mm': self.pitch_mm,
            'square_mm': self.square_mm,
            'next_sample_id': self.next_sample_id,
            'samples': self.samples,
            'latest_result': self.latest_result,
            'servo_calibration': self.servo_cfg,
        }
        (sdir / 'session.json').write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')
        if self.latest_result is not None:
            (sdir / 'eye_in_hand_result.json').write_text(
                json.dumps(self.latest_result, indent=2, ensure_ascii=False), encoding='utf-8')

    def _load_latest_session(self):
        cands = sorted(
            [p for p in self.storage_root.iterdir()
             if p.is_dir() and (p / 'session.json').is_file()],
            key=lambda p: p.stat().st_mtime, reverse=True,
        )
        if not cands:
            return
        try:
            d = json.loads((cands[0] / 'session.json').read_text(encoding='utf-8'))
            self.session_id = d.get('session_id', cands[0].name)
            self.board_type = d.get('board_type', 'circles_7x7')
            self.pitch_mm = float(d.get('pitch_mm', DEFAULT_CIRCLE_PITCH_MM))
            self.square_mm = float(d.get('square_mm', DEFAULT_SQUARE_MM))
            self.samples = list(d.get('samples', []))
            self.next_sample_id = int(d.get('next_sample_id', len(self.samples) + 1))
            self.latest_result = d.get('latest_result')
        except (OSError, json.JSONDecodeError, ValueError, TypeError):
            pass

    # --- safety & persistent STM32 session -------------------------------
    @property
    def unlocked(self):
        return self._session.unlocked

    @unlocked.setter
    def unlocked(self, value):
        self._session.unlocked = bool(value)

    @property
    def unlock_token(self):
        return self._session.unlock_token

    @unlock_token.setter
    def unlock_token(self, value):
        self._session.unlock_token = value

    @property
    def status_msg(self):
        return self._session.status_msg

    @status_msg.setter
    def status_msg(self, value):
        self._session.status_msg = value

    @property
    def idle_timeout_s(self):
        return self._session.idle_timeout_s

    @idle_timeout_s.setter
    def idle_timeout_s(self, value):
        self._session.idle_timeout_s = float(value)

    @property
    def _active_wire(self):
        return self._session.active_wire

    @staticmethod
    def _read_reply(wire, expected, timeout_s=0.35):
        return read_reply(wire, expected, timeout_s=timeout_s)

    @classmethod
    def _expect_reply(cls, wire, expected, timeout_s=0.35):
        return expect_reply(wire, expected, timeout_s=timeout_s)

    def _log_cmd(self, msg):
        ts = time.strftime('%H:%M:%S')
        line = f'[{ts}] {msg}'
        with self._state_lock:
            self.last_cmd_log = (self.last_cmd_log + [line])[-25:]
        print(line, file=sys.stderr, flush=True)

    def read_diag(self):
        """Read-only $C26DIAG! query without arming or moving anything."""
        return {'diag': self._session.read_diag(), 'state': self.state()}

    def unlock(self, *, onsite_confirmed):
        """Open one persistent armed STM32 session (20 Hz zero-wheel heartbeat)."""
        result = self._session.unlock(onsite_confirmed=onsite_confirmed)
        self._stop_event.clear()
        return result

    def estop(self):
        """Cancel any move, latch $DST!, forget the frozen grasp chain and lock."""
        self._stop_event.set()
        with self._state_lock:
            self._grasp_chain = {'frame_id': None, 'last_index': -1, 'log': [], 'plan': None}
        self._session.estop()
        return self.state()

    def update_servo_cfg(self, channels_update, *, verified_by_operator=None):
        with self._state_lock:
            if not isinstance(channels_update, dict):
                raise ValueError('channels dict required')
            seen_joints = []
            new_channels = {}
            for ch_s in ('0', '1', '2', '3', '4', '5'):
                base = dict(self.servo_cfg['channels'][ch_s])
                upd = channels_update.get(ch_s) or {}
                joint = str(upd.get('joint', base['joint']))
                if joint not in JOINT_ORDER:
                    raise ValueError(f'invalid joint name: {joint}')
                seen_joints.append(joint)
                zero = int(upd.get('zero_pwm', base['zero_pwm']))
                lo = int(upd.get('min_pwm', base['min_pwm']))
                hi = int(upd.get('max_pwm', base['max_pwm']))
                cur = int(upd.get('current_pwm', base['current_pwm']))
                sign = int(upd.get('sign', base['sign']))
                scale = float(upd.get('us_per_deg', base['us_per_deg']))
                if sign not in (-1, 1):
                    raise ValueError(f'ID {ch_s} sign must be +1 or -1')
                if not (PWM_ABS_MIN <= lo < hi <= PWM_ABS_MAX):
                    raise ValueError(f'ID {ch_s} soft limits must satisfy 500 <= min < max <= 2500')
                if not (lo <= zero <= hi):
                    raise ValueError(f'ID {ch_s} zero_pwm ({zero}) must be inside [{lo}, {hi}]')
                if not (4.0 <= scale <= 25.0):
                    raise ValueError(f'ID {ch_s} us_per_deg must be within [4, 25]')
                cur = max(lo, min(hi, cur))
                new_channels[ch_s] = {
                    'channel': int(ch_s), 'joint': joint,
                    'enabled': bool(upd.get('enabled', base.get('enabled', True))),
                    'zero_pwm': zero,
                    'current_pwm': cur, 'sign': sign, 'us_per_deg': round(scale, 4),
                    'min_pwm': lo, 'max_pwm': hi,
                }
            if len(set(seen_joints)) != 6:
                raise ValueError('0–5 号舵机对应的 6 个关节不能重复')
            self.servo_cfg['channels'] = new_channels
            if verified_by_operator is not None:
                self.servo_cfg['verified_by_operator'] = bool(verified_by_operator)
            self._save_servo_cfg()
            return self.state()

    def update_gripper_cfg(self, update):
        """Persist gripper open/close PWM + fingertip Z offset into servo_calibration.json.

        Read back by ``visual_servo_nav.hand_eye_bridge.HandEyeGraspBridge`` so the
        supervised station and the visual-servo grasp planner share one calibration.
        """
        with self._state_lock:
            if not isinstance(update, dict) or not update:
                raise ValueError('夹爪参数更新必须是非空 dict（open_pwm/close_pwm/tip_z_offset_mm）')
            unknown = set(update) - {'schema', 'open_pwm', 'close_pwm', 'tip_z_offset_mm'}
            if unknown:
                raise ValueError(f'未知夹爪参数: {sorted(unknown)}')
            merged = dict(self.gripper_cfg)
            merged.update(update)
            checked = validate_gripper_calibration(merged, servo_cfg=self.servo_cfg)
            checked.pop('valid', None)
            self.gripper_cfg = checked
            self.gripper_cfg_error = None
            self.servo_cfg['gripper'] = dict(checked)
            self._save_servo_cfg()
            self._log_cmd(
                f'GRIPPER CFG -> open={checked["open_pwm"]} close={checked["close_pwm"]} '
                f'tip_z_offset={checked["tip_z_offset_mm"]} mm')
            return self.state()

    def move_servos_pwm(self, targets_ch_pwm, *, duration_ms=800, unlock_token=None):
        """Send bounded servo moves over the persistent armed session (no MCU reset / no mid-move PDST)."""
        with self._state_lock:
            if not self.unlocked or not unlock_token or unlock_token != self.unlock_token:
                raise PermissionError('舵机未解锁，请先勾选安全确认并点击“解锁舵机控制”')
            if not isinstance(targets_ch_pwm, dict) or not targets_ch_pwm:
                raise ValueError('至少指定一个舵机目标 PWM')
            dur = int(duration_ms)
            if not (200 <= dur <= 3000):
                raise ValueError('移动时间 duration_ms 必须在 200..3000 ms 之间')
            validated = {}
            for k, v in targets_ch_pwm.items():
                ch = int(k)
                pwm = int(round(float(v)))
                if str(ch) not in self.servo_cfg['channels']:
                    raise ValueError(f'非法舵机通道 {ch}')
                spec = self.servo_cfg['channels'][str(ch)]
                if not spec.get('enabled', True):
                    raise ValueError(f'通道 {ch} ({spec["joint"]}) 已禁用，不会发送串口指令')
                lo, hi = int(spec['min_pwm']), int(spec['max_pwm'])
                if not (PWM_ABS_MIN <= lo <= pwm <= hi <= PWM_ABS_MAX):
                    raise ValueError(f'通道 {ch} ({spec["joint"]}) PWM={pwm} 超出软限位 [{lo}, {hi}]')
                validated[ch] = pwm
            self._session.touch()

        if not self._move_lock.acquire(blocking=False):
            raise ValueError('上一次机械臂移动尚未结束，请稍候')
        try:
            with self._state_lock:
                self.busy = True
                self._stop_event.clear()

            # Individual #xxxPxxxxTxxxx! frames, re-validated and paced >= 100 ms by
            # the persistent session, so the STM32 4-slot UART queue never overflows.
            parts = [format_servo_frame(ch, pwm, dur) for ch, pwm in sorted(validated.items())]
            self._session.send_servo_frames(parts)

            # Interruptible settle wait (keepalive thread maintains zero-wheel heartbeat!)
            wait_s = (dur / 1000.0) + 0.12 if self.hardware else 0.02
            end = time.monotonic() + wait_s
            aborted = False
            while time.monotonic() < end:
                if self._stop_event.is_set():
                    aborted = True
                    break
                self._sleep(min(0.02, max(0.0, end - time.monotonic())))

            if aborted:
                raise ValueError('移动过程中触发急停，已立即发送 $DST! 并锁定')

            cmd_str = ' '.join(parts)
            with self._state_lock:
                for ch, pwm in validated.items():
                    self.servo_cfg['channels'][str(ch)]['current_pwm'] = pwm
                self._session.touch()
                self._save_servo_cfg()
                self.status_msg = f'已发送 {cmd_str}（保持解锁，可直接继续调下一组姿态）'
                self._log_cmd(f'MOVE -> {cmd_str}')
                return {'moved': validated, 'command': cmd_str, 'state': self.state()}
        finally:
            with self._state_lock:
                self.busy = False
            self._move_lock.release()

    def move_angles_deg(self, angles_by_joint, *, duration_ms=1000, unlock_token=None, force_all=False):
        with self._state_lock:
            enabled_angles = {}
            for j, val in angles_by_joint.items():
                spec = next((c for c in self.servo_cfg['channels'].values() if c['joint'] == j), None)
                if spec is not None and not spec.get('enabled', True):
                    continue
                enabled_angles[j] = val
            targets = angles_deg_to_pwms(enabled_angles, self.servo_cfg)
            if not targets:
                raise ValueError('所选关节均已禁用，没有可发送的舵机指令')
            if not force_all:
                changed = {
                    ch: pwm for ch, pwm in targets.items()
                    if int(self.servo_cfg['channels'][str(ch)]['current_pwm']) != pwm
                }
                if changed:
                    targets = changed
        return self.move_servos_pwm(targets, duration_ms=duration_ms, unlock_token=unlock_token)

    # --- vision + eye-in-hand calibration -----------------------------
    def current_fk(self):
        angles = pwms_to_angles_deg(self.servo_cfg)
        a5 = [angles[j] for j in JOINT_ORDER[:5]]
        T = forward_kinematics_mm(a5)
        return {
            'angles_deg': angles,
            'xyz_mm': [round(float(v), 2) for v in T[:3, 3]],
            'rpy_deg': _rot_to_euler_xyz_deg(T[:3, :3]),
            'T_gripper2base_mm': T.tolist(),
        }

    def detect_board(self, *, board_type=None, pitch_mm=None, square_mm=None):
        with self._state_lock:
            if self._intrinsics is None:
                raise RuntimeError(f'640 intrinsics unavailable: {self._intrinsics_err}')
            if board_type in ('circles_7x7', 'charuco_7x5'):
                self.board_type = board_type
            if pitch_mm is not None:
                self.pitch_mm = float(pitch_mm)
            if square_mm is not None:
                self.square_mm = float(square_mm)
            bt, pm, sq = self.board_type, self.pitch_mm, self.square_mm

        cap = self._fetch()
        jpeg = cap.get('jpeg') or b''
        bgr = cv2.imdecode(np.frombuffer(bytes(jpeg), np.uint8), cv2.IMREAD_COLOR)
        if bgr is None or bgr.shape[:2] != (480, 640):
            raise RuntimeError('camera did not return a valid 640x480 JPEG')

        if bt == 'circles_7x7':
            det = detect_circle_grid_pose(bgr, K=self._intrinsics['K'], D=self._intrinsics['D'], pitch_mm=pm)
            det['pitch_mm'] = pm
        else:
            det = detect_charuco_pose(bgr, K=self._intrinsics['K'], D=self._intrinsics['D'], square_mm=sq)
            det['board_type'] = 'charuco_7x5'
            det['square_mm'] = sq
        preview = det.pop('preview_jpeg')
        det['frame_id'] = cap.get('frame_id')
        det['frame_age_s'] = cap.get('age_s')
        with self._state_lock:
            self._last_det = dict(det)
            self._last_raw_jpeg = bytes(jpeg)
            self._last_preview_jpeg = bytes(preview)
        return det

    def record_sample(self, *, note='', redetect=True):
        if redetect or self._last_det is None:
            self.detect_board()
        with self._state_lock:
            det = self._last_det
            if not det or not det.get('detected'):
                raise ValueError('当前帧未检测到完整的标定板（HC070-3.75 需完整露出 7×7=49 圆点），请微调机械臂姿态后重试')
            fk = self.current_fk()
            sid = self.next_sample_id
            self.next_sample_id += 1
            frame_rel = None
            if self._last_raw_jpeg:
                fdir = self._session_dir() / 'frames'
                fdir.mkdir(parents=True, exist_ok=True)
                fname = f'pose_{sid:03d}.jpg'
                (fdir / fname).write_bytes(self._last_raw_jpeg)
                frame_rel = f'frames/{fname}'
            pwms = {ch: int(spec['current_pwm']) for ch, spec in self.servo_cfg['channels'].items()}
            row = {
                'id': sid,
                'frame_id': det.get('frame_id'),
                'board_type': det.get('board_type'),
                'corners': det['corners'],
                'rms_px': det['rms_px'],
                'cam_tvec_mm': list(det['tvec_mm']),
                'T_board2cam': det['T_board2cam'],
                'angles_deg': fk['angles_deg'],
                'pwms': pwms,
                'gripper_xyz_mm': fk['xyz_mm'],
                'gripper_rpy_deg': fk['rpy_deg'],
                'T_gripper2base': fk['T_gripper2base_mm'],
                'note': str(note or '')[:120],
                'frame_file': frame_rel,
                'timestamp_utc': datetime.now(timezone.utc).isoformat(),
            }
            self.samples.append(row)
            self._save_session()
            return {'sample': row, 'state': self.state()}

    def delete_sample(self, sample_id):
        with self._state_lock:
            sid = int(sample_id)
            before = len(self.samples)
            self.samples = [s for s in self.samples if s['id'] != sid]
            if len(self.samples) == before:
                raise ValueError(f'sample {sid} not found')
            self._save_session()
            return self.state()

    def reset_session(self):
        with self._state_lock:
            self.session_id = datetime.now(timezone.utc).strftime('eih_%Y%m%dT%H%M%SZ')
            self.samples = []
            self.next_sample_id = 1
            self.latest_result = None
            self._save_session()
            return self.state()

    def solve_eye_in_hand(self):
        with self._state_lock:
            if len(self.samples) < 4:
                raise ValueError('眼在手上 Tsai-Lenz 标定至少需要 4 组不同旋转姿态的样本（建议 8–12 组）')
            # Recompute FK from saved raw PWMs using current Tab ① servo_cfg so
            # fixing sign/zero/scale in Tab ① immediately applies without re-capturing.
            G_list = []
            for r in self.samples:
                if isinstance(r.get('pwms'), dict) and r['pwms']:
                    ang_map = {}
                    for ch_s, spec in self.servo_cfg['channels'].items():
                        j = spec['joint']
                        pwm_v = int(r['pwms'].get(ch_s, spec['current_pwm']))
                        if j == 'gripper':
                            ang_map[j] = pwm_v
                        else:
                            if not spec.get('enabled', True):
                                ang_map[j] = 0.0
                            else:
                                ang_map[j] = round(
                                    (pwm_v - int(spec['zero_pwm'])) / (int(spec['sign']) * float(spec['us_per_deg'])),
                                    2,
                                )
                    a5 = [ang_map[j] for j in JOINT_ORDER[:5]]
                    G = forward_kinematics_mm(a5)
                    r['angles_deg'] = ang_map
                    r['gripper_xyz_mm'] = [round(float(v), 2) for v in G[:3, 3]]
                    r['gripper_rpy_deg'] = _rot_to_euler_xyz_deg(G[:3, :3])
                    r['T_gripper2base'] = G.tolist()
                    G_list.append(G)
                else:
                    G_list.append(np.asarray(r['T_gripper2base'], dtype=np.float64))
            C_list = [np.asarray(r['T_board2cam'], dtype=np.float64) for r in self.samples]
            X_init = solve_hand_eye_tsai(G_list, C_list)
            X = _refine_eye_in_hand_stationary_board(G_list, C_list, X_init)

            # 1) Pairwise AX = XB residuals
            ax_trans, ax_rot = [], []
            for i in range(len(G_list) - 1):
                A = _invert_se3(G_list[i]) @ G_list[i + 1]
                B = C_list[i] @ _invert_se3(C_list[i + 1])
                AX, XB = A @ X, X @ B
                ax_trans.append(float(np.linalg.norm(AX[:3, 3] - XB[:3, 3])))
                ax_rot.append(_rot_angle_deg(AX[:3, :3].T @ XB[:3, :3]))

            # 2) Stationary-board base-frame stability gate (the real 2-3 mm check!):
            #    For a fixed board on the desk, T_g2b_i @ X @ T_b2c_i should predict
            #    the exact same 3D board origin across ALL arm poses!
            board_pts_base = np.array([(G @ X @ C)[:3, 3] for G, C in zip(G_list, C_list)], dtype=np.float64)
            mean_board_pt = board_pts_base.mean(axis=0)
            pt_errs = np.linalg.norm(board_pts_base - mean_board_pt, axis=1)
            med_err = float(np.median(pt_errs))
            p95_err = float(np.percentile(pt_errs, 95))
            max_err = float(np.max(pt_errs))
            per_sample = [
                {'id': r['id'], 'err_mm': round(float(e), 3),
                 'pred_board_base_mm': [round(float(v), 2) for v in pt]}
                for r, e, pt in zip(self.samples, pt_errs, board_pts_base)
            ]
            passed_2_3mm = (med_err <= 2.0) and (max_err <= 3.0)

            res = {
                'schema': 'c26-eye-in-hand-result-v1',
                'session_id': self.session_id,
                'solved_at_utc': datetime.now(timezone.utc).isoformat(),
                'board_type': self.board_type,
                'pitch_mm': self.pitch_mm,
                'samples': len(self.samples),
                'T_cam2gripper_mm': X.tolist(),
                'translation_mm': [round(float(v), 3) for v in X[:3, 3]],
                'euler_xyz_deg': _rot_to_euler_xyz_deg(X[:3, :3]),
                'ax_xb_consistency': {
                    'pairs': len(ax_trans),
                    'median_trans_err_mm': round(float(np.median(ax_trans)), 3),
                    'max_trans_err_mm': round(float(np.max(ax_trans)), 3),
                    'median_rot_err_deg': round(float(np.median(ax_rot)), 3),
                    'max_rot_err_deg': round(float(np.max(ax_rot)), 3),
                },
                'stationary_board_gate': {
                    'mean_board_base_mm': [round(float(v), 2) for v in mean_board_pt],
                    'median_err_mm': round(med_err, 3),
                    'p95_err_mm': round(p95_err, 3),
                    'max_err_mm': round(max_err, 3),
                    'gate_median_mm': 2.0,
                    'gate_max_mm': 3.0,
                    'passed': bool(passed_2_3mm),
                    'per_sample': per_sample,
                },
                'servo_calibration': self.servo_cfg,
                'link_lengths_mm': list(LINK_MM),
            }
            self.latest_result = res
            self._save_session()
            return res

    def state(self):
        with self._state_lock:
            intr = ({'loaded': True, 'rms_px': round(self._intrinsics['rms_px'], 4),
                     'image_size': list(self._intrinsics['image_size'])}
                    if self._intrinsics else {'loaded': False, 'error': self._intrinsics_err})
            return {
                'hardware_mode': self.hardware,
                'unlocked': self.unlocked,
                'busy': self.busy,
                'status_msg': self.status_msg,
                'last_cmd_log': list(self.last_cmd_log),
                'session_id': self.session_id,
                'board_type': self.board_type,
                'pitch_mm': self.pitch_mm,
                'intrinsics': intr,
                'servo_cfg': self.servo_cfg,
                'gripper_cfg': dict(self.gripper_cfg),
                'gripper_cfg_error': self.gripper_cfg_error,
                'desk_z_mm': round(self._desk_z_mm(), 2),
                'fk': self.current_fk(),
                'samples': list(self.samples),
                'latest_detection': self._last_det,
                'latest_result': self.latest_result,
                'grasp_solver': self.solver_status(),
                'grasp_chain': {
                    'frame_id': self._grasp_chain['frame_id'],
                    'last_index': self._grasp_chain['last_index'],
                    'executed': [row['stage'] for row in self._grasp_chain['log']],
                    'allowed_stages': list(GRASP_STEP_STAGES),
                },
            }

    def preview_jpeg(self):
        with self._state_lock:
            return self._last_preview_jpeg

    def cube_preview_jpeg(self):
        with self._state_lock:
            return self._last_cube_preview_jpeg

    def cube_pose_preview(self, *, color='any', model='grasp320',
                          allow_hsv_fallback=False, click_z_offset_mm=None,
                          orbit_trigger_deg=20.0, target_grasp_x_mm=170.0):
        """Read-only Plan-3 preview: 8098 cubes -> base-plane theta -> orbit advice.

        Strictly observational: it grabs one camera frame and reads the persisted servo
        calibration, but never opens/uses the arm wire, never requires an unlock token
        and never emits a servo, $C26ARM! or $Car: frame. A dead 8098 is reported inside
        the payload (ok=False + reason) instead of raising.
        """
        if color not in ('red', 'blue', 'any'):
            raise ValueError('color must be red, blue or any')
        if model not in ('grasp320', 'search640'):
            raise ValueError('model must be grasp320 or search640')
        offset = 30.0 if click_z_offset_mm is None else float(click_z_offset_mm)
        if not math.isfinite(offset) or not -50.0 <= offset <= 300.0:
            raise ValueError('click_z_offset_mm must be within -50..300 mm')
        cap = self._fetch()
        jpeg = cap.get('jpeg') or b''
        bgr = cv2.imdecode(np.frombuffer(bytes(jpeg), np.uint8), cv2.IMREAD_COLOR)
        if bgr is None or bgr.shape[:2] != (480, 640):
            raise RuntimeError('camera did not return a valid 640x480 JPEG')
        kin, _calib, cur_pwms = self._kinematics()
        desk_z = float(self._desk_z_mm())
        plane_z = desk_z + offset
        scene = analyze_cube_scene(
            bgr, cur_pwms, kin,
            fetch=self._detector_fetch, model=model, color=color,
            allow_hsv_fallback=bool(allow_hsv_fallback),
            plane_z_mm=plane_z, object_height_mm=offset,
            image_size=(640, 480),
            orbit_trigger_deg=float(orbit_trigger_deg),
            target_grasp_x_mm=float(target_grasp_x_mm),
        )
        overlay = scene.pop('overlay_bgr')
        encoded, buffer = cv2.imencode('.jpg', overlay, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        preview_ok = bool(encoded)
        with self._state_lock:
            if preview_ok:
                self._last_cube_preview_jpeg = bytes(buffer.tobytes())
            arm_pwms = {str(ch): int(spec['current_pwm'])
                        for ch, spec in self.servo_cfg['channels'].items()}
        result = dict(scene)
        result.update({
            'ok': True,
            'frame_id': cap.get('frame_id'),
            'frame_age_s': cap.get('age_s'),
            'desk_z_mm': round(desk_z, 2),
            'plane_z_mm': round(plane_z, 2),
            'click_z_offset_mm': round(offset, 2),
            'arm_pose_pwms': arm_pwms,
            'observation_poses': {'search': dict(SEARCH_POSE_PWMS),
                                  'align': dict(ALIGN_POSE_PWMS)},
            'preview_available': preview_ok,
            'motion_enabled': False,
            'hardware_io': False,
            'hardware_qualified': False,
        })
        return result

    def _desk_z_mm(self):
        """Verified desk plane Z in the arm base frame (from the accepted calibration)."""
        mb = ((self.latest_result or {}).get('stationary_board_gate') or {}).get(
            'mean_board_base_mm')
        if isinstance(mb, (list, tuple)) and len(mb) == 3:
            return float(mb[2])
        return -79.4

    def _kinematics(self):
        """Build EyeInHandKinematics from the latest solved calibration (or the archived one)."""
        with self._state_lock:
            if self._intrinsics is None:
                raise RuntimeError(f'640 intrinsics unavailable: {self._intrinsics_err}')
            if self.latest_result and self.latest_result.get('T_cam2gripper_mm'):
                res = self.latest_result
                gate = res.get('stationary_board_gate') or {}
                calib = {
                    'session_id': res.get('session_id', self.session_id),
                    'T_cam2gripper_mm': np.asarray(res['T_cam2gripper_mm'], dtype=np.float64),
                    'link_lengths_mm': tuple(res.get('link_lengths_mm') or LINK_MM),
                    'servo_calibration': self.servo_cfg,
                    'stationary_board_gate': gate,
                    'desk_z_mm': self._desk_z_mm(),
                }
            else:
                calib = load_eye_in_hand_calibration(DEFAULT_EYE_IN_HAND, require_passed=True)
            intrinsics = self._intrinsics
            cur_pwms = {int(k): int(v['current_pwm']) for k, v in self.servo_cfg['channels'].items()}
        return EyeInHandKinematics(calib=calib, intrinsics=intrinsics), calib, cur_pwms

    @staticmethod
    def _validate_hover_clearance(clearance_mm):
        """Safety margin above the clicked plane: at least 30 mm, at most 300 mm."""
        if type(clearance_mm) not in (int, float) or isinstance(clearance_mm, bool) \
                or not math.isfinite(float(clearance_mm)):
            raise ValueError('悬停安全余量必须是有限数值（>= 30 mm）')
        clr = float(clearance_mm)
        if clr < 30.0 or clr > 300.0:
            raise ValueError('悬停安全余量必须 >= 30 mm 且 <= 300 mm')
        return clr

    @staticmethod
    def _validate_z_value(val, *, label, lo, hi):
        if type(val) not in (int, float) or isinstance(val, bool) \
                or not math.isfinite(float(val)):
            raise ValueError(f'{label}必须是有限数值（[{lo:.0f}, {hi:.0f}] mm）')
        num = float(val)
        if num < lo or num > hi:
            raise ValueError(f'{label}必须在 [{lo:.0f}, {hi:.0f}] mm 范围内')
        return num

    def _resolve_target_planes(self, *, plane_z_mm=None, click_z_offset_mm=None,
                               grasp_z_mm=None, grasp_z_offset_mm=None):
        """Resolve absolute click projection plane Z and grasp waist Z in arm base frame.

        Accepts either absolute ``plane_z_mm``/``grasp_z_mm`` or desk-relative offsets
        ``click_z_offset_mm``/``grasp_z_offset_mm`` (relative to verified ``desk_z_mm``).
        Leaving all arguments None preserves existing defaults (desk plane for click/hover,
        ``desk_z + 15 mm`` for grasp planning).
        """
        desk_z = self._desk_z_mm()
        if plane_z_mm is not None:
            resolved_plane = self._validate_z_value(
                plane_z_mm, label='投影平面 plane_z_mm ', lo=-250.0, hi=350.0)
        elif click_z_offset_mm is not None:
            off = self._validate_z_value(
                click_z_offset_mm, label='点击面高度偏移 click_z_offset_mm ', lo=-50.0, hi=300.0)
            resolved_plane = round(desk_z + off, 3)
        else:
            resolved_plane = None

        if grasp_z_mm is not None:
            resolved_grasp = self._validate_z_value(
                grasp_z_mm, label='抓心高度 grasp_z_mm ', lo=-250.0, hi=350.0)
        elif grasp_z_offset_mm is not None:
            off = self._validate_z_value(
                grasp_z_offset_mm, label='抓心高度偏移 grasp_z_offset_mm ', lo=-50.0, hi=300.0)
            resolved_grasp = round(desk_z + off, 3)
        else:
            resolved_grasp = None

        return resolved_plane, resolved_grasp

    @staticmethod
    def _validate_preferred_pitch(preferred_pitch_deg):
        """Downward gripper pitch preference in deg (180 = vertical 90 deg to ground)."""
        if preferred_pitch_deg is None:
            return 180.0
        if type(preferred_pitch_deg) not in (int, float) or isinstance(preferred_pitch_deg, bool) \
                or not math.isfinite(float(preferred_pitch_deg)):
            raise ValueError('下探倾角 preferred_pitch_deg 必须是有限数值（115–185°）')
        deg = float(preferred_pitch_deg)
        if deg < 115.0 or deg > 185.0:
            raise ValueError('下探倾角 preferred_pitch_deg 必须在 [115, 185]° 范围内')
        return deg

    def pixel_to_base_preview(self, u_px, v_px, *, plane_z_mm=None, image_size=(640, 480),
                              clearance_mm=None, compare_solvers=False,
                              click_z_offset_mm=None, grasp_z_mm=None,
                              grasp_z_offset_mm=None, preferred_pitch_deg=None):
        """Read-only 3D localization & 4-axis IK preview for a clicked camera pixel.

        With ``clearance_mm`` the response also previews the supervised hover waypoint
        directly above the clicked point (``z_plane + clearance_mm``) together with its
        4-axis IK reachability.  With ``compare_solvers=True`` the response additionally
        carries the read-only analytic-IK vs ONNX-4DOF comparison for the same click.
        Nothing is ever commanded here (``motion_enabled`` is always False and no serial
        frame is written).
        """
        resolved_plane, resolved_grasp = self._resolve_target_planes(
            plane_z_mm=plane_z_mm, click_z_offset_mm=click_z_offset_mm,
            grasp_z_mm=grasp_z_mm, grasp_z_offset_mm=grasp_z_offset_mm)
        pref_pitch = self._validate_preferred_pitch(preferred_pitch_deg)
        tip_off = float(self.gripper_cfg['tip_z_offset_mm'])
        kin, calib, cur_pwms = self._kinematics()
        proj = kin.pixel_to_base_on_plane_mm(
            float(u_px), float(v_px), cur_pwms, plane_z_mm=resolved_plane, image_size=image_size
        )
        ik = kin.solve_4axis_ik_pwms(
            proj['base_xyz_mm'], preferred_pitch_deg=pref_pitch,
            tip_axial_offset_mm=tip_off)
        out = {
            'motion_enabled': False,
            'calibration_session_id': calib.get('session_id'),
            'desk_z_mm': round(self._desk_z_mm(), 2),
            'clicked_pixel': [round(float(u_px), 2), round(float(v_px), 2)],
            'localized_base_xyz_mm': proj['base_xyz_mm'],
            'plane_z_mm': proj['plane_z_mm'],
            'grasp_z_mm': resolved_grasp,
            'preferred_pitch_deg': pref_pitch,
            'tip_z_offset_mm': tip_off,
            'projection': proj,
            'ik_preview': ik,
        }
        if clearance_mm is not None:
            clr = self._validate_hover_clearance(clearance_mm)
            x, y, z = proj['base_xyz_mm']
            hover_xyz = [float(x), float(y), float(z) + clr]
            hover_ik = kin.solve_4axis_ik_pwms(
                hover_xyz, preferred_pitch_deg=pref_pitch,
                tip_axial_offset_mm=tip_off)
            out['clearance_mm'] = clr
            out['hover_target_xyz_mm'] = [round(v, 2) for v in hover_xyz]
            out['hover_ik'] = hover_ik
        if compare_solvers:
            try:
                cmp_res = self.solver_comparison_preview(
                    plane_z_mm=resolved_plane, grasp_z_mm=resolved_grasp,
                    preferred_pitch_deg=pref_pitch,
                    image_size=image_size,
                    detection_xy=(float(u_px), float(v_px)))
                out['solver_comparison'] = cmp_res['solver_comparison']
                out['solver_status'] = self.solver_status()
                out['localized_base_xyz_mm'] = cmp_res['localized_base_xyz_mm']
                out['grasp_z_mm'] = cmp_res.get('grasp_z_mm')
            except Exception as exc:  # noqa: BLE001 - comparison is advisory, never blocks
                out['solver_comparison'] = {
                    'analytic': {'reachable': bool(ik.get('reachable'))},
                    'onnx': {'available': False, 'reason': f'对比预览失败：{exc}'},
                }
        return out

    def plan_hover_above_click(self, u_px, v_px, *, clearance_mm=50.0, image_size=(640, 480),
                               plane_z_mm=None, click_z_offset_mm=None,
                               preferred_pitch_deg=None):
        """Read-only +clearance hover plan with full 4-axis reachability/limit checks.

        Raises ``ValueError`` (fail closed) when the hover waypoint is outside the
        verified 4-axis reach or the [900, 2100] soft limits, so the caller can never
        execute an unvalidated move.  The returned PWM map only ever contains live
        channels 0..3 (broken wrist-roll ID 4 is structurally excluded).
        """
        clr = self._validate_hover_clearance(clearance_mm)
        preview = self.pixel_to_base_preview(
            u_px, v_px, plane_z_mm=plane_z_mm, click_z_offset_mm=click_z_offset_mm,
            preferred_pitch_deg=preferred_pitch_deg,
            image_size=image_size, clearance_mm=clr)
        hover_xyz = preview.get('hover_target_xyz_mm')
        hover_ik = preview.get('hover_ik') or {}
        if not hover_ik.get('reachable'):
            raise ValueError(
                f'点击点正上方 {clr:.0f} mm 悬停目标 {hover_xyz} 超出 4 轴可达范围或舵机软限位，'
                '已拒绝执行（请换一个点击点或先调整机械臂姿态）')
        pwms = {int(k): int(v) for k, v in (hover_ik.get('pwms') or {}).items()}
        if not pwms:
            raise ValueError('4 轴 IK 未返回任何舵机目标，已拒绝执行')
        with self._state_lock:
            for ch, pwm in pwms.items():
                assert_motion_channel(ch, context='悬停指令')
                spec = self.servo_cfg['channels'].get(str(ch))
                if spec is None or not spec.get('enabled', True):
                    raise RuntimeError(f'通道 {ch} 未启用，禁止发送悬停指令')
                if int(ch) not in (0, 1, 2, 3):
                    raise RuntimeError(f'悬停只允许驱动 4 轴 (ID 0–3)，收到 ID {ch}')
                lo, hi = int(spec['min_pwm']), int(spec['max_pwm'])
                if not (PWM_ABS_MIN <= lo <= pwm <= hi <= PWM_ABS_MAX):
                    raise ValueError(f'通道 {ch} 悬停 PWM={pwm} 超出软限位 [{lo}, {hi}]，已拒绝执行')
        return {
            'motion_enabled': False,
            'clearance_mm': clr,
            'calibration_session_id': preview.get('calibration_session_id'),
            'projection': preview['projection'],
            'hover_target_xyz_mm': hover_xyz,
            'ik_preview': hover_ik,
            'pwms': pwms,
        }

    def hover_above_clicked_point(self, u_px, v_px, *, clearance_mm=50.0, duration_ms=1200,
                                  unlock_token=None, det_frame_id=None,
                                  image_size=(640, 480), plane_z_mm=None,
                                  click_z_offset_mm=None, preferred_pitch_deg=None):
        """Supervised single move to the validated +clearance hover waypoint.

        Contract:
          * requires the live unlock token (same onsite safety acknowledgement flow);
          * requires the frame_id of the frame the operator clicked (stale-frame refusal);
          * default hover height is ``z_plane + 50 mm`` with an operator-set margin >= 30 mm;
          * re-validates 4-axis IK reachability, [900, 2100] soft limits and enabled
            channels in the backend, never emits ID 4 / #004, and takes >= 1000 ms;
          * a single move only, abortable by the existing Esc -> $DST! emergency stop.
        """
        with self._state_lock:
            if not self.unlocked or not unlock_token or unlock_token != self.unlock_token:
                raise PermissionError('舵机未解锁，请先勾选安全确认并点击“解锁舵机控制”再执行悬停验点')
            dur = int(duration_ms)
            if not (1000 <= dur <= 3000):
                raise ValueError('悬停验点单次移动耗时 duration_ms 必须 >= 1000 ms（且 <= 3000 ms）')
            latest = self._last_det
        if det_frame_id is None:
            raise ValueError('必须携带点击所用画面的 frame_id，禁止对旧帧执行悬停（请重新点击最新画面）')
        if not isinstance(latest, dict) or latest.get('frame_id') is None:
            raise ValueError('尚未识别当前画面，无法确认点击帧号（请先点击“识别当前帧”再点击画面）')
        if int(det_frame_id) != int(latest['frame_id']):
            raise ValueError(
                f'画面已更新：点击帧 frame_id={det_frame_id} 与当前预览 frame_id={latest["frame_id"]} '
                '不一致，请重新点击最新画面后再执行悬停')
        plan = self.plan_hover_above_click(
            u_px, v_px, clearance_mm=clearance_mm, image_size=image_size,
            plane_z_mm=plane_z_mm, click_z_offset_mm=click_z_offset_mm,
            preferred_pitch_deg=preferred_pitch_deg)
        result = self.move_servos_pwm(plan['pwms'], duration_ms=dur, unlock_token=unlock_token)
        result['motion_enabled'] = True
        result['duration_ms'] = dur
        result['hover'] = plan
        result['hover_target_xyz_mm'] = plan['hover_target_xyz_mm']
        return result

    # --- module 1: ONNX 4-DOF solver compare + supervised step grasp ------
    @staticmethod
    def _check_solver_name(solver):
        if solver not in GRASP_SOLVERS:
            raise ValueError(f'未知的解算器 solver={solver!r}，必须是 {list(GRASP_SOLVERS)} 之一')
        return solver

    def solver_comparison_preview(self, *, plane_z_mm=None, image_size=(640, 480),
                                  detection_xy=None, click_z_offset_mm=None,
                                  grasp_z_mm=None, grasp_z_offset_mm=None,
                                  preferred_pitch_deg=None):
        """Read-only analytic-IK vs ONNX-4DOF comparison at the current arm pose.

        Uses the operator's clicked cube centre when provided (``detection_xy`` is the
        640x480 pixel of the localized cube), otherwise the frame centre.  Nothing is
        ever commanded and no serial frame is written.
        """
        if self._intrinsics is None:
            raise RuntimeError(f'640 intrinsics unavailable: {self._intrinsics_err}')
        resolved_plane, resolved_grasp = self._resolve_target_planes(
            plane_z_mm=plane_z_mm, click_z_offset_mm=click_z_offset_mm,
            grasp_z_mm=grasp_z_mm, grasp_z_offset_mm=grasp_z_offset_mm)
        pref_pitch = self._validate_preferred_pitch(preferred_pitch_deg)
        bridge = self._grasp_bridge()
        pose = self._current_pose_pwms()
        if detection_xy is not None:
            u_px, v_px = float(detection_xy[0]), float(detection_xy[1])
        else:
            u_px, v_px = image_size[0] / 2.0, image_size[1] / 2.0
        detection = {'cx': u_px, 'cy': v_px, 'label': 'clicked', 'score': None}
        comparison = bridge.compare_solvers(
            detection, pose, image_size=image_size, plane_z_mm=resolved_plane,
            grasp_z_mm=resolved_grasp, preferred_pitch_deg=pref_pitch,
            axial_tip_compensation=True,
            tip_z_offset_mm=float(self.gripper_cfg['tip_z_offset_mm']))
        with self._state_lock:
            latest = self._last_det
        status = self.solver_status()
        return {
            'motion_enabled': False,
            'clicked_pixel': [round(u_px, 2), round(v_px, 2)],
            'frame_id': None if not isinstance(latest, dict) else latest.get('frame_id'),
            'desk_z_mm': round(self._desk_z_mm(), 2),
            'plane_z_mm': comparison['localization']['plane_z_mm'],
            'grasp_z_mm': comparison['analytic'].get('grasp_z_mm'),
            'preferred_pitch_deg': pref_pitch,
            'localized_base_xyz_mm': comparison['localization']['base_xyz_mm'],
            'solver_comparison': comparison,
            'onnx_status': status['onnx'],
            'onnx_v2_status': status['onnx_v2'],
        }

    def plan_step_grasp(self, u_px, v_px, *, solver='analytic_ik',
                        image_size=(640, 480), plane_z_mm=None,
                        click_z_offset_mm=None, grasp_z_mm=None,
                        grasp_z_offset_mm=None, preferred_pitch_deg=None,
                        allow_fallback=False):
        """Read-only supervised step-grasp plan for a clicked pixel (no motion).

        Returns the validated per-stage PWM targets the operator can then execute one
        at a time through ``grasp_step``.  Never sends a servo frame and always keeps
        the broken wrist-roll channel (ID 4) out of every stage.
        """
        solver = self._check_solver_name(solver)
        if self._intrinsics is None:
            raise RuntimeError(f'640 intrinsics unavailable: {self._intrinsics_err}')
        resolved_plane, resolved_grasp = self._resolve_target_planes(
            plane_z_mm=plane_z_mm, click_z_offset_mm=click_z_offset_mm,
            grasp_z_mm=grasp_z_mm, grasp_z_offset_mm=grasp_z_offset_mm)
        pref_pitch = self._validate_preferred_pitch(preferred_pitch_deg)
        bridge = self._grasp_bridge()
        pose = self._current_pose_pwms()
        detection = {'cx': float(u_px), 'cy': float(v_px), 'label': 'clicked',
                     'score': None}
        plan = bridge.plan_4axis_grasp(
            detection, pose, image_size=image_size, plane_z_mm=resolved_plane,
            grasp_z_mm=resolved_grasp, preferred_pitch_deg=pref_pitch,
            axial_tip_compensation=True,
            gripper_open_pwm=int(self.gripper_cfg['open_pwm']),
            gripper_close_pwm=int(self.gripper_cfg['close_pwm']),
            tip_z_offset_mm=float(self.gripper_cfg['tip_z_offset_mm']),
            solver=solver, allow_fallback=allow_fallback)
        steps = []
        for step in plan['steps']:
            pwms = {int(ch): int(pwm) for ch, pwm in step['pwms'].items()}
            steps.append({'stage': step['stage'], 'pwms': pwms,
                          'duration_ms': int(step['duration_ms'])})
        status = self.solver_status()
        out = {
            'motion_enabled': False,
            'solver': plan['solver'],
            'requested_solver': plan.get('requested_solver', solver),
            'fallback_used': bool(plan.get('fallback_used')),
            'fallback_reason': plan.get('fallback_reason'),
            'reachable': bool(plan['reachable']),
            'clicked_pixel': [round(float(u_px), 2), round(float(v_px), 2)],
            'localization': plan['localization'],
            'grasp_z_mm': plan.get('grasp_z_mm'),
            'command_z_mm': plan.get('command_z_mm'),
            'preferred_pitch_deg': pref_pitch,
            'approach_pitch_deg': (plan.get('grasp') or {}).get('approach_pitch_deg'),
            'ground_angle_deg': (plan.get('grasp') or {}).get('ground_angle_deg'),
            'steps': steps,
            'allowed_stages': list(GRASP_STEP_STAGES),
            'min_duration_ms': GRASP_STEP_MIN_DURATION_MS,
            'gripper_open_pwm': plan['gripper_open_pwm'],
            'gripper_close_pwm': plan['gripper_close_pwm'],
            'tip_z_offset_mm': plan['tip_z_offset_mm'],
            'tip_axial_offset_mm': plan.get('tip_axial_offset_mm'),
            'fingertip_compensated': bool(plan.get('fingertip_compensated')),
            'onnx_status': status['onnx'],
            'onnx_v2_status': status['onnx_v2'],
        }
        if not out['reachable']:
            raise ValueError(
                f'抓取目标 [{plan["localization"]["base_xyz_mm"]}] (抓心 Z={plan.get("grasp_z_mm")} mm) '
                '在当前姿态下 4 轴不可达，已拒绝生成分步指令（请调整姿态或换一个点击点）')
        return out

    def _validate_grasp_step_pwms(self, pwms, *, stage):
        """Re-validate one step's PWM map: IDs 0..3 (+5 gripper), enabled, soft limits."""
        if not isinstance(pwms, dict) or not pwms:
            raise ValueError(f'{stage} 阶段没有可执行的舵机目标，已拒绝')
        out = {}
        with self._state_lock:
            for ch_raw, pwm_raw in pwms.items():
                ch = int(ch_raw)
                pwm = int(pwm_raw)
                assert_motion_channel(ch, context='抓取步骤')
                spec = self.servo_cfg['channels'].get(str(ch))
                if spec is None:
                    raise RuntimeError(f'通道 {ch} 不存在，禁止发送抓取步骤')
                if not spec.get('enabled', True):
                    raise RuntimeError(f'通道 {ch} ({spec["joint"]}) 已禁用，禁止发送抓取步骤')
                lo, hi = int(spec['min_pwm']), int(spec['max_pwm'])
                if not (PWM_ABS_MIN <= lo <= pwm <= hi <= PWM_ABS_MAX):
                    raise ValueError(
                        f'通道 {ch} ({spec["joint"]}) PWM={pwm} 超出软限位 [{lo}, {hi}]，已拒绝')
                out[ch] = pwm
        return out

    def grasp_step(self, u_px=None, v_px=None, *, stage, duration_ms=1000,
                   unlock_token=None, det_frame_id=None, solver='analytic_ik',
                   image_size=(640, 480), plane_z_mm=None,
                   click_z_offset_mm=None, grasp_z_mm=None,
                   grasp_z_offset_mm=None, preferred_pitch_deg=None,
                   allow_fallback=False):
        """Execute exactly ONE supervised grasp step (never an unattended sequence).

        Guards, in order: live unlock token -> known stage -> duration >= 900 ms ->
        fresh frame id equal to the backend's latest detection -> per-stage ordering
        (``descend`` only after a reachable ``pre_grasp`` on the same frame) ->
        4-axis reachability and [900, 2100] soft limits re-validated in the backend.
        Once ``pre_grasp`` executes on ``det_frame_id``, the localized 3D plan computed
        at the capture pose is frozen for the remaining stages on that same frame so
        ``descend`` and ``lift`` target the exact same cube coordinate after the arm
        has moved to ``pre_grasp``.
        The broken wrist-roll channel (ID 4) can never appear in the emitted frame,
        and the Esc emergency stop aborts an in-flight move.
        """
        if stage not in GRASP_STEP_STAGES:
            raise ValueError(
                f'未知的抓取阶段 stage={stage!r}；仅允许 {list(GRASP_STEP_STAGES)} 单步执行')
        dur = int(duration_ms)
        if not (GRASP_STEP_MIN_DURATION_MS <= dur <= GRASP_STEP_MAX_DURATION_MS):
            raise ValueError(
                f'分步抓取单次耗时 duration_ms 必须 >= {GRASP_STEP_MIN_DURATION_MS} ms'
                f'（且 <= {GRASP_STEP_MAX_DURATION_MS} ms）')
        with self._state_lock:
            if not self.unlocked or not unlock_token or unlock_token != self.unlock_token:
                raise PermissionError('舵机未解锁，请先勾选安全确认并点击“解锁舵机控制”后再分步试抓')
            latest = self._last_det
        if det_frame_id is None:
            raise ValueError('必须携带点击所用画面的 frame_id，禁止对旧帧执行分步抓取（请重新点击最新画面）')
        if not isinstance(latest, dict) or latest.get('frame_id') is None:
            raise ValueError('尚未识别当前画面，无法确认点击帧号（请先点击“识别当前帧”）')
        if int(det_frame_id) != int(latest['frame_id']):
            raise ValueError(
                f'画面已更新：点击帧 frame_id={det_frame_id} 与当前预览 '
                f'frame_id={latest["frame_id"]} 不一致，请重新点击最新画面后再执行')
        if stage in ('pre_grasp', 'descend') and (u_px is None or v_px is None):
            raise ValueError(f'{stage} 阶段必须提供点击像素坐标 (u_px, v_px)')
        if not self._grasp_lock.acquire(blocking=False):
            raise ValueError('上一次抓取步骤尚未结束，请稍候')
        try:
            with self._state_lock:
                chain = dict(self._grasp_chain)
            if chain['frame_id'] != int(det_frame_id):
                chain = {'frame_id': int(det_frame_id), 'last_index': -1, 'log': [], 'plan': None}
            index = GRASP_STEP_ORDER[stage]
            if index != chain['last_index'] + 1:
                expected = (GRASP_STEP_STAGES[index - 1] if index > 0 else '（重新点击画面）')
                raise ValueError(
                    f'分步抓取顺序错误：{stage} 之前必须先在同一帧成功执行 {expected} '
                    f'（当前已完成 {chain["last_index"] + 1} 步；'
                    '每个阶段同一帧只能执行一次，拒绝无人看守的连续盲抓）')
            if stage == 'pre_grasp' or not isinstance(chain.get('plan'), dict):
                plan = self.plan_step_grasp(
                    u_px, v_px, solver=solver, image_size=image_size,
                    plane_z_mm=plane_z_mm, click_z_offset_mm=click_z_offset_mm,
                    grasp_z_mm=grasp_z_mm, grasp_z_offset_mm=grasp_z_offset_mm,
                    preferred_pitch_deg=preferred_pitch_deg,
                    allow_fallback=allow_fallback)
            else:
                plan = chain['plan']
                if solver is not None and self._check_solver_name(solver) != plan['solver']:
                    raise ValueError(
                        f'同一帧分步抓取不可中途切换求解器（已开始 {plan["solver"]}，收到 {solver}）；'
                        '请重新点击画面并生成计划')
            by_stage = {s['stage']: s for s in plan['steps']}
            pwms = self._pwms_for_stage(stage, by_stage, plan)
            validated = self._validate_grasp_step_pwms(pwms, stage=stage)
            result = self.move_servos_pwm(validated, duration_ms=dur,
                                         unlock_token=unlock_token)
            with self._state_lock:
                chain['last_index'] = index
                chain['plan'] = plan
                chain['log'] = (chain['log'] + [{
                    'stage': stage, 'duration_ms': dur,
                    'pwms': validated, 'solver': plan['solver'],
                    'frame_id': int(det_frame_id),
                    'timestamp': datetime.now(timezone.utc).isoformat(),
                }])[-40:]
                self._grasp_chain = chain
            result['motion_enabled'] = True
            result['stage'] = stage
            result['duration_ms'] = dur
            result['solver'] = plan['solver']
            result['requested_solver'] = plan['requested_solver']
            result['fallback_used'] = plan['fallback_used']
            result['step_count'] = 1
            result['grasp_plan_summary'] = {
                'reachable': plan['reachable'],
                'localized_base_xyz_mm': plan['localization']['base_xyz_mm'],
                'grasp_z_mm': plan.get('grasp_z_mm'),
                'command_z_mm': plan.get('command_z_mm'),
                'stages': [s['stage'] for s in plan['steps']],
            }
            result['grasp_chain'] = {
                'frame_id': chain['frame_id'], 'last_index': chain['last_index'],
                'executed': [row['stage'] for row in chain['log']],
            }
            return result
        finally:
            self._grasp_lock.release()

    def _pwms_for_stage(self, stage, by_stage, plan):
        """Resolve the PWM map for one stage, including the standalone gripper steps."""
        if stage in by_stage:
            return dict(by_stage[stage]['pwms'])
        if stage == 'open_gripper':
            return {GRIPPER_CHANNEL: int(plan['gripper_open_pwm'])}
        raise ValueError(f'抓取计划中没有 {stage} 阶段的目标（或目标不可达），已拒绝执行')
