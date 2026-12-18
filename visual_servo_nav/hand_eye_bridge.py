"""Visual-servo to 4-axis arm Eye-in-Hand localization & grasp planning bridge.

Fuses:
  * Verified 640x480 OpenMV intrinsics (`calibration/charuco_intrinsics_640x480.json`)
  * Verified Eye-in-Hand calibration (`calibration/eye_in_hand_c26_20261208.json`,
    1.302 mm median stationary-board accuracy, 4-axis active IDs 0..3 with ID 4 disabled)
  * `search640` (640x480) and `grasp320` (320x240) cube detections
  * The supervised 8095 station's persisted gripper calibration
    (`servo_calibration.json`: open/close PWM + fingertip Z offset)
  * The accepted 4-DOF grasp policy `s2_ff_target_4dof.onnx`
    (input ``proprio[1,10]`` + ``target[1,5]``; output ``target_joints[1,5]`` rad with
    index 4 = wrist_roll pinned to exactly 0.0)

Two interchangeable 4-axis solvers are exposed:
  * ``solver='analytic_ik'``  — the verified analytic ``solve_4axis_ik_pwms`` expert;
  * ``solver='onnx_4dof'``    — the accepted ONNX policy, quantised through the same
    verified servo mapping and validated against the same soft limits;
  * ``solver='onnx_4dof_v2'`` — the accepted 180 deg vertical-priority + axial
    tip-offset policy ``s2_ff_target_4dof_v2.onnx``: ``proprio[1,10]`` +
    ``target[1,6]`` (xyz in METRES, the two stage flags, tip axial offset in metres)
    -> ``target_joints[1,5]`` rad with index 4 pinned to exactly 0.0.
  * ``solver='onnx_4dof_v3'`` — the zero-manual-offset policy
    ``s2_ff_target_4dof_v3.onnx``: ``proprio[1,10]`` + ``target[1,7]`` (xyz in
    METRES, ``[is_pregrasp, is_grasp]``, tip axial offset in metres, physical
    ``tip_x_bias_m`` in metres) -> ``target_joints[1,5]`` rad with index 4 pinned to
    exactly 0.0.  The gripper X bias defaults to 25.0 mm when a gripper calibration
    block is persisted in ``servo_calibration.json`` and to 0.0 mm when it is absent,
    and can be overridden by ``gripper.tip_x_bias_mm`` or a kwarg.

Safety contract:
  * Strictly read-only planning by default (`motion_enabled=False`).
  * Never commands disabled servo channels (e.g. broken ID 4 `wrist_roll`).
  * Refuses targets outside soft limits or workspace with explicit `reachable=False`.
  * The ONNX paths fail closed: a missing/corrupt/tampered model, a non-finite or
    out-of-envelope policy output, a non-zero wrist_roll, or a PWM outside
    [900, 2100] never yields a plan.  A silent analytic fallback is only allowed when
    the caller explicitly passes ``allow_fallback=True``, and is always reported as
    ``fallback_used=True`` with a reason.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

from calibration.arm_hand_eye_tool import (
    DEFAULT_EYE_IN_HAND,
    DEFAULT_GRIPPER_CLOSE_PWM,
    DEFAULT_GRIPPER_OPEN_PWM,
    DEFAULT_INTRINSICS,
    DEFAULT_TIP_Z_OFFSET_MM,
    EyeInHandKinematics,
    JOINT_ORDER_ARM,
    load_eye_in_hand_calibration,
    load_gripper_calibration,
    load_intrinsics_640,
)

DEFAULT_CUBE_HEIGHT_MM = 30.0
DEFAULT_PREGRASP_CLEARANCE_MM = 55.0
# The supervised 8095 station (--storage /home/zh3/c26_deploy/test-hub/hand_eye_arm)
# persists gripper parameters here; the bridge reads the SAME file so a calibration
# saved in the browser immediately drives the visual-servo grasp plan.
DEFAULT_SERVO_CALIBRATION_PATH = Path('/home/zh3/c26_deploy/test-hub/hand_eye_arm/servo_calibration.json')
SERVO_CALIBRATION_ENV = 'C26_SERVO_CALIBRATION_PATH'

# --- Accepted 4-DOF grasp policy artifact (C26-ARM-4DOF-GRASP-20261208) -----------
ONNX_POLICY_FILENAME = 's2_ff_target_4dof.onnx'
DEFAULT_ONNX_POLICY_SHA256 = '5b1d349cd3ac6da7b219059bb086c0d7dbed4a412bec1be3158d2d9f1e252d3d'
DEFAULT_ONNX_POLICY_PATHS = (
    Path('D:/c26_isaac/.validation/visual-servo-nav-dsh-20261122/'
         'arm-4dof-grasp-20261208') / ONNX_POLICY_FILENAME,
    Path('/home/zh3/c26_deploy/validation/arm-4dof-grasp-20261208-r1') / ONNX_POLICY_FILENAME,
    Path(__file__).resolve().parents[1] / 'models' / ONNX_POLICY_FILENAME,
)
ONNX_POLICY_ENV = 'C26_GRASP_ONNX_PATH'
GRASP_SOLVERS = ('analytic_ik', 'onnx_4dof', 'onnx_4dof_v2', 'onnx_4dof_v3')
# --- Accepted 4-DOF grasp policy v2 artifact (C26-ARM-4DOF-GRASP-V2-20261212) ------
# Contract (model-card.json): proprio[1,10] + target[1,6] where target is
# [x_m, y_m, z_m, is_grasp, is_hover, tip_axial_offset_m] -- XYZ and the tip offset
# are METRES (the v1 target[1,5] used millimetres + a single stage enum).
ONNX_V2_POLICY_FILENAME = 's2_ff_target_4dof_v2.onnx'
DEFAULT_ONNX_V2_POLICY_SHA256 = (
    '231a9535779ce7e2b230f341fd96e03f981e69ed03bc2731d56b40d97e8e603f')
DEFAULT_ONNX_V2_POLICY_PATHS = (
    Path('D:/c26_isaac/.validation/visual-servo-nav-dsh-20261122/'
         'arm-4dof-grasp-v2-20261212') / ONNX_V2_POLICY_FILENAME,
    Path('/home/zh3/c26_deploy/models/arm_4dof_v2') / ONNX_V2_POLICY_FILENAME,
    Path(__file__).resolve().parents[1] / 'models' / ONNX_V2_POLICY_FILENAME,
)
ONNX_V2_POLICY_ENV = 'C26_GRASP_ONNX_V2_PATH'
# Verified base-frame envelope of the v2 policy, in METRES (same bands verify.py uses).
ONNX_V2_X_ENVELOPE_M = (0.10, 0.32)
ONNX_V2_Y_ENVELOPE_M = (-0.16, 0.16)
ONNX_V2_Z_ENVELOPE_M = (-0.14, 0.12)
ONNX_V2_TIP_OFFSET_ENVELOPE_M = (-0.030, 0.015)
# v2 stage flags: is_grasp = z <= -55 mm, is_hover = -55 < z <= -15 mm, else approach.
ONNX_V2_GRASP_MAX_Z_MM = -55.0
ONNX_V2_HOVER_MAX_Z_MM = -15.0

# --- Zero-manual-offset 4-DOF grasp policy v3 artifact (C26-OPT2-POLICY-V3) ---------
# Contract (model-card.json): proprio[1,10] + target[1,7] where target is
# [x_m, y_m, z_m, is_pregrasp, is_grasp, tip_axial_offset_m, tip_x_bias_m] -- XYZ,
# the axial tip offset and the physical gripper base-X bias are METRES.  Stage flags
# are one-hot in the order [is_pregrasp, is_grasp] (grasp=[0,1], pregrasp=[1,0],
# approach=[0,0]).  A positive tip_x_bias advances the commanded nominal FK point by
# +tip_x_bias along base +X, replacing the legacy manual UI delta-X compensation.
ONNX_V3_POLICY_FILENAME = 's2_ff_target_4dof_v3.onnx'
DEFAULT_ONNX_V3_POLICY_SHA256 = (
    '18d4babb22d671d50d37965e688682e0efa770ab96b54637bfe099e88eafa938')
DEFAULT_ONNX_V3_POLICY_PATHS = (
    Path('D:/c26_isaac/.validation/visual-servo-nav-dsh-20261122/'
         'arm-4dof-grasp-v3-20261218') / ONNX_V3_POLICY_FILENAME,
    Path('/home/zh3/c26_deploy/models/arm_4dof_v3') / ONNX_V3_POLICY_FILENAME,
    Path(__file__).resolve().parents[1] / 'models' / ONNX_V3_POLICY_FILENAME,
)
ONNX_V3_POLICY_ENV = 'C26_GRASP_ONNX_V3_PATH'
ONNX_V3_X_ENVELOPE_M = (0.10, 0.32)
ONNX_V3_Y_ENVELOPE_M = (-0.16, 0.16)
ONNX_V3_Z_ENVELOPE_M = (-0.14, 0.12)
ONNX_V3_TIP_OFFSET_ENVELOPE_M = (-0.030, 0.015)
ONNX_V3_TIP_X_BIAS_ENVELOPE_M = (-0.010, 0.040)
ONNX_V3_GRASP_MAX_Z_MM = -55.0
ONNX_V3_HOVER_MAX_Z_MM = -15.0
# Real bench bias default when the gripper block has been persisted on the 8095 station.
DEFAULT_TIP_X_BIAS_MM = 25.0
# Verified ZX bus servo mapping (270 deg mode) shared with calibration/arm_hand_eye_tool.
SERVO_ZERO_PWM = 1500
SERVO_US_PER_DEG = 7.407
SERVO_SIGNS = (1, -1, 1, -1)  # servo IDs 0..3; ID 4 is hardware-disabled
PWM_SOFT_MIN, PWM_SOFT_MAX = 900, 2100


def stage_flags_for_z_mm(z_mm):
    """``[is_grasp, is_hover]`` flags for the v2 ``target`` tensor, derived from Z.

    Verbatim from the trained model card / ``verify.py`` ``stage_flags_from_z``:
    grasp when ``z <= -55 mm``, hover when ``-55 < z <= -15 mm``, approach otherwise.
    """
    z = float(z_mm)
    if not math.isfinite(z):
        raise ValueError('stage_flags_for_z_mm needs a finite Z in millimetres')
    return (1.0 if z <= ONNX_V2_GRASP_MAX_Z_MM else 0.0,
            1.0 if ONNX_V2_GRASP_MAX_Z_MM < z <= ONNX_V2_HOVER_MAX_Z_MM else 0.0)


# Verified active-joint travel limit: (2100 - 1500) / 7.407 deg.
JOINT_LIMIT_DEG = 81.00445524503847
# Target envelope accepted by the v1 policy (verified desk workspace plus margin).
ONNX_X_ENVELOPE_MM = (120.0, 300.0)
ONNX_Y_ENVELOPE_MM = (-140.0, 140.0)
ONNX_Z_ENVELOPE_MM = (-120.0, 90.0)
STAGE_GRASP, STAGE_HOVER, STAGE_APPROACH = 0, 1, 2


def stage_flags_for_stage(stage):
    """Map the bridge's stage code (0 grasp / 1 hover / 2 approach) to v2 flags."""
    if type(stage) is not int or stage not in (STAGE_GRASP, STAGE_HOVER, STAGE_APPROACH):
        raise ValueError(
            f'invalid stage {stage!r} for the v2 policy; expected 0 (grasp), '
            '1 (hover) or 2 (approach)')
    return {STAGE_GRASP: (1.0, 0.0),
            STAGE_HOVER: (0.0, 1.0),
            STAGE_APPROACH: (0.0, 0.0)}[stage]


def stage_flags_v3_for_z_mm(z_mm):
    """``[is_pregrasp, is_grasp]`` flags for the v3 ``target`` tensor, derived from Z.

    Verbatim from the v3 model card / ``verify.py`` ``stage_flags_from_z``:
    grasp when ``z <= -55 mm`` -> [0, 1]; pregrasp when ``-55 < z <= -15 mm`` ->
    [1, 0]; approach otherwise -> [0, 0].
    """
    z = float(z_mm)
    if not math.isfinite(z):
        raise ValueError('stage_flags_v3_for_z_mm needs a finite Z in millimetres')
    return (1.0 if ONNX_V3_GRASP_MAX_Z_MM < z <= ONNX_V3_HOVER_MAX_Z_MM else 0.0,
            1.0 if z <= ONNX_V3_GRASP_MAX_Z_MM else 0.0)


def stage_flags_v3_for_stage(stage):
    """Map the bridge's stage code (0 grasp / 1 hover / 2 approach) to v3 flags."""
    if type(stage) is not int or stage not in (STAGE_GRASP, STAGE_HOVER, STAGE_APPROACH):
        raise ValueError(
            f'invalid stage {stage!r} for the v3 policy; expected 0 (grasp), '
            '1 (pregrasp/hover) or 2 (approach)')
    return {STAGE_GRASP: (0.0, 1.0),
            STAGE_HOVER: (1.0, 0.0),
            STAGE_APPROACH: (0.0, 0.0)}[stage]


class OnnxPolicyError(ValueError):
    """Raised when the ONNX 4-DOF policy cannot produce a safe, validated plan."""


def resolve_onnx_policy_path(path=None):
    """Resolve the accepted 4-DOF ONNX path (explicit > env var > known locations)."""
    if path is not None:
        return Path(path)
    env = os.environ.get(ONNX_POLICY_ENV)
    if env:
        return Path(env)
    for candidate in DEFAULT_ONNX_POLICY_PATHS:
        if candidate.is_file():
            return candidate
    return DEFAULT_ONNX_POLICY_PATHS[0]


def resolve_onnx_v2_policy_path(path=None):
    """Resolve the accepted v2 ONNX path (explicit > env var > known locations)."""
    if path is not None:
        return Path(path)
    env = os.environ.get(ONNX_V2_POLICY_ENV)
    if env:
        return Path(env)
    for candidate in DEFAULT_ONNX_V2_POLICY_PATHS:
        if candidate.is_file():
            return candidate
    return DEFAULT_ONNX_V2_POLICY_PATHS[0]


def resolve_onnx_v3_policy_path(path=None):
    """Resolve the accepted v3 ONNX path (explicit > env var > known locations)."""
    if path is not None:
        return Path(path)
    env = os.environ.get(ONNX_V3_POLICY_ENV)
    if env:
        return Path(env)
    for candidate in DEFAULT_ONNX_V3_POLICY_PATHS:
        if candidate.is_file():
            return candidate
    return DEFAULT_ONNX_V3_POLICY_PATHS[0]


def _validate_tip_x_bias_mm(value, *, source='kwarg'):
    """Validate a gripper physical X bias (mm) and fail closed on malformed input."""
    if type(value) not in (int, float) or isinstance(value, bool) \
            or not math.isfinite(float(value)):
        raise ValueError(
            f'tip_x_bias_mm from {source} must be a finite number, got {value!r}')
    val = float(value)
    lo = 1000.0 * ONNX_V3_TIP_X_BIAS_ENVELOPE_M[0]
    hi = 1000.0 * ONNX_V3_TIP_X_BIAS_ENVELOPE_M[1]
    if not (lo <= val <= hi):
        raise ValueError(
            f'tip_x_bias_mm={val} from {source} lies outside the v3 verified envelope '
            f'[{lo}, {hi}] mm (fail closed)')
    return val


def resolve_tip_x_bias_mm(servo_calibration_path, *, gripper_persisted=False,
                          override=None):
    """Resolve the v3 gripper X bias (mm) and its provenance.

    Priority: explicit ``override`` kwarg > ``servo_calibration.json``
    ``gripper.tip_x_bias_mm`` > 25.0 mm default when a gripper block is persisted >
    0.0 mm when the file / block is absent.  Malformed values fail closed.
    """
    if override is not None:
        return _validate_tip_x_bias_mm(override, source='kwarg'), 'kwarg'
    p = Path(servo_calibration_path)
    if p.is_file():
        try:
            data = json.loads(p.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ValueError(f'cannot read servo calibration file {p}: {exc}') from exc
        block = data.get('gripper') if isinstance(data, dict) else None
        if isinstance(block, dict) and block:
            if 'tip_x_bias_mm' in block:
                return (_validate_tip_x_bias_mm(block['tip_x_bias_mm'],
                                                source='servo_calibration.json'),
                        'servo_calibration')
            return float(DEFAULT_TIP_X_BIAS_MM), 'persisted_default'
    if gripper_persisted:
        return float(DEFAULT_TIP_X_BIAS_MM), 'persisted_default'
    return 0.0, 'absent_default'


def _sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _stage_for_z(z_mm):
    """Stage tag consumed by the policy's ``target[3]`` slot."""
    z = float(z_mm)
    if z <= -55.0:
        return STAGE_GRASP
    if z <= -15.0:
        return STAGE_HOVER
    return STAGE_APPROACH


def _pwms_from_angles_deg(angles_deg):
    """Quantise 4 active joint angles (deg) with the verified servo mapping."""
    pwms = {}
    for channel, sign in enumerate(SERVO_SIGNS):
        deg = float(angles_deg[channel])
        if not math.isfinite(deg):
            raise OnnxPolicyError(f'non-finite joint angle on channel {channel}')
        pwm = int(round(SERVO_ZERO_PWM + sign * deg * SERVO_US_PER_DEG))
        if not (PWM_SOFT_MIN <= pwm <= PWM_SOFT_MAX):
            raise OnnxPolicyError(
                f'ONNX policy joint {JOINT_ORDER_ARM[channel]} produced PWM={pwm} '
                f'outside the verified soft limits [{PWM_SOFT_MIN}, {PWM_SOFT_MAX}]')
        pwms[channel] = pwm
    return pwms


class Onnx4DofPolicySolver:
    """Read-only wrapper around the accepted ``s2_ff_target_4dof.onnx`` policy.

    ``solve(target_xyz_mm, stage=..., proprio_rad=...)`` returns the policy's absolute
    4-axis joint targets as validated PWM ticks.  Every failure mode (missing file,
    digest mismatch, unavailable runtime, non-finite output, non-zero wrist_roll,
    out-of-envelope target, soft-limit violation) raises ``OnnxPolicyError`` — the
    caller decides whether an explicit, reported analytic fallback is acceptable.
    """

    def __init__(self, path=None, *, expected_sha256=DEFAULT_ONNX_POLICY_SHA256,
                 providers=None):
        self.path = resolve_onnx_policy_path(path)
        self.expected_sha256 = expected_sha256
        self.sha256 = None
        self.available = False
        self.load_error = None
        self.runtime_version = None
        self._session = None
        self._providers = tuple(providers) if providers else ('CPUExecutionProvider',)
        self.io_contract = {
            'input_names': ['proprio', 'target'],
            'input_shape': [1, 10],
            'target_shape': [1, 5],
            'output_name': 'target_joints',
            'output_shape': [1, 5],
            'joint_names': list(JOINT_ORDER_ARM[:5]),
            'id4_pinned_zero': True,
            'soft_limits': [PWM_SOFT_MIN, PWM_SOFT_MAX],
        }
        self._load()

    # --- lifecycle ---------------------------------------------------------
    def _load(self):
        if not self.path.is_file():
            self.load_error = f'ONNX policy not found: {self.path}'
            return
        try:
            self.sha256 = _sha256_file(self.path)
        except OSError as exc:  # pragma: no cover - unreadable file
            self.load_error = f'ONNX policy unreadable: {exc}'
            return
        if self.expected_sha256 and self.sha256 != self.expected_sha256:
            self.load_error = (
                f'ONNX policy SHA256 mismatch: got {self.sha256}, '
                f'expected {self.expected_sha256}')
            return
        try:
            import onnxruntime as ort
        except ImportError as exc:  # pragma: no cover - runtime missing
            self.load_error = f'onnxruntime unavailable: {exc}'
            return
        try:
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1
            options.log_severity_level = 3
            session = ort.InferenceSession(str(self.path), sess_options=options,
                                          providers=list(self._providers))
        except Exception as exc:  # noqa: BLE001 - any ORT failure means unavailable
            self.load_error = f'ONNX policy could not be loaded: {exc}'
            return
        inputs = {i.name: (tuple(i.shape), i.type) for i in session.get_inputs()}
        outputs = [(o.name, tuple(o.shape), o.type) for o in session.get_outputs()]
        if inputs != {'proprio': ((1, 10), 'tensor(float)'),
                      'target': ((1, 5), 'tensor(float)')}:
            self.load_error = f'unexpected ONNX input contract: {inputs}'
            return
        if outputs != [('target_joints', (1, 5), 'tensor(float)')]:
            self.load_error = f'unexpected ONNX output contract: {outputs}'
            return
        self._session = session
        self.runtime_version = getattr(ort, '__version__', None)
        self.available = True
        self.load_error = None

    def close(self):
        self._session = None
        self.available = False

    @property
    def status(self):
        return {
            'available': bool(self.available),
            'path': str(self.path),
            'sha256': self.sha256,
            'expected_sha256': self.expected_sha256,
            'runtime_version': self.runtime_version,
            'load_error': self.load_error,
            'io_contract': dict(self.io_contract),
        }

    # --- inference ---------------------------------------------------------
    def _require_available(self):
        if not self.available or self._session is None:
            raise OnnxPolicyError(
                f'ONNX 4-DOF policy unavailable ({self.load_error or "not loaded"}); '
                'no PWM will be produced')

    def solve(self, target_xyz_mm, *, stage=None, proprio_rad=None):
        """Return validated PWMs (IDs 0..3) for an absolute base-frame target (mm)."""
        self._require_available()
        xyz = [float(v) for v in target_xyz_mm[:3]]
        if len(xyz) != 3 or not all(math.isfinite(v) for v in xyz):
            raise OnnxPolicyError('target_xyz_mm must be three finite millimetres')
        x, y, z = xyz
        if not (ONNX_X_ENVELOPE_MM[0] <= x <= ONNX_X_ENVELOPE_MM[1]
                and ONNX_Y_ENVELOPE_MM[0] <= y <= ONNX_Y_ENVELOPE_MM[1]
                and ONNX_Z_ENVELOPE_MM[0] <= z <= ONNX_Z_ENVELOPE_MM[1]):
            raise OnnxPolicyError(
                f'target {xyz} is outside the verified C26 desk workspace envelope; '
                'the ONNX 4-DOF policy is not trained there (fail closed, not reachable)')
        st = _stage_for_z(z) if stage is None else int(stage)
        if st not in (STAGE_GRASP, STAGE_HOVER, STAGE_APPROACH):
            raise OnnxPolicyError(f'invalid stage {st!r}; expected 0, 1 or 2')
        if proprio_rad is None:
            # The policy only uses proprio as normalised feedback; the zero-pose
            # (all joints at their 1500 PWM zero, wrist_roll 0) is the canonical
            # planning input for an open-loop absolute joint target.
            proprio = np.zeros((1, 10), dtype=np.float32)
        else:
            proprio = np.asarray(proprio_rad, dtype=np.float32).reshape(-1)
            if proprio.shape != (10,) or not np.isfinite(proprio).all():
                raise OnnxPolicyError('proprio_rad must be 10 finite values '
                                      '(5 joint angles rad + 5 rates rad/s)')
            proprio = proprio.reshape(1, 10)
            proprio[0, 4] = 0.0  # the disabled wrist_roll feedback is always 0
        target = np.array([[x, y, z, float(st), 0.0]], dtype=np.float32)
        try:
            out, = self._session.run(['target_joints'],
                                     {'proprio': proprio, 'target': target})
        except Exception as exc:  # noqa: BLE001 - any inference failure fails closed
            raise OnnxPolicyError(f'ONNX policy inference failed: {exc}') from exc
        out = np.asarray(out, dtype=np.float64)
        if out.shape != (1, 5) or not np.isfinite(out).all():
            raise OnnxPolicyError(f'invalid ONNX policy output shape/values: {out}')
        joints_rad = out[0]
        if float(joints_rad[4]) != 0.0:
            raise OnnxPolicyError(
                'ONNX policy emitted a non-zero wrist_roll (ID 4) value '
                f'{joints_rad[4]!r}; the channel is hardware-disabled, refusing the plan')
        angles_deg = [float(math.degrees(v)) for v in joints_rad]
        pwms = _pwms_from_angles_deg(angles_deg)
        return {
            'solver': 'onnx_4dof',
            'reachable': True,
            'target_xyz_mm': [round(v, 3) for v in xyz],
            'stage': st,
            'angles_deg': [round(v, 6) for v in angles_deg],
            'pwms': pwms,
            'id4_rad': 0.0,
            'model_sha256': self.sha256,
            'runtime_version': self.runtime_version,
        }


class Onnx4DofV2PolicySolver:
    """Read-only wrapper around the accepted ``s2_ff_target_4dof_v2.onnx`` policy.

    The v2 contract differs from v1 in two ways that are enforced here verbatim from
    the trained model card / ``verify.py``:

      * ``target`` is ``(1, 6)``: ``[x_m, y_m, z_m, is_grasp, is_hover,
        tip_axial_offset_m]`` — XYZ and the tip offset are in METRES;
      * the fingertip axial offset is a *model input*, so the requested target is the
        physical grasp point itself (the network compensates the fingertip internally).

    ``solve(target_xyz_mm, ...)`` validates the target against the verified envelope in
    metres, rejects NaN/Inf, non-binary stage flags and an out-of-envelope tip offset
    BEFORE inference, then validates the returned joints (shape, finiteness, wrist_roll
    exactly 0.0, +-81.0044559 deg joint limit, [900, 2100] PWM).  Every failure raises
    ``OnnxPolicyError`` — the caller decides whether a reported analytic fallback is
    acceptable.
    """

    def __init__(self, path=None, *, expected_sha256=DEFAULT_ONNX_V2_POLICY_SHA256,
                 providers=None):
        self.path = resolve_onnx_v2_policy_path(path)
        self.expected_sha256 = expected_sha256
        self.sha256 = None
        self.available = False
        self.load_error = None
        self.runtime_version = None
        self._session = None
        self._providers = tuple(providers) if providers else ('CPUExecutionProvider',)
        self.io_contract = {
            'schema': 'c26-s2-ff-target-4dof-v2',
            'input_names': ['proprio', 'target'],
            'input_shape': [1, 10],
            'proprio_columns': '5 joint angles rad (index 4 = 0) + 5 joint rates rad/s',
            'target_shape': [1, 6],
            'target_columns': ['x_m', 'y_m', 'z_m', 'is_grasp', 'is_hover',
                               'tip_axial_offset_m'],
            'target_units': {'xyz': 'metre', 'stage_flags': 'unitless 0/1',
                             'tip_axial_offset': 'metre'},
            'output_name': 'target_joints',
            'output_shape': [1, 5],
            'joint_names': list(JOINT_ORDER_ARM[:5]),
            'id4_pinned_zero': True,
            'soft_limits': [PWM_SOFT_MIN, PWM_SOFT_MAX],
            'joint_limit_deg': JOINT_LIMIT_DEG,
            'preferred_pitch_deg': 180.0,
            'target_envelope_m': {
                'x': list(ONNX_V2_X_ENVELOPE_M),
                'y': list(ONNX_V2_Y_ENVELOPE_M),
                'z': list(ONNX_V2_Z_ENVELOPE_M),
                'tip_axial_offset': list(ONNX_V2_TIP_OFFSET_ENVELOPE_M),
            },
            'stage_flag_thresholds_mm': {'grasp_max_z': ONNX_V2_GRASP_MAX_Z_MM,
                                         'hover_max_z': ONNX_V2_HOVER_MAX_Z_MM},
        }
        self._load()

    # --- lifecycle ---------------------------------------------------------
    def _load(self):
        if not self.path.is_file():
            self.load_error = f'v2 ONNX policy not found: {self.path}'
            return
        try:
            self.sha256 = _sha256_file(self.path)
        except OSError as exc:  # pragma: no cover - unreadable file
            self.load_error = f'v2 ONNX policy unreadable: {exc}'
            return
        if self.expected_sha256 and self.sha256 != self.expected_sha256:
            self.load_error = (
                f'v2 ONNX policy SHA256 mismatch: got {self.sha256}, '
                f'expected {self.expected_sha256}')
            return
        try:
            import onnxruntime as ort
        except ImportError as exc:  # pragma: no cover - runtime missing
            self.load_error = f'onnxruntime unavailable: {exc}'
            return
        try:
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1
            options.log_severity_level = 3
            session = ort.InferenceSession(str(self.path), sess_options=options,
                                          providers=list(self._providers))
        except Exception as exc:  # noqa: BLE001 - any ORT failure means unavailable
            self.load_error = f'v2 ONNX policy could not be loaded: {exc}'
            return
        inputs = {i.name: (tuple(i.shape), i.type) for i in session.get_inputs()}
        outputs = [(o.name, tuple(o.shape), o.type) for o in session.get_outputs()]
        if inputs != {'proprio': ((1, 10), 'tensor(float)'),
                      'target': ((1, 6), 'tensor(float)')}:
            self.load_error = f'unexpected v2 ONNX input contract: {inputs}'
            return
        if outputs != [('target_joints', (1, 5), 'tensor(float)')]:
            self.load_error = f'unexpected v2 ONNX output contract: {outputs}'
            return
        self._session = session
        self.runtime_version = getattr(ort, '__version__', None)
        self.available = True
        self.load_error = None

    def close(self):
        self._session = None
        self.available = False

    @property
    def status(self):
        return {
            'available': bool(self.available),
            'path': str(self.path),
            'sha256': self.sha256,
            'expected_sha256': self.expected_sha256,
            'runtime_version': self.runtime_version,
            'load_error': self.load_error,
            'io_contract': dict(self.io_contract),
        }

    # --- inference ---------------------------------------------------------
    def _require_available(self):
        if not self.available or self._session is None:
            raise OnnxPolicyError(
                f'v2 ONNX 4-DOF policy unavailable ({self.load_error or "not loaded"}); '
                'no PWM will be produced')

    def validate_output(self, out):
        """Validate a raw ``(1, 5)`` policy output; return ``(angles_deg, pwms)``.

        Pure (no model required) so the safety gate itself is unit-testable: the
        disabled wrist_roll must be exactly 0.0 rad, every active joint must stay
        inside the verified +-81.0044559 deg travel, and the quantised PWM must land
        inside [900, 2100].
        """
        arr = np.asarray(out, dtype=np.float64)
        if arr.shape != (1, 5):
            raise OnnxPolicyError(f'invalid v2 ONNX policy output shape {arr.shape}; '
                                  'expected (1, 5)')
        if not np.isfinite(arr).all():
            raise OnnxPolicyError('invalid v2 ONNX policy output: NaN or Inf')
        joints_rad = arr[0]
        if float(joints_rad[4]) != 0.0:
            raise OnnxPolicyError(
                'v2 ONNX policy emitted a non-zero wrist_roll (ID 4) value '
                f'{joints_rad[4]!r}; the channel is hardware-disabled, refusing the plan')
        angles_deg = [float(math.degrees(v)) for v in joints_rad]
        for channel in range(4):
            if abs(angles_deg[channel]) > JOINT_LIMIT_DEG + 1e-9:
                raise OnnxPolicyError(
                    f'v2 ONNX policy joint {JOINT_ORDER_ARM[channel]} = '
                    f'{angles_deg[channel]:.3f} deg exceeds the verified joint limit '
                    f'+-{JOINT_LIMIT_DEG:.6f} deg')
        pwms = _pwms_from_angles_deg(angles_deg)
        return angles_deg, pwms

    def solve(self, target_xyz_mm, *, stage=None, proprio_rad=None,
              tip_axial_offset_mm=0.0):
        """Return validated PWMs (IDs 0..3) for a physical fingertip target (mm)."""
        self._require_available()
        xyz = [float(v) for v in target_xyz_mm[:3]]
        if len(xyz) != 3 or not all(math.isfinite(v) for v in xyz):
            raise OnnxPolicyError('target_xyz_mm must be three finite millimetres')
        x, y, z = xyz
        if type(tip_axial_offset_mm) not in (int, float) \
                or isinstance(tip_axial_offset_mm, bool) \
                or not math.isfinite(float(tip_axial_offset_mm)):
            raise OnnxPolicyError('tip_axial_offset_mm must be a finite number')
        tip_off_mm = float(tip_axial_offset_mm)
        # Envelope checks in METRES, exactly as the trained contract / verify.py.
        x_m, y_m, z_m, tip_m = x / 1000.0, y / 1000.0, z / 1000.0, tip_off_mm / 1000.0
        if not ONNX_V2_X_ENVELOPE_M[0] <= x_m <= ONNX_V2_X_ENVELOPE_M[1]:
            raise OnnxPolicyError(
                f'target x={x_m:.4f} m is outside the verified v2 workspace envelope '
                f'{ONNX_V2_X_ENVELOPE_M} m (fail closed, not reachable)')
        if not ONNX_V2_Y_ENVELOPE_M[0] <= y_m <= ONNX_V2_Y_ENVELOPE_M[1]:
            raise OnnxPolicyError(
                f'target y={y_m:.4f} m is outside the verified v2 workspace envelope '
                f'{ONNX_V2_Y_ENVELOPE_M} m (fail closed, not reachable)')
        if not ONNX_V2_Z_ENVELOPE_M[0] <= z_m <= ONNX_V2_Z_ENVELOPE_M[1]:
            raise OnnxPolicyError(
                f'target z={z_m:.4f} m is outside the verified v2 workspace envelope '
                f'{ONNX_V2_Z_ENVELOPE_M} m (fail closed, not reachable)')
        if not ONNX_V2_TIP_OFFSET_ENVELOPE_M[0] <= tip_m <= \
                ONNX_V2_TIP_OFFSET_ENVELOPE_M[1]:
            raise OnnxPolicyError(
                f'tip_axial_offset_mm={tip_off_mm:.3f} lies outside the verified v2 '
                f'offset envelope {ONNX_V2_TIP_OFFSET_ENVELOPE_M} m (fail closed)')
        try:
            flags = (stage_flags_for_z_mm(z) if stage is None
                     else stage_flags_for_stage(stage))
        except ValueError as exc:
            # Every ONNX-path input violation is one OnnxPolicyError so the caller can
            # honour ``allow_fallback`` uniformly.
            raise OnnxPolicyError(str(exc)) from exc
        stage_code = stage
        if stage is None:
            stage_code = (STAGE_GRASP if flags[0] == 1.0
                          else STAGE_HOVER if flags[1] == 1.0 else STAGE_APPROACH)
        if proprio_rad is None:
            # The policy only consumes proprio as normalised feedback; the zero pose
            # (with the disabled wrist_roll pinned to 0) is the canonical planning
            # input for an open-loop absolute joint target.
            proprio = np.zeros((1, 10), dtype=np.float32)
        else:
            proprio = np.asarray(proprio_rad, dtype=np.float32).reshape(-1)
            if proprio.shape != (10,) or not np.isfinite(proprio).all():
                raise OnnxPolicyError('proprio_rad must be 10 finite values '
                                      '(5 joint angles rad + 5 rates rad/s)')
            proprio = proprio.reshape(1, 10)
            proprio[0, 4] = 0.0  # the disabled wrist_roll feedback is always 0
        target = np.array([[x_m, y_m, z_m, flags[0], flags[1], tip_m]],
                          dtype=np.float32)
        try:
            out, = self._session.run(['target_joints'],
                                     {'proprio': proprio, 'target': target})
        except Exception as exc:  # noqa: BLE001 - any inference failure fails closed
            raise OnnxPolicyError(f'v2 ONNX policy inference failed: {exc}') from exc
        angles_deg, pwms = self.validate_output(out)
        return {
            'solver': 'onnx_4dof_v2',
            'reachable': True,
            'target_xyz_mm': [round(v, 3) for v in xyz],
            'stage': stage_code,
            'stage_flags': list(flags),
            'tip_axial_offset_mm': round(tip_off_mm, 3),
            'fingertip_compensated': True,
            'angles_deg': [round(v, 6) for v in angles_deg],
            'pwms': pwms,
            'id4_rad': 0.0,
            'model_sha256': self.sha256,
            'runtime_version': self.runtime_version,
        }


class Onnx4DofV3PolicySolver:
    """Read-only wrapper around the zero-manual-offset ``s2_ff_target_4dof_v3.onnx``.

    The v3 contract (enforced verbatim from the trained model card / ``verify.py``):

      * ``target`` is ``(1, 7)``: ``[x_m, y_m, z_m, is_pregrasp, is_grasp,
        tip_axial_offset_m, tip_x_bias_m]`` — XYZ, axial offset and physical X bias in
        METRES;
      * stage flags are one-hot in ``[is_pregrasp, is_grasp]`` order;
      * a positive ``tip_x_bias_mm`` advances the commanded nominal FK point by
        ``+tip_x_bias_mm`` along base +X so the physical fingertip lands on the
        requested target with zero manual UI delta-X compensation.

    Every failure mode (missing/corrupt/tampered file, digest mismatch, unavailable
    runtime, non-finite or out-of-envelope input, non-binary stage flags, non-zero
    wrist_roll, joint or PWM soft-limit violation) raises ``OnnxPolicyError``.
    """

    def __init__(self, path=None, *, expected_sha256=DEFAULT_ONNX_V3_POLICY_SHA256,
                 providers=None):
        self.path = resolve_onnx_v3_policy_path(path)
        self.expected_sha256 = expected_sha256
        self.sha256 = None
        self.available = False
        self.load_error = None
        self.runtime_version = None
        self._session = None
        self._providers = tuple(providers) if providers else ('CPUExecutionProvider',)
        self.io_contract = {
            'schema': 'c26-s2-ff-target-4dof-v3',
            'input_names': ['proprio', 'target'],
            'input_shape': [1, 10],
            'proprio_columns': '5 joint angles rad (index 4 = 0) + 5 joint rates rad/s',
            'target_shape': [1, 7],
            'target_columns': ['x_m', 'y_m', 'z_m', 'is_pregrasp', 'is_grasp',
                               'tip_axial_offset_m', 'tip_x_bias_m'],
            'target_units': {'xyz': 'metre', 'stage_flags': 'unitless 0/1',
                             'tip_axial_offset': 'metre', 'tip_x_bias': 'metre'},
            'output_name': 'target_joints',
            'output_shape': [1, 5],
            'joint_names': list(JOINT_ORDER_ARM[:5]),
            'id4_pinned_zero': True,
            'soft_limits': [PWM_SOFT_MIN, PWM_SOFT_MAX],
            'joint_limit_deg': JOINT_LIMIT_DEG,
            'preferred_pitch_deg': 180.0,
            'target_envelope_m': {
                'x': list(ONNX_V3_X_ENVELOPE_M),
                'y': list(ONNX_V3_Y_ENVELOPE_M),
                'z': list(ONNX_V3_Z_ENVELOPE_M),
                'tip_axial_offset': list(ONNX_V3_TIP_OFFSET_ENVELOPE_M),
                'tip_x_bias': list(ONNX_V3_TIP_X_BIAS_ENVELOPE_M),
            },
            'stage_flag_thresholds_mm': {'grasp_max_z': ONNX_V3_GRASP_MAX_Z_MM,
                                         'pregrasp_max_z': ONNX_V3_HOVER_MAX_Z_MM},
            'tip_x_bias_convention': (
                'physical_tip = FK + tip_axial_offset*z_axis - tip_x_bias*[1,0,0]; '
                'positive bias advances the commanded nominal FK point by +bias in +X'),
        }
        self._load()

    # --- lifecycle ---------------------------------------------------------
    def _load(self):
        if not self.path.is_file():
            self.load_error = f'v3 ONNX policy not found: {self.path}'
            return
        try:
            self.sha256 = _sha256_file(self.path)
        except OSError as exc:  # pragma: no cover - unreadable file
            self.load_error = f'v3 ONNX policy unreadable: {exc}'
            return
        if self.expected_sha256 and self.sha256 != self.expected_sha256:
            self.load_error = (
                f'v3 ONNX policy SHA256 mismatch: got {self.sha256}, '
                f'expected {self.expected_sha256}')
            return
        try:
            import onnxruntime as ort
        except ImportError as exc:  # pragma: no cover - runtime missing
            self.load_error = f'onnxruntime unavailable: {exc}'
            return
        try:
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1
            options.log_severity_level = 3
            session = ort.InferenceSession(str(self.path), sess_options=options,
                                          providers=list(self._providers))
        except Exception as exc:  # noqa: BLE001 - any ORT failure means unavailable
            self.load_error = f'v3 ONNX policy could not be loaded: {exc}'
            return
        inputs = {i.name: (tuple(i.shape), i.type) for i in session.get_inputs()}
        outputs = [(o.name, tuple(o.shape), o.type) for o in session.get_outputs()]
        if inputs != {'proprio': ((1, 10), 'tensor(float)'),
                      'target': ((1, 7), 'tensor(float)')}:
            self.load_error = f'unexpected v3 ONNX input contract: {inputs}'
            return
        if outputs != [('target_joints', (1, 5), 'tensor(float)')]:
            self.load_error = f'unexpected v3 ONNX output contract: {outputs}'
            return
        self._session = session
        self.runtime_version = getattr(ort, '__version__', None)
        self.available = True
        self.load_error = None

    def close(self):
        self._session = None
        self.available = False

    @property
    def status(self):
        return {
            'available': bool(self.available),
            'path': str(self.path),
            'sha256': self.sha256,
            'expected_sha256': self.expected_sha256,
            'runtime_version': self.runtime_version,
            'load_error': self.load_error,
            'io_contract': dict(self.io_contract),
        }

    # --- inference ---------------------------------------------------------
    def _require_available(self):
        if not self.available or self._session is None:
            raise OnnxPolicyError(
                f'v3 ONNX 4-DOF policy unavailable ({self.load_error or "not loaded"}); '
                'no PWM will be produced')

    def validate_output(self, out):
        """Validate a raw ``(1, 5)`` policy output; return ``(angles_deg, pwms)``."""
        arr = np.asarray(out, dtype=np.float64)
        if arr.shape != (1, 5):
            raise OnnxPolicyError(f'invalid v3 ONNX policy output shape {arr.shape}; '
                                  'expected (1, 5)')
        if not np.isfinite(arr).all():
            raise OnnxPolicyError('invalid v3 ONNX policy output: NaN or Inf')
        joints_rad = arr[0]
        if float(joints_rad[4]) != 0.0:
            raise OnnxPolicyError(
                'v3 ONNX policy emitted a non-zero wrist_roll (ID 4) value '
                f'{joints_rad[4]!r}; the channel is hardware-disabled, refusing the plan')
        angles_deg = [float(math.degrees(v)) for v in joints_rad]
        for channel in range(4):
            if abs(angles_deg[channel]) > JOINT_LIMIT_DEG + 1e-9:
                raise OnnxPolicyError(
                    f'v3 ONNX policy joint {JOINT_ORDER_ARM[channel]} = '
                    f'{angles_deg[channel]:.3f} deg exceeds the verified joint limit '
                    f'+-{JOINT_LIMIT_DEG:.6f} deg')
        pwms = _pwms_from_angles_deg(angles_deg)
        return angles_deg, pwms

    def solve(self, target_xyz_mm, *, stage=None, proprio_rad=None,
              tip_axial_offset_mm=0.0, tip_x_bias_mm=0.0):
        """Return validated PWMs (IDs 0..3) for a physical fingertip target (mm)."""
        self._require_available()
        xyz = [float(v) for v in target_xyz_mm[:3]]
        if len(xyz) != 3 or not all(math.isfinite(v) for v in xyz):
            raise OnnxPolicyError('target_xyz_mm must be three finite millimetres')
        x, y, z = xyz
        if type(tip_axial_offset_mm) not in (int, float) \
                or isinstance(tip_axial_offset_mm, bool) \
                or not math.isfinite(float(tip_axial_offset_mm)):
            raise OnnxPolicyError('tip_axial_offset_mm must be a finite number')
        if type(tip_x_bias_mm) not in (int, float) \
                or isinstance(tip_x_bias_mm, bool) \
                or not math.isfinite(float(tip_x_bias_mm)):
            raise OnnxPolicyError('tip_x_bias_mm must be a finite number')
        tip_off_mm = float(tip_axial_offset_mm)
        bias_mm = float(tip_x_bias_mm)
        x_m, y_m, z_m = x / 1000.0, y / 1000.0, z / 1000.0
        tip_m, bias_m = tip_off_mm / 1000.0, bias_mm / 1000.0
        if not ONNX_V3_X_ENVELOPE_M[0] <= x_m <= ONNX_V3_X_ENVELOPE_M[1]:
            raise OnnxPolicyError(
                f'target x={x_m:.4f} m is outside the verified v3 workspace envelope '
                f'{ONNX_V3_X_ENVELOPE_M} m (fail closed, not reachable)')
        if not ONNX_V3_Y_ENVELOPE_M[0] <= y_m <= ONNX_V3_Y_ENVELOPE_M[1]:
            raise OnnxPolicyError(
                f'target y={y_m:.4f} m is outside the verified v3 workspace envelope '
                f'{ONNX_V3_Y_ENVELOPE_M} m (fail closed, not reachable)')
        if not ONNX_V3_Z_ENVELOPE_M[0] <= z_m <= ONNX_V3_Z_ENVELOPE_M[1]:
            raise OnnxPolicyError(
                f'target z={z_m:.4f} m is outside the verified v3 workspace envelope '
                f'{ONNX_V3_Z_ENVELOPE_M} m (fail closed, not reachable)')
        if not ONNX_V3_TIP_OFFSET_ENVELOPE_M[0] <= tip_m <= \
                ONNX_V3_TIP_OFFSET_ENVELOPE_M[1]:
            raise OnnxPolicyError(
                f'tip_axial_offset_mm={tip_off_mm:.3f} lies outside the verified v3 '
                f'offset envelope {ONNX_V3_TIP_OFFSET_ENVELOPE_M} m (fail closed)')
        if not ONNX_V3_TIP_X_BIAS_ENVELOPE_M[0] <= bias_m <= \
                ONNX_V3_TIP_X_BIAS_ENVELOPE_M[1]:
            raise OnnxPolicyError(
                f'tip_x_bias_mm={bias_mm:.3f} lies outside the verified v3 bias '
                f'envelope {ONNX_V3_TIP_X_BIAS_ENVELOPE_M} m (fail closed)')
        try:
            flags = (stage_flags_v3_for_z_mm(z) if stage is None
                     else stage_flags_v3_for_stage(stage))
        except ValueError as exc:
            raise OnnxPolicyError(str(exc)) from exc
        stage_code = stage
        if stage is None:
            stage_code = (STAGE_GRASP if flags[1] == 1.0
                          else STAGE_HOVER if flags[0] == 1.0 else STAGE_APPROACH)
        if proprio_rad is None:
            proprio = np.zeros((1, 10), dtype=np.float32)
        else:
            proprio = np.asarray(proprio_rad, dtype=np.float32).reshape(-1)
            if proprio.shape != (10,) or not np.isfinite(proprio).all():
                raise OnnxPolicyError('proprio_rad must be 10 finite values '
                                      '(5 joint angles rad + 5 rates rad/s)')
            proprio = proprio.reshape(1, 10)
            proprio[0, 4] = 0.0  # the disabled wrist_roll feedback is always 0
        target = np.array([[x_m, y_m, z_m, flags[0], flags[1], tip_m, bias_m]],
                          dtype=np.float32)
        try:
            out, = self._session.run(['target_joints'],
                                     {'proprio': proprio, 'target': target})
        except Exception as exc:  # noqa: BLE001 - any inference failure fails closed
            raise OnnxPolicyError(f'v3 ONNX policy inference failed: {exc}') from exc
        angles_deg, pwms = self.validate_output(out)
        return {
            'solver': 'onnx_4dof_v3',
            'reachable': True,
            'target_xyz_mm': [round(v, 3) for v in xyz],
            'effective_target_xyz_mm': [round(x + bias_mm, 3), round(y, 3), round(z, 3)],
            'stage': stage_code,
            'stage_flags': list(flags),
            'tip_axial_offset_mm': round(tip_off_mm, 3),
            'tip_x_bias_mm': round(bias_mm, 3),
            'fingertip_compensated': True,
            'x_bias_compensated': True,
            'angles_deg': [round(v, 6) for v in angles_deg],
            'pwms': pwms,
            'id4_rad': 0.0,
            'model_sha256': self.sha256,
            'runtime_version': self.runtime_version,
        }


def _extract_pixel_center(detection):
    """Extract (cx, cy) from either a dict or a Detection-like object."""
    if isinstance(detection, dict):
        if 'cx' in detection and 'cy' in detection:
            return float(detection['cx']), float(detection['cy'])
        if 'center' in detection and len(detection['center']) == 2:
            return float(detection['center'][0]), float(detection['center'][1])
        if all(k in detection for k in ('x1', 'y1', 'x2', 'y2')):
            return (
                0.5 * (float(detection['x1']) + float(detection['x2'])),
                0.5 * (float(detection['y1']) + float(detection['y2'])),
            )
    for ax, ay in (('cx', 'cy'), ('x', 'y')):
        if hasattr(detection, ax) and hasattr(detection, ay):
            return float(getattr(detection, ax)), float(getattr(detection, ay))
    raise ValueError('detection must expose (cx, cy), center, or (x1, y1, x2, y2)')


def resolve_servo_calibration_path(path=None):
    """Resolve the shared servo calibration file (explicit > env var > Pi default)."""
    if path is not None:
        return Path(path)
    env = os.environ.get(SERVO_CALIBRATION_ENV)
    if env:
        return Path(env)
    return DEFAULT_SERVO_CALIBRATION_PATH


def gripper_provenance(path):
    """Return (calibrated, source) for the persisted gripper block.

    "calibrated" means the operator's 8095 station actually persisted an
    open/close/W offset block for this arm. Anything else -- an absent file, a
    legacy file without the block, or an unreadable file -- is the documented
    library default and is reported as default_fallback instead of being
    silently presented as a measured calibration.
    """
    p = Path(path)
    if not p.is_file():
        return False, 'default_fallback'
    try:
        data = json.loads(p.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return False, 'default_fallback'
    block = data.get('gripper') if isinstance(data, dict) else None
    if isinstance(block, dict) and block:
        return True, 'calibrated'
    return False, 'default_fallback'


class HandEyeGraspBridge:
    """Projects 2D visual-servo detections into 3D base coordinates and 4-axis grasp plans."""

    def __init__(self, *, kin: EyeInHandKinematics | None = None,
                 calib_path=DEFAULT_EYE_IN_HAND,
                 intrinsics_path=DEFAULT_INTRINSICS,
                 servo_calibration_path=None,
                 onnx_policy_path=None,
                 onnx_policy=None,
                 onnx_v2_policy_path=None,
                 onnx_v2_policy=None,
                 onnx_v3_policy_path=None,
                 onnx_v3_policy=None,
                 tip_x_bias_mm=None):
        if kin is None:
            calib = load_eye_in_hand_calibration(calib_path, require_passed=True)
            intr = load_intrinsics_640(intrinsics_path)
            kin = EyeInHandKinematics(calib=calib, intrinsics=intr)
        self.kin = kin
        self.servo_calibration_path = resolve_servo_calibration_path(servo_calibration_path)
        # Fail closed on a corrupt persisted block; legacy/absent files -> documented defaults.
        self.gripper_cfg = load_gripper_calibration(self.servo_calibration_path,
                                                   servo_cfg=kin.calib.get('servo_calibration'))
        # Provenance is reported, never implied: a fallback default is not a
        # measured gripper calibration and must never look like one.
        self.gripper_calibrated, self.gripper_source = gripper_provenance(
            self.servo_calibration_path)
        self.tip_x_bias_mm, self.tip_x_bias_source = resolve_tip_x_bias_mm(
            self.servo_calibration_path, gripper_persisted=self.gripper_calibrated,
            override=tip_x_bias_mm)
        self.onnx_solver = (onnx_policy if isinstance(onnx_policy, Onnx4DofPolicySolver)
                            else Onnx4DofPolicySolver(onnx_policy_path or onnx_policy))
        self.onnx_v2_solver = (
            onnx_v2_policy if isinstance(onnx_v2_policy, Onnx4DofV2PolicySolver)
            else Onnx4DofV2PolicySolver(onnx_v2_policy_path or onnx_v2_policy))
        self.onnx_v3_solver = (
            onnx_v3_policy if isinstance(onnx_v3_policy, Onnx4DofV3PolicySolver)
            else Onnx4DofV3PolicySolver(onnx_v3_policy_path or onnx_v3_policy))

    @property
    def summary(self):
        gate = self.kin.calib.get('stationary_board_gate') or {}
        return {
            'session_id': self.kin.calib.get('session_id'),
            'passed': bool(gate.get('passed')),
            'median_err_mm': gate.get('median_err_mm'),
            'max_err_mm': gate.get('max_err_mm'),
            'translation_mm': list(self.kin.calib.get('translation_mm', [])),
            'euler_xyz_deg': list(self.kin.calib.get('euler_xyz_deg', [])),
            'desk_z_mm': round(self.kin.desk_z_mm, 2),
            'enabled_channels': self.kin.enabled_channels(),
            'gripper': dict(self.gripper_cfg),
            'gripper_calibrated': bool(self.gripper_calibrated),
            'gripper_source': self.gripper_source,
            'tip_x_bias_mm': round(float(self.tip_x_bias_mm), 3),
            'tip_x_bias_source': self.tip_x_bias_source,
            'servo_calibration_path': str(self.servo_calibration_path),
            'solvers': list(GRASP_SOLVERS),
            'onnx_policy': self.onnx_solver.status,
            'onnx_v2_policy': self.onnx_v2_solver.status,
            'onnx_v3_policy': self.onnx_v3_solver.status,
        }

    def localize_detection(self, detection, arm_pose, *,
                           image_size=(640, 480),
                           plane_z_mm=None,
                           object_height_mm=DEFAULT_CUBE_HEIGHT_MM):
        """Project a 2D detection center onto the cube grasp plane z = desk_z + height/2."""
        cx, cy = _extract_pixel_center(detection)
        if not (math.isfinite(cx) and math.isfinite(cy)):
            raise ValueError('detection center must be finite')
        z_target = (
            self.kin.desk_z_mm + 0.5 * float(object_height_mm)
            if plane_z_mm is None
            else float(plane_z_mm)
        )
        proj = self.kin.pixel_to_base_on_plane_mm(
            cx, cy, arm_pose, plane_z_mm=z_target, image_size=image_size
        )
        label = detection.get('label') if isinstance(detection, dict) else getattr(detection, 'label', None)
        score = detection.get('score') if isinstance(detection, dict) else getattr(detection, 'score', None)
        return {
            'label': label,
            'score': None if score is None else round(float(score), 4),
            'image_size': [int(image_size[0]), int(image_size[1])],
            'pixel': [round(cx, 2), round(cy, 2)],
            'pixel_640': proj['pixel_640'],
            'base_xyz_mm': proj['base_xyz_mm'],
            'cam_xyz_mm': proj['cam_xyz_mm'],
            'ray_depth_mm': proj['ray_depth_mm'],
            'plane_z_mm': proj['plane_z_mm'],
        }

    # --- solver dispatch ---------------------------------------------------
    @staticmethod
    def _check_solver(solver):
        if solver not in GRASP_SOLVERS:
            raise ValueError(f'unknown solver {solver!r}; expected one of {GRASP_SOLVERS}')
        return solver

    def proprio_from_pose(self, arm_pose):
        """Measured-state vector (5 joint angles rad + 5 zero rates) from live PWMs.

        The ONNX policy consumes the measured joint state, so planning must feed it
        the same state the arm actually reports instead of a synthetic zero pose.
        The disabled wrist-roll channel is *always* reported as 0 rad.
        """
        if arm_pose is None:
            return None
        angles = self.kin.pwms_to_angles_deg(
            {int(k): int(v) for k, v in arm_pose.items()})
        # ``EyeInHandKinematics.pwms_to_angles_deg`` returns the 5 angles in
        # ``JOINT_ORDER_ARM[:5]`` order (a list, not a mapping).
        q = [math.radians(float(a)) for a in list(angles)[:5]]
        if len(q) != 5:
            raise ValueError('arm_pose did not yield five joint angles')
        q[4] = 0.0
        return np.asarray(q + [0.0] * 5, dtype=np.float64)

    def _solve_target(self, target_xyz_mm, *, solver='analytic_ik',
                      preferred_pitch_deg=170.0, stage=None, proprio_rad=None,
                      tip_axial_offset_mm=0.0, tip_x_bias_mm=0.0):
        """Dispatch one absolute target to the requested solver (no motion)."""
        solver = self._check_solver(solver)
        if solver == 'analytic_ik':
            ik = self.kin.solve_4axis_ik_pwms(
                list(target_xyz_mm), preferred_pitch_deg=preferred_pitch_deg,
                tip_axial_offset_mm=tip_axial_offset_mm)
            ik = dict(ik)
            ik['solver'] = 'analytic_ik'
            if ik.get('pwms'):
                assert 4 not in ik['pwms']  # broken wrist_roll must never appear
            return ik
        if solver == 'onnx_4dof_v3':
            return self.onnx_v3_solver.solve(
                target_xyz_mm, stage=stage, proprio_rad=proprio_rad,
                tip_axial_offset_mm=tip_axial_offset_mm,
                tip_x_bias_mm=tip_x_bias_mm)
        if solver == 'onnx_4dof_v2':
            return self.onnx_v2_solver.solve(
                target_xyz_mm, stage=stage, proprio_rad=proprio_rad,
                tip_axial_offset_mm=tip_axial_offset_mm)
        return self.onnx_solver.solve(target_xyz_mm, stage=stage,
                                      proprio_rad=proprio_rad)

    def _fk_error_mm(self, target_xyz_mm, pwms, *, tip_off_mm=0.0,
                     tip_x_bias_mm=0.0):
        """End-effector error of a PWM solution, measured with the verified FK.

        With ``tip_off_mm`` the metric is the *physical fingertip* error:
        ``fk_xyz + tip_off * R[:, 2] - tip_x_bias * [1, 0, 0]`` versus the requested
        target, i.e. exactly the metric the accepted axial-compensated analytic expert
        reports plus the v3 base-frame X bias.
        """
        if not pwms:
            return None
        pose = {int(ch): int(pwm) for ch, pwm in pwms.items()}
        pose.setdefault(4, SERVO_ZERO_PWM)
        pose.setdefault(5, SERVO_ZERO_PWM)
        T = self.kin.forward_kinematics_mm(pose)
        tip = T[:3, 3] + float(tip_off_mm) * T[:3, 2]
        if tip_x_bias_mm:
            tip = np.asarray(tip, dtype=np.float64) - np.array(
                [float(tip_x_bias_mm), 0.0, 0.0])
        return round(float(np.linalg.norm(np.asarray(tip) - np.asarray(target_xyz_mm))), 4)

    def _plan_with_solver(self, loc, *, solver, pregrasp_clearance_mm, tip_off,
                          preferred_pitch_deg, open_pwm, close_pwm,
                          allow_fallback, stage=None, fallback_reason=None,
                          proprio_rad=None, grasp_z_mm=None,
                          axial_tip_compensation=False, tip_x_bias_mm=0.0):
        """Build pre-grasp/grasp solutions + the 4-step supervised sequence."""
        x, y, z_loc = loc['base_xyz_mm']
        if grasp_z_mm is None:
            base_grasp_z = float(z_loc)
        else:
            if type(grasp_z_mm) not in (int, float) or isinstance(grasp_z_mm, bool) \
                    or not math.isfinite(float(grasp_z_mm)):
                raise ValueError('grasp_z_mm must be a finite number')
            base_grasp_z = float(grasp_z_mm)
        use_axial = bool(axial_tip_compensation) and (solver == 'analytic_ik')
        # v2 consumes the fingertip axial offset as a *model input*, so the commanded
        # target is the physical grasp point itself (no manual FK-origin shift).
        # v3 does the same and additionally consumes the physical gripper X bias.
        use_v3 = solver == 'onnx_4dof_v3'
        use_axial_model = solver in ('onnx_4dof_v2', 'onnx_4dof_v3')
        if use_axial_model:
            command_z = base_grasp_z
            pre_z = base_grasp_z + float(pregrasp_clearance_mm)
            if grasp_z_mm is not None and float(z_loc) > base_grasp_z:
                pre_z = max(pre_z, float(z_loc) + 30.0)
            axial_off = tip_off
        elif use_axial:
            command_z = base_grasp_z
            pre_z = base_grasp_z + float(pregrasp_clearance_mm)
            if grasp_z_mm is not None and float(z_loc) > base_grasp_z:
                pre_z = max(pre_z, float(z_loc) + 30.0)
            axial_off = tip_off
        else:
            command_z = base_grasp_z + tip_off
            pre_z = command_z + float(pregrasp_clearance_mm)
            if grasp_z_mm is not None and float(z_loc) > base_grasp_z:
                # Clicking an object's top face above its grasp waist: keep pre-grasp
                # at least 30 mm clear of the clicked top surface too.
                pre_z = max(pre_z, float(z_loc) + tip_off + 30.0)
            axial_off = 0.0
        fk_tip_off = axial_off if (use_axial or use_axial_model) else 0.0
        fk_x_bias = float(tip_x_bias_mm) if use_v3 else 0.0
        grasp_target = [x, y, command_z]
        pre_target = [x, y, pre_z]
        requested = solver
        used = solver
        fallback_used = False
        fallback_bias_applied = False
        try:
            grasp = self._solve_target(grasp_target, solver=used,
                                       preferred_pitch_deg=preferred_pitch_deg,
                                       stage=stage, proprio_rad=proprio_rad,
                                       tip_axial_offset_mm=axial_off,
                                       tip_x_bias_mm=fk_x_bias)
            pre = self._solve_target(pre_target, solver=used,
                                     preferred_pitch_deg=preferred_pitch_deg,
                                     stage=stage, proprio_rad=proprio_rad,
                                     tip_axial_offset_mm=axial_off,
                                     tip_x_bias_mm=fk_x_bias)
            # Report the same ``fk_err_mm`` metric the analytic expert emits so the
            # operator compares like with like (verified FK on the quantised PWM).
            for sol, xyz in ((grasp, grasp_target), (pre, pre_target)):
                if 'fk_err_mm' not in sol:
                    sol['fk_err_mm'] = self._fk_error_mm(xyz, sol.get('pwms'),
                                                        tip_off_mm=fk_tip_off,
                                                        tip_x_bias_mm=fk_x_bias)
                sol['fingertip_compensated'] = bool(use_axial or use_axial_model)
                sol['tip_axial_offset_mm'] = round(float(axial_off), 3)
                sol['tip_x_bias_mm'] = round(float(fk_x_bias), 3)
                sol['x_bias_compensated'] = bool(use_v3)
        except OnnxPolicyError as exc:
            if not allow_fallback:
                raise
            used = 'analytic_ik'
            fallback_used = True
            fallback_reason = str(exc)
            fb_grasp_target = list(grasp_target)
            fb_pre_target = list(pre_target)
            if use_v3 and fk_x_bias:
                # Explicit analytic fallback emulates the v3 bias by advancing the
                # nominal FK target by +bias along base +X (same physical model).
                fb_grasp_target[0] = float(fb_grasp_target[0]) + fk_x_bias
                fb_pre_target[0] = float(fb_pre_target[0]) + fk_x_bias
                fallback_bias_applied = True
            grasp = self._solve_target(fb_grasp_target, solver=used,
                                       preferred_pitch_deg=preferred_pitch_deg,
                                       tip_axial_offset_mm=axial_off)
            pre = self._solve_target(fb_pre_target, solver=used,
                                     preferred_pitch_deg=preferred_pitch_deg,
                                     tip_axial_offset_mm=axial_off)
            for sol, xyz in ((grasp, fb_grasp_target), (pre, fb_pre_target)):
                sol['fk_err_mm'] = self._fk_error_mm(
                    grasp_target if sol is grasp else pre_target,
                    sol.get('pwms'), tip_off_mm=fk_tip_off,
                    tip_x_bias_mm=fk_x_bias)
                sol['fingertip_compensated'] = bool(use_axial or use_axial_model)
                sol['tip_axial_offset_mm'] = round(float(axial_off), 3)
                sol['tip_x_bias_mm'] = round(float(fk_x_bias), 3)
                sol['x_bias_compensated'] = bool(fallback_bias_applied)
        reachable = bool(grasp.get('reachable') and pre.get('reachable'))
        steps = []
        if reachable:
            pre_pwms = {int(ch): int(pwm) for ch, pwm in pre['pwms'].items()}
            pre_pwms[5] = int(open_pwm)
            grasp_pwms = {int(ch): int(pwm) for ch, pwm in grasp['pwms'].items()}
            grasp_pwms[5] = int(open_pwm)
            close_pwms = {5: int(close_pwm)}
            lift_pwms = {int(ch): int(pwm) for ch, pwm in pre['pwms'].items()}
            lift_pwms[5] = int(close_pwm)
            steps = [
                {'stage': 'pre_grasp', 'pwms': pre_pwms, 'duration_ms': 1000},
                {'stage': 'descend', 'pwms': grasp_pwms, 'duration_ms': 900},
                {'stage': 'close_gripper', 'pwms': close_pwms, 'duration_ms': 500},
                {'stage': 'lift', 'pwms': lift_pwms, 'duration_ms': 900},
            ]
            for step in steps:
                if 4 in step['pwms']:
                    raise RuntimeError('internal safety error: ID 4 must never be commanded')
                for ch, pwm in step['pwms'].items():
                    if not (PWM_SOFT_MIN <= int(pwm) <= PWM_SOFT_MAX):
                        raise RuntimeError(
                            f'internal safety error: channel {ch} PWM {pwm} outside soft limits')
        return {
            'solver': used,
            'requested_solver': requested,
            'fallback_used': fallback_used,
            'fallback_reason': fallback_reason if fallback_used else None,
            'grasp': grasp,
            'pre_grasp': pre,
            'reachable': reachable,
            'steps': steps,
            'grasp_z_mm': round(base_grasp_z, 3),
            'command_z_mm': round(command_z, 3),
            'tip_axial_offset_mm': round(float(fk_tip_off), 3),
            'tip_x_bias_mm': round(float(fk_x_bias), 3),
            'fingertip_compensated': bool(use_axial or use_axial_model),
            'x_bias_compensated': bool(use_v3 and not fallback_used
                                       or fallback_bias_applied),
        }

    def plan_4axis_grasp(self, detection, arm_pose, *,
                         image_size=(640, 480),
                         object_height_mm=DEFAULT_CUBE_HEIGHT_MM,
                         pregrasp_clearance_mm=DEFAULT_PREGRASP_CLEARANCE_MM,
                         preferred_pitch_deg=170.0,
                         gripper_open_pwm=None,
                         gripper_close_pwm=None,
                         tip_z_offset_mm=None,
                         solver='analytic_ik',
                         allow_fallback=False,
                         stage=None,
                         plane_z_mm=None,
                         grasp_z_mm=None,
                         axial_tip_compensation=False,
                         tip_x_bias_mm=None):
        """Build a dry-run 4-axis pre-grasp + grasp plan from one live detection.

        ``solver='analytic_ik'`` uses the verified analytic IK expert;
        ``solver='onnx_4dof'`` uses the accepted v1 ONNX policy;
        ``solver='onnx_4dof_v2'`` uses the accepted 180 deg vertical-priority policy,
        which consumes ``tip_z_offset_mm`` as the ``tip_axial_offset_m`` model input
        (so the commanded target stays the physical grasp point and the network
        compensates the fingertip internally).  With ``allow_fallback=True`` an
        unavailable/failing ONNX policy is reported (``fallback_used=True`` +
        ``fallback_reason``) and the analytic expert is used instead; otherwise it
        fails closed with ``OnnxPolicyError``.

        ``solver='onnx_4dof_v3'`` additionally consumes the physical gripper X bias
        (``tip_x_bias_mm``) so real bench grasps work with zero manual UI ΔX
        compensation.  When ``tip_x_bias_mm`` is omitted the bridge default is 25.0 mm
        if a gripper block has been persisted in ``servo_calibration.json`` (or its
        explicit ``gripper.tip_x_bias_mm`` value), otherwise 0.0 mm.

        Gripper open/close PWM and the fingertip Z offset default to the parameters
        persisted by the 8095 supervised station (``servo_calibration.json``).  For the
        analytic and v1 paths the fingertip offset raises the commanded FK Z so the
        physical fingertip (not the FK origin) meets the grasp plane; it never changes
        the localized cube point.
        """
        solver = self._check_solver(solver)
        cfg = self.gripper_cfg
        open_pwm = int(cfg['open_pwm'] if gripper_open_pwm is None else gripper_open_pwm)
        close_pwm = int(cfg['close_pwm'] if gripper_close_pwm is None else gripper_close_pwm)
        tip_off = float(cfg['tip_z_offset_mm'] if tip_z_offset_mm is None else tip_z_offset_mm)
        if tip_x_bias_mm is None:
            bias_mm, bias_source = float(self.tip_x_bias_mm), self.tip_x_bias_source
        else:
            bias_mm = _validate_tip_x_bias_mm(tip_x_bias_mm, source='kwarg')
            bias_source = 'kwarg'
        loc = self.localize_detection(
            detection, arm_pose, image_size=image_size, object_height_mm=object_height_mm,
            plane_z_mm=plane_z_mm
        )
        core = self._plan_with_solver(
            loc, solver=solver, pregrasp_clearance_mm=pregrasp_clearance_mm,
            tip_off=tip_off, preferred_pitch_deg=preferred_pitch_deg,
            open_pwm=open_pwm, close_pwm=close_pwm, allow_fallback=allow_fallback,
            stage=stage, proprio_rad=self.proprio_from_pose(arm_pose),
            grasp_z_mm=grasp_z_mm, axial_tip_compensation=axial_tip_compensation,
            tip_x_bias_mm=bias_mm)
        out = {
            'motion_enabled': False,
            'calibration_session_id': self.kin.calib.get('session_id'),
            'localization': loc,
            'tip_z_offset_mm': tip_off,
            'tip_x_bias_mm': round(float(bias_mm), 3),
            'tip_x_bias_source': bias_source,
            'gripper_open_pwm': open_pwm,
            'gripper_close_pwm': close_pwm,
            'gripper_calibrated': bool(self.gripper_calibrated),
            'gripper_source': self.gripper_source,
        }
        out.update(core)
        return out

    def compare_solvers(self, detection, arm_pose, *,
                        image_size=(640, 480),
                        object_height_mm=DEFAULT_CUBE_HEIGHT_MM,
                        pregrasp_clearance_mm=DEFAULT_PREGRASP_CLEARANCE_MM,
                        preferred_pitch_deg=170.0,
                        tip_z_offset_mm=None,
                        tip_x_bias_mm=None,
                        plane_z_mm=None,
                        grasp_z_mm=None,
                        axial_tip_compensation=False,
                        solvers=GRASP_SOLVERS):
        """Read-only multi-solver comparison for one detection.

        Always carries the analytic-IK block (``analytic``), the accepted v1 ONNX block
        (``onnx``), the accepted v2 block (``onnx_v2``) and the zero-manual-offset v3
        block (``onnx_v3``); the v1/v2 keys and existing ``agreement`` fields are
        unchanged so existing operators and tests keep working.
        """
        if tuple(solvers) != GRASP_SOLVERS:
            for name in solvers:
                self._check_solver(name)
        cfg = self.gripper_cfg
        tip_off = float(cfg['tip_z_offset_mm'] if tip_z_offset_mm is None else tip_z_offset_mm)
        if tip_x_bias_mm is None:
            bias_mm, bias_source = float(self.tip_x_bias_mm), self.tip_x_bias_source
        else:
            bias_mm = _validate_tip_x_bias_mm(tip_x_bias_mm, source='kwarg')
            bias_source = 'kwarg'
        loc = self.localize_detection(
            detection, arm_pose, image_size=image_size, object_height_mm=object_height_mm,
            plane_z_mm=plane_z_mm)
        out = {
            'motion_enabled': False,
            'calibration_session_id': self.kin.calib.get('session_id'),
            'localization': loc,
            'tip_z_offset_mm': tip_off,
            'tip_x_bias_mm': round(float(bias_mm), 3),
            'tip_x_bias_source': bias_source,
            'gripper_calibrated': bool(self.gripper_calibrated),
            'gripper_source': self.gripper_source,
        }
        analytic = self.plan_4axis_grasp(
            detection, arm_pose, image_size=image_size,
            object_height_mm=object_height_mm,
            pregrasp_clearance_mm=pregrasp_clearance_mm,
            preferred_pitch_deg=preferred_pitch_deg,
            tip_z_offset_mm=tip_off, solver='analytic_ik', plane_z_mm=plane_z_mm,
            grasp_z_mm=grasp_z_mm, axial_tip_compensation=axial_tip_compensation)
        analytic = dict(analytic)
        analytic['end_effector_error_mm'] = (
            analytic['grasp'].get('fk_err_mm')
            if axial_tip_compensation and analytic['grasp'].get('fk_err_mm') is not None
            else self._fk_error_mm(
                analytic['grasp'].get('target_xyz_mm'), analytic['grasp'].get('pwms'))
        )
        analytic.pop('localization', None)
        out['analytic'] = analytic

        onnx_block = {
            'solver': 'onnx_4dof',
            'available': bool(self.onnx_solver.available),
            'model_sha256': self.onnx_solver.sha256,
            'runtime_version': self.onnx_solver.runtime_version,
            'path': str(self.onnx_solver.path),
            'reason': self.onnx_solver.load_error,
            'fallback_used': False,
        }
        plan = None
        if self.onnx_solver.available:
            try:
                plan = self.plan_4axis_grasp(
                    detection, arm_pose, image_size=image_size,
                    object_height_mm=object_height_mm,
                    pregrasp_clearance_mm=pregrasp_clearance_mm,
                    preferred_pitch_deg=preferred_pitch_deg,
                    tip_z_offset_mm=tip_off, solver='onnx_4dof',
                    plane_z_mm=plane_z_mm, grasp_z_mm=grasp_z_mm)
                plan = dict(plan)
                plan['end_effector_error_mm'] = self._fk_error_mm(
                    plan['grasp'].get('target_xyz_mm'), plan['grasp'].get('pwms'))
                plan.pop('localization', None)
                onnx_block.update(plan)
                onnx_block['available'] = True
                onnx_block['reason'] = None
            except (OnnxPolicyError, ValueError) as exc:
                onnx_block['available'] = True
                onnx_block['reason'] = str(exc)
                onnx_block['reachable'] = False
                onnx_block['fallback_used'] = False
                plan = None
        out['onnx'] = onnx_block

        v2_block = {
            'solver': 'onnx_4dof_v2',
            'available': bool(self.onnx_v2_solver.available),
            'model_sha256': self.onnx_v2_solver.sha256,
            'runtime_version': self.onnx_v2_solver.runtime_version,
            'path': str(self.onnx_v2_solver.path),
            'reason': self.onnx_v2_solver.load_error,
            'fallback_used': False,
        }
        if self.onnx_v2_solver.available:
            try:
                plan_v2 = self.plan_4axis_grasp(
                    detection, arm_pose, image_size=image_size,
                    object_height_mm=object_height_mm,
                    pregrasp_clearance_mm=pregrasp_clearance_mm,
                    preferred_pitch_deg=preferred_pitch_deg,
                    tip_z_offset_mm=tip_off, solver='onnx_4dof_v2',
                    plane_z_mm=plane_z_mm, grasp_z_mm=grasp_z_mm,
                    axial_tip_compensation=axial_tip_compensation)
                plan_v2 = dict(plan_v2)
                plan_v2['end_effector_error_mm'] = plan_v2['grasp'].get(
                    'fk_err_mm',
                    self._fk_error_mm(plan_v2['grasp'].get('target_xyz_mm'),
                                      plan_v2['grasp'].get('pwms'),
                                      tip_off_mm=plan_v2.get('tip_axial_offset_mm', 0.0)))
                plan_v2.pop('localization', None)
                v2_block.update(plan_v2)
                v2_block['available'] = True
                v2_block['reason'] = None
            except (OnnxPolicyError, ValueError) as exc:
                v2_block['available'] = True
                v2_block['reason'] = str(exc)
                v2_block['reachable'] = False
                v2_block['fallback_used'] = False
        out['onnx_v2'] = v2_block

        v3_block = {
            'solver': 'onnx_4dof_v3',
            'available': bool(self.onnx_v3_solver.available),
            'model_sha256': self.onnx_v3_solver.sha256,
            'runtime_version': self.onnx_v3_solver.runtime_version,
            'path': str(self.onnx_v3_solver.path),
            'reason': self.onnx_v3_solver.load_error,
            'fallback_used': False,
        }
        if self.onnx_v3_solver.available:
            try:
                plan_v3 = self.plan_4axis_grasp(
                    detection, arm_pose, image_size=image_size,
                    object_height_mm=object_height_mm,
                    pregrasp_clearance_mm=pregrasp_clearance_mm,
                    preferred_pitch_deg=preferred_pitch_deg,
                    tip_z_offset_mm=tip_off, tip_x_bias_mm=bias_mm,
                    solver='onnx_4dof_v3', plane_z_mm=plane_z_mm,
                    grasp_z_mm=grasp_z_mm,
                    axial_tip_compensation=axial_tip_compensation)
                plan_v3 = dict(plan_v3)
                plan_v3['end_effector_error_mm'] = plan_v3['grasp'].get(
                    'fk_err_mm',
                    self._fk_error_mm(
                        plan_v3['grasp'].get('target_xyz_mm'),
                        plan_v3['grasp'].get('pwms'),
                        tip_off_mm=plan_v3.get('tip_axial_offset_mm', 0.0),
                        tip_x_bias_mm=plan_v3.get('tip_x_bias_mm', bias_mm)))
                plan_v3.pop('localization', None)
                v3_block.update(plan_v3)
                v3_block['available'] = True
                v3_block['reason'] = None
            except (OnnxPolicyError, ValueError) as exc:
                v3_block['available'] = True
                v3_block['reason'] = str(exc)
                v3_block['reachable'] = False
                v3_block['fallback_used'] = False
        out['onnx_v3'] = v3_block

        analytic_pwms = (analytic.get('grasp') or {}).get('pwms') or {}
        onnx_pwms = (onnx_block.get('grasp') or {}).get('pwms') or {}
        v2_pwms = (v2_block.get('grasp') or {}).get('pwms') or {}
        v3_pwms = (v3_block.get('grasp') or {}).get('pwms') or {}
        by_channel = {}
        by_channel_v2 = {}
        by_channel_v3 = {}
        deltas = []
        deltas_v2 = []
        deltas_v3 = []
        for channel in (0, 1, 2, 3):
            a = analytic_pwms.get(channel)
            o = onnx_pwms.get(channel)
            row = {'analytic': a, 'onnx': o,
                   'delta': (int(o) - int(a)) if (a is not None and o is not None) else None}
            if row['delta'] is not None:
                deltas.append(abs(row['delta']))
            by_channel[str(channel)] = row
            v = v2_pwms.get(channel)
            row_v2 = {'analytic': a, 'v2': v,
                      'delta': (int(v) - int(a)) if (a is not None and v is not None) else None}
            if row_v2['delta'] is not None:
                deltas_v2.append(abs(row_v2['delta']))
            by_channel_v2[str(channel)] = row_v2
            v3 = v3_pwms.get(channel)
            row_v3 = {'analytic': a, 'v3': v3,
                      'delta': (int(v3) - int(a)) if (a is not None and v3 is not None) else None}
            if row_v3['delta'] is not None:
                deltas_v3.append(abs(row_v3['delta']))
            by_channel_v3[str(channel)] = row_v3
        fk_a = analytic.get('end_effector_error_mm')
        fk_o = onnx_block.get('end_effector_error_mm')
        fk_v2 = v2_block.get('end_effector_error_mm')
        fk_v3 = v3_block.get('end_effector_error_mm')
        out['agreement'] = {
            'both_reachable': bool(analytic.get('reachable')
                                   and onnx_block.get('reachable')),
            'pwm_delta_max': (max(deltas) if deltas else None),
            'pwm_delta_mean': (round(sum(deltas) / len(deltas), 3) if deltas else None),
            'fk_err_delta_mm': (None if (fk_a is None or fk_o is None)
                                else round(abs(float(fk_o) - float(fk_a)), 4)),
            'pwm_by_channel': by_channel,
            'id4_present': bool(4 in analytic_pwms or 4 in onnx_pwms or 4 in v2_pwms
                                or 4 in v3_pwms),
            'channels_compared': sorted({int(k) for k in by_channel}),
            'v2_both_reachable': bool(analytic.get('reachable')
                                      and v2_block.get('reachable')),
            'v2_pwm_delta_max': (max(deltas_v2) if deltas_v2 else None),
            'v2_pwm_delta_mean': (round(sum(deltas_v2) / len(deltas_v2), 3)
                                  if deltas_v2 else None),
            'v2_fk_err_delta_mm': (None if (fk_a is None or fk_v2 is None)
                                   else round(abs(float(fk_v2) - float(fk_a)), 4)),
            'v2_pwm_by_channel': by_channel_v2,
            'v3_both_reachable': bool(analytic.get('reachable')
                                      and v3_block.get('reachable')),
            'v3_pwm_delta_max': (max(deltas_v3) if deltas_v3 else None),
            'v3_pwm_delta_mean': (round(sum(deltas_v3) / len(deltas_v3), 3)
                                  if deltas_v3 else None),
            'v3_fk_err_delta_mm': (None if (fk_a is None or fk_v3 is None)
                                   else round(abs(float(fk_v3) - float(fk_a)), 4)),
            'v3_pwm_by_channel': by_channel_v3,
        }
        out['summary_text'] = self._comparison_text(out)
        return out

    @staticmethod
    def _comparison_text(res):
        a = res['analytic']
        o = res['onnx']
        if not o.get('available'):
            return (f"解析 IK 可达={a.get('reachable')} · ONNX 4 轴不可用"
                    f"（{o.get('reason') or '未找到模型'}）")
        if o.get('reason'):
            return (f"解析 IK 可达={a.get('reachable')} · ONNX 4 轴推理失败：{o['reason']}")
        agr = res['agreement']
        text = (f"解析 IK 可达={a.get('reachable')} 误差 {a.get('end_effector_error_mm')} mm · "
                f"ONNX 4 轴可达={o.get('reachable')} 误差 {o.get('end_effector_error_mm')} mm · "
                f"PWM 最大差 {agr.get('pwm_delta_max')} tick")
        v2 = res.get('onnx_v2') or {}
        if v2.get('available'):
            if v2.get('reason'):
                text += f" · onnx_v2 推理失败：{v2['reason']}"
            else:
                text += (f" · onnx_v2 可达={v2.get('reachable')} 误差 "
                         f"{v2.get('end_effector_error_mm')} mm（180° 垂直优先 + 指尖轴向 "
                         f"{v2.get('tip_axial_offset_mm')} mm）· PWM 最大差 "
                         f"{agr.get('v2_pwm_delta_max')} tick")
        else:
            text += f" · onnx_v2 不可用（{v2.get('reason') or '未找到模型'}）"
        v3 = res.get('onnx_v3') or {}
        if v3.get('available'):
            if v3.get('reason'):
                text += f" · onnx_v3 推理失败：{v3['reason']}"
            else:
                text += (f" · onnx_v3 可达={v3.get('reachable')} 误差 "
                         f"{v3.get('end_effector_error_mm')} mm（180° 垂直优先 + 轴向 "
                         f"{v3.get('tip_axial_offset_mm')} mm + X偏置 "
                         f"{v3.get('tip_x_bias_mm')} mm）· PWM 最大差 "
                         f"{agr.get('v3_pwm_delta_max')} tick")
        else:
            text += f" · onnx_v3 不可用（{v3.get('reason') or '未找到模型'}）"
        return text
