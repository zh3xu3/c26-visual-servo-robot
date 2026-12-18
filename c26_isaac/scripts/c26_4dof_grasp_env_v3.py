"""C26 4-DOF (ID 4 wrist_roll permanently disabled) grasp feed-forward target environment — v3.

Pure-Python + PyTorch; no Isaac Sim, no hardware, single-GPU serial by design.

v3 extends the accepted v2 field truth (180 deg vertical-first tool pitch + open-jaw axial
fingertip offset) with the real physical gripper forward-curl / base-frame X bias
``tip_x_bias_m`` observed on the bench:

  * ``preferred_pitch_deg = 180.0`` — the gripper approaches 90 deg to the ground plane
    (tool pitch vertical) and only tilts forward (``pitch < 180``) when the target is
    beyond the vertical-reach envelope.
  * open-jaw fingertip axial offset ``tip_axial_offset_mm in [-25.0, +10.0]`` along the
    gripper's own axis, i.e. ``L3_eff = 155 + tip_axial_offset_mm`` (implemented in
    ``calibration/arm_hand_eye_tool.py::EyeInHandKinematics.solve_4axis_ik_pwms``).
  * physical gripper X bias ``tip_x_bias_mm in [-10.0, +40.0]``.  Sign convention (matches
    the supervised bench ``前后补偿 ΔX`` control): a positive ``tip_x_bias_mm`` means the
    physical fingertip contact centre sits ``tip_x_bias_mm`` BEHIND the nominal FK tip in
    base ``+X``, so the nominal FK command must be advanced by ``+tip_x_bias_mm`` along
    base ``+X`` to place the physical fingertip on the requested target::

        physical_tip(q) = FK_nominal(q) + tip_axial_offset * z_axis(q)
                          - tip_x_bias_mm * [1, 0, 0]      (base frame, mm)
        effective_ik_target = requested_target + tip_x_bias_mm * [1, 0, 0]

    Therefore ``tip_x_bias_mm = +25`` with target ``(x, y, z)`` commands the same nominal
    FK point as the legacy manual UI ``ΔX = +25`` path with target ``(x + 25, y, z)``,
    but with zero manual compensation.  ``0 mm``, ``+25 mm`` (real bench bias) and
    ``+35 mm`` are the three official offline gate levels.
  * link lengths (mm): L0=100, L1=105, L2=88, L3=155
  * ZX bus servo, 270 deg mode = 7.407 us/deg, zero_pwm=1500, soft limits [900, 2100]
  * ID 0 base_yaw sign +1, ID 1 shoulder_pitch sign -1, ID 2 elbow_pitch sign +1,
    ID 3 wrist_pitch sign -1, ID 4 wrist_roll hardware-disabled (frozen at 0 deg),
    ID 5 gripper sign +1.  ``#004`` must never be commanded.
  * verified desk plane desk_z_mm = -79.4; 30 mm cube grasp centre z = -64.4
  * training/eval workspace X in [150, 240], Y in [-80, 80], Z in [-75, +40] mm,
    tip axial offset in [-25, +10] mm, tip X bias in [-10, +40] mm

Three 4-axis experts live here, in strict dependency order:

``solve_ik_expert``      exact vectorised replica of the accepted analytic API
                         (``solve_4axis_ik_pwms(preferred_pitch_deg=180.0,
                         tip_axial_offset_mm=...)``) called at the effective target
                         ``target + [bias, 0, 0]``, including its 5 deg pitch candidate
                         grid and lexicographic branch score.
``solve_ik_canonical``   the same branch decision with the 5 deg grid replaced by the
                         *continuous* feasibility boundary of the tool pitch, plus an
                         elbow-bent / joint-limit safety margin.
``solve_ik_projection``  projects a predicted joint vector onto the exact solution
                         manifold nearest to that prediction (smooth refinement teacher).

Joint-angle domain: because every active channel has zero_pwm=1500 and the soft limits
are [900, 2100], the feasible joint interval is symmetric:
    |angle| <= (2100-1500)/7.407 deg = 81.0044559 deg.
The actor bounds its output with ``limit * tanh(raw)`` so the commanded PWM after
rounding can never leave [900, 2100] and ID 4 is an exact 0.0 by construction.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ENV_SCHEMA = 'c26-4dof-grasp-env-v3'
MODEL_SCHEMA = 'c26-s2-ff-target-4dof-v3'
WORKTREE = Path(__file__).resolve().parents[2]
JOINT_NAMES = ('base_yaw', 'shoulder_pitch', 'elbow_pitch', 'wrist_pitch', 'wrist_roll')
LINK_MM = (100.0, 105.0, 88.0, 155.0)
L3_NOMINAL_MM = 155.0
SERVO_ZERO_PWM = 1500
SERVO_US_PER_DEG = 7.407
SERVO_SIGNS = (1, -1, 1, -1, 1)  # ID 0..3 active, ID 4 disabled; gripper sign unused here
PWM_MIN, PWM_MAX = 900, 2100
DISABLED_JOINT_INDEX = 4  # wrist_roll / servo ID 4
JOINT_LIMIT_DEG = (PWM_MAX - SERVO_ZERO_PWM) / SERVO_US_PER_DEG  # 81.0044559... deg
JOINT_LIMIT_RAD = math.radians(JOINT_LIMIT_DEG)
DESK_Z_MM = -79.4
CUBE_HEIGHT_MM = 30.0
CUBE_GRASP_Z_MM = DESK_Z_MM + 0.5 * CUBE_HEIGHT_MM  # -64.4
DEFAULT_HOVER_MM = 50.0
TARGET_BOX_MM = {'x': (150.0, 240.0), 'y': (-80.0, 80.0), 'z': (-75.0, 40.0)}

# --- v3 field truth: vertical-first approach + axial tip offset + physical X bias ----
PREFERRED_PITCH_DEG = 180.0
TIP_OFFSET_MM_MIN = -25.0
TIP_OFFSET_MM_MAX = 10.0
TIP_OFFSET_MM_RANGE = (TIP_OFFSET_MM_MIN, TIP_OFFSET_MM_MAX)
TIP_OFFSET_EVAL_MM = (0.0, -10.0, -20.0)   # official v2 axial-offset levels (kept)
TIP_X_BIAS_MM_MIN = -10.0
TIP_X_BIAS_MM_MAX = 40.0
TIP_X_BIAS_MM_RANGE = (TIP_X_BIAS_MM_MIN, TIP_X_BIAS_MM_MAX)
TIP_X_BIAS_EVAL_MM = (0.0, 25.0, 35.0)     # official v3 offline gate levels
PITCH_CANDIDATES_DEG = tuple(sorted(range(115, 186, 5),
                                    key=lambda d: (abs(d - PREFERRED_PITCH_DEG),
                                                   1 if d > PREFERRED_PITCH_DEG else 0)))
PITCH_LO_DEG, PITCH_HI_DEG = 115.0, 180.0

# --- canonical (continuous) expert margins -------------------------------------------
CANONICAL_EL_MIN_DEG = 5.0
CANONICAL_Q_LIMIT_DEG = JOINT_LIMIT_DEG - 0.5           # 80.5044559 deg
CANONICAL_Q_LIMIT_RAD = math.radians(CANONICAL_Q_LIMIT_DEG)
CANONICAL_COS_EL_MAX = math.cos(math.radians(CANONICAL_EL_MIN_DEG))
CANONICAL_PITCH_STEP_DEG = 0.5
CANONICAL_BISECT_ITERS = 30

# Domain randomisation from the task contract.
BACKLASH_DEG = 1.0
TARGET_OBS_NOISE_MM = 2.0
PROPRIO_JITTER_DEG = 4.0

# Stage encoding for the v3 target input's 4th/5th elements (deterministic from Z height).
STAGE_GRASP = 0.0
STAGE_HOVER = 1.0
STAGE_APPROACH = 2.0
STAGE_GRASP_MAX_Z_MM = -55.0
STAGE_HOVER_MAX_Z_MM = -15.0

# Fixed input normalisation (baked into the exported graph, documented in io_contract()).
XYZ_CENTRE_M = (0.195, 0.0, -0.0175)
XYZ_SCALE_M = (0.045, 0.08, 0.0575)
TIP_OFFSET_CENTRE_M = 0.5 * (TIP_OFFSET_MM_MIN + TIP_OFFSET_MM_MAX) / 1000.0
TIP_OFFSET_SCALE_M = 0.5 * (TIP_OFFSET_MM_MAX - TIP_OFFSET_MM_MIN) / 1000.0
TIP_X_BIAS_CENTRE_M = 0.5 * (TIP_X_BIAS_MM_MIN + TIP_X_BIAS_MM_MAX) / 1000.0
TIP_X_BIAS_SCALE_M = 0.5 * (TIP_X_BIAS_MM_MAX - TIP_X_BIAS_MM_MIN) / 1000.0
Q_SCALE_RAD = 1.4      # |q| <= 81.0044 deg = 1.4138 rad
DQ_SCALE_RAD_S = 2.0

# Engineered geometric features (computed INSIDE the exported graph from `target` only).
# They are computed on the *effective* target (x_eff = x + tip_x_bias, y, z), which is the
# point the nominal 4-axis chain must reach so that the biased physical fingertip lands on
# the requested target.  Dimensions match v2: polar radius / azimuth of the effective
# target and the phi=180 deg wrist reach normalised by L1 + L2 = 193 mm.
R_CENTRE_MM = 195.0
R_SCALE_MM = 60.0
YAW_SCALE_RAD = 0.5
D180_CENTRE_MM = 193.0
D180_SCALE_MM = 20.0
D180_Z_OFFSET_MM = L3_NOMINAL_MM - LINK_MM[0]  # 55.0 mm
ENGINEERED_FEATURE_NAMES = ('r_norm', 'yaw_norm', 'd180_norm')


# ---------------------------------------------------------------------------
# Kinematics (translation only; wrist_roll is structurally 0)
# ---------------------------------------------------------------------------
def fk_batch(q_rad: torch.Tensor) -> torch.Tensor:
    """Forward kinematics (N,3) nominal gripper-origin position (mm) for (N,5) joints (rad)."""
    if q_rad.ndim != 2 or q_rad.shape[1] != 5:
        raise ValueError('fk_batch expects (N, 5) joint angles in radians')
    l0, l1, l2, l3 = LINK_MM
    a1 = q_rad[:, 1]
    a2 = q_rad[:, 1] + q_rad[:, 2]
    a3 = q_rad[:, 1] + q_rad[:, 2] + q_rad[:, 3]
    radius = l1 * torch.sin(a1) + l2 * torch.sin(a2) + l3 * torch.sin(a3)
    z = l0 + l1 * torch.cos(a1) + l2 * torch.cos(a2) + l3 * torch.cos(a3)
    yaw = q_rad[:, 0]
    return torch.stack([radius * torch.cos(yaw), radius * torch.sin(yaw), z], dim=-1)


def tip_axis_batch(q_rad: torch.Tensor) -> torch.Tensor:
    """Unit gripper approach axis (third FK rotation column) in base frame, (N,3)."""
    a3 = q_rad[:, 1] + q_rad[:, 2] + q_rad[:, 3]
    yaw = q_rad[:, 0]
    return torch.stack([torch.sin(a3) * torch.cos(yaw),
                        torch.sin(a3) * torch.sin(yaw),
                        torch.cos(a3)], dim=-1)


def effective_target_xyz(target_xyz, tip_x_bias_mm=0.0) -> np.ndarray:
    """Nominal FK point that places the biased physical fingertip on ``target_xyz``.

    ``effective = target + [tip_x_bias_mm, 0, 0]`` (base frame, mm).
    """
    tgt = np.asarray(target_xyz, dtype=np.float64)
    bias = np.asarray(tip_x_bias_mm, dtype=np.float64)
    out = np.array(tgt, dtype=np.float64, copy=True)
    if out.shape[-1] != 3:
        raise ValueError('target_xyz must end in 3 Cartesian coordinates (mm)')
    if bias.ndim == 0:
        out[..., 0] += float(bias)
    else:
        b = bias.reshape(-1)
        if b.size == 1:
            out[..., 0] += float(b[0])
        elif tgt.ndim >= 2 and b.size == tgt.shape[0]:
            out[..., 0] += b
        else:
            raise ValueError('tip_x_bias_mm must be scalar or length N')
    return out


def fk_tip_batch(q_rad: torch.Tensor, tip_offset_mm=0.0, tip_x_bias_mm=0.0) -> torch.Tensor:
    """Differentiable physical fingertip position (N,3) mm.

    ``physical_tip = FK_nominal(q) + tip_offset_mm * z_axis(q) - tip_x_bias_mm * e_x``.
    Both offsets broadcast over rows.
    """
    off = torch.as_tensor(tip_offset_mm, dtype=q_rad.dtype, device=q_rad.device)
    if off.ndim == 1:
        off = off[:, None]
    bias = torch.as_tensor(tip_x_bias_mm, dtype=q_rad.dtype, device=q_rad.device)
    if bias.ndim == 1:
        bias = bias[:, None]
    pos = fk_batch(q_rad) + off * tip_axis_batch(q_rad)
    x_shift = -bias * torch.ones_like(pos[:, 0:1])
    return torch.cat([pos[:, 0:1] + x_shift, pos[:, 1:3]], dim=-1)


def fk_numpy(q_rad) -> np.ndarray:
    q = np.asarray(q_rad, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] != 5:
        raise ValueError('fk_numpy expects (N, 5) joint angles in radians')
    l0, l1, l2, l3 = LINK_MM
    a1 = q[:, 1]
    a2 = q[:, 1] + q[:, 2]
    a3 = q[:, 1] + q[:, 2] + q[:, 3]
    radius = l1 * np.sin(a1) + l2 * np.sin(a2) + l3 * np.sin(a3)
    z = l0 + l1 * np.cos(a1) + l2 * np.cos(a2) + l3 * np.cos(a3)
    return np.stack([radius * np.cos(q[:, 0]), radius * np.sin(q[:, 0]), z], axis=-1)


def tip_axis_numpy(q_rad) -> np.ndarray:
    q = np.asarray(q_rad, dtype=np.float64)
    a3 = q[:, 1] + q[:, 2] + q[:, 3]
    return np.stack([np.sin(a3) * np.cos(q[:, 0]),
                     np.sin(a3) * np.sin(q[:, 0]),
                     np.cos(a3)], axis=-1)


def _broadcast_per_row(values, n, name):
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size == 1:
        return np.full(n, float(arr[0]))
    if arr.size != n:
        raise ValueError(f'{name} must be scalar or length {n}, got {arr.size}')
    return arr.copy()


def _broadcast_offsets(tip_offset_mm, n):
    return _broadcast_per_row(tip_offset_mm, n, 'tip_axial_offset_mm')


def _broadcast_biases(tip_x_bias_mm, n):
    return _broadcast_per_row(tip_x_bias_mm, n, 'tip_x_bias_mm')


def fk_tip_numpy(q_rad, tip_offset_mm=0.0, tip_x_bias_mm=0.0) -> np.ndarray:
    """Physical fingertip position (N,3) mm with axial offset and base-frame X bias."""
    q = np.asarray(q_rad, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] != 5:
        raise ValueError('fk_tip_numpy expects (N, 5) joint angles in radians')
    off = _broadcast_offsets(tip_offset_mm, len(q))
    bias = _broadcast_biases(tip_x_bias_mm, len(q))
    pos = fk_numpy(q) + off[:, None] * tip_axis_numpy(q)
    pos = pos.copy()
    pos[:, 0] -= bias
    return pos


def fk_nominal_required_numpy(q_rad, tip_offset_mm=0.0, tip_x_bias_mm=0.0) -> np.ndarray:
    """Nominal FK chain position (axially extended) required to place the biased tip."""
    q = np.asarray(q_rad, dtype=np.float64)
    off = _broadcast_offsets(tip_offset_mm, len(q))
    bias = _broadcast_biases(tip_x_bias_mm, len(q))
    pos = fk_numpy(q) + off[:, None] * tip_axis_numpy(q)
    pos = pos.copy()
    pos[:, 0] += bias
    return pos


def effective_l3_mm(tip_offset_mm):
    """``L3_eff = 155 + tip_axial_offset_mm`` (mm)."""
    return L3_NOMINAL_MM + np.asarray(tip_offset_mm, dtype=np.float64)


def angles_rad_to_pwms(q5_rad):
    """Convert (N,5) joint angles (rad) to rounded integer PWM ticks (N,5)."""
    q = np.asarray(q5_rad, dtype=np.float64)
    deg = np.degrees(q)
    pwms = np.rint(SERVO_ZERO_PWM + np.asarray(SERVO_SIGNS) * deg * SERVO_US_PER_DEG)
    return pwms.astype(np.int64)


def pwms_to_angles_rad(pwms):
    """Inverse of the verified servo mapping for the 4 active channels (+ frozen ID 4)."""
    p = np.asarray(pwms, dtype=np.float64)
    deg = (p - SERVO_ZERO_PWM) / (np.asarray(SERVO_SIGNS, dtype=np.float64) * SERVO_US_PER_DEG)
    deg = np.array(deg, copy=True)
    deg[..., DISABLED_JOINT_INDEX] = 0.0
    return np.radians(deg)


def stage_from_z(z_mm):
    """Deterministic 3-level stage tag for a base-frame target height."""
    z = np.asarray(z_mm, dtype=np.float64)
    return np.where(z <= STAGE_GRASP_MAX_Z_MM, STAGE_GRASP,
                    np.where(z <= STAGE_HOVER_MAX_Z_MM, STAGE_HOVER, STAGE_APPROACH))


def stage_flags_from_z(z_mm):
    """Two-element stage encoding for the v3 ``target`` input: ``[is_pregrasp, is_grasp]``.

    grasp (z <= -55 mm)       -> [0, 1]
    pregrasp (-55 < z <= -15) -> [1, 0]
    approach (z > -15 mm)     -> [0, 0]

    Two deterministic flags keep the 3-level stage fully recoverable; the first slot is
    the supervised pre-grasp/hover band and the second slot is the grasp waist band.
    """
    z = np.asarray(z_mm, dtype=np.float64).reshape(-1)
    is_grasp = (z <= STAGE_GRASP_MAX_Z_MM).astype(np.float64)
    is_pregrasp = ((z > STAGE_GRASP_MAX_Z_MM)
                   & (z <= STAGE_HOVER_MAX_Z_MM)).astype(np.float64)
    return np.stack([is_pregrasp, is_grasp], axis=-1)


# ---------------------------------------------------------------------------
# 4-axis analytic IK expert #1: exact vectorised replica of the accepted API
# ---------------------------------------------------------------------------
def _pitch_candidates():
    return PITCH_CANDIDATES_DEG


def solve_ik_expert(target_xyz, tip_axial_offset_mm=0.0, tip_x_bias_mm=0.0, *,
                    batch_chunk=200000):
    """Vectorised replica of ``EyeInHandKinematics.solve_4axis_ik_pwms`` (v3 settings).

    The accepted API is called at ``target + [bias, 0, 0]`` as
    ``solve_4axis_ik_pwms(xyz, preferred_pitch_deg=180.0, tip_axial_offset_mm=off)``;
    its branch score is the lexicographic tuple
    ``(abs(phi - 180), 1 if phi > 180 else 0, 0 if elbow_sign > 0 else 1, fk_err)``
    over the 15 pitch candidates 180, 175, 185, 170, ..., 115 deg, and its fk_err is
    evaluated on the QUANTISED servo angles recovered from the rounded PWM ticks.

    Returns dict with per-target ``reachable`` (bool), analytic ``angles_deg`` (N,5),
    quantised ``pwms`` (N,5), ``tip_err_mm`` (physical fingertip error against the
    requested physical target), ``tip_xyz_mm``, ``approach_pitch_deg`` and
    ``elbow_sign``.  Unreachable rows are NaN / -1 / inf.  ``pwms[:, 4]`` is 0 (the
    sentinel for the deliberately uncommanded hardware-disabled ID 4 channel) and
    ``angles_deg[:, 4]`` is exactly 0.0.
    """
    tgt_phys = np.asarray(target_xyz, dtype=np.float64).reshape(-1, 3)
    n = len(tgt_phys)
    off = _broadcast_offsets(tip_axial_offset_mm, n)
    bias = _broadcast_biases(tip_x_bias_mm, n)
    tgt = tgt_phys.copy()
    tgt[:, 0] += bias
    out = {
        'reachable': np.zeros(n, dtype=bool),
        'angles_deg': np.full((n, 5), np.nan),
        'pwms': np.full((n, 5), -1, dtype=np.int64),
        'tip_err_mm': np.full(n, np.inf),
        'tip_xyz_mm': np.full((n, 3), np.nan),
        'approach_pitch_deg': np.full(n, np.nan),
        'elbow_sign': np.full(n, np.nan),
        'effective_target_xyz_mm': tgt.copy(),
    }
    if n == 0:
        return out
    l0, l1, l2, l3 = LINK_MM
    signs = np.asarray(SERVO_SIGNS[:4], dtype=np.float64)
    cands = _pitch_candidates()
    for start in range(0, n, batch_chunk):
        sl = slice(start, min(n, start + batch_chunk))
        xyz = tgt[sl]
        l3e = l3 + off[sl]
        x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
        yaw_deg = np.degrees(np.arctan2(y, x))
        r_target = np.hypot(x, y)
        m = len(xyz)
        best_a = np.full(m, np.inf)   # 1st key: abs(phi - preferred_pitch)
        best_b = np.full(m, np.inf)   # 2nd key: 1 if phi > 180 else 0
        best_c = np.full(m, np.inf)   # 3rd key: elbow-branch rank (API prefers +acos)
        best_d = np.full(m, np.inf)   # 4th key: quantised physical tip error
        best_angles = np.full((m, 5), np.nan)
        best_pwms = np.full((m, 5), -1, dtype=np.int64)
        best_tip = np.full((m, 3), np.nan)
        best_phi = np.full(m, np.nan)
        best_sign = np.full(m, np.nan)
        for phi_deg in cands:
            phi = math.radians(phi_deg)
            r_w = r_target - l3e * math.sin(phi)
            z_w = (z - l0) - l3e * math.cos(phi)
            d2 = r_w * r_w + z_w * z_w
            cos_el = (d2 - l1 * l1 - l2 * l2) / (2.0 * l1 * l2)
            base_ok = np.abs(cos_el) <= 1.0
            cos_el = np.clip(cos_el, -1.0, 1.0)
            key_a = abs(phi_deg - PREFERRED_PITCH_DEG)
            key_b = 1 if phi_deg > PREFERRED_PITCH_DEG else 0
            for el_sign, el_rank in ((1.0, 0.0), (-1.0, 1.0)):
                el = el_sign * np.arccos(cos_el)
                sh = np.arctan2(r_w, z_w) - np.arctan2(l2 * np.sin(el), l1 + l2 * np.cos(el))
                wr = phi - sh - el
                ang = np.stack([np.radians(yaw_deg), sh, el, wr,
                                np.zeros_like(sh)], axis=-1)  # radians, roll frozen
                deg4 = np.degrees(ang[:, :4])
                pwm4 = np.rint(SERVO_ZERO_PWM + signs * deg4 * SERVO_US_PER_DEG)
                valid = base_ok & np.isfinite(ang).all(axis=1)
                valid &= (pwm4 >= PWM_MIN).all(axis=1) & (pwm4 <= PWM_MAX).all(axis=1)
                if not valid.any():
                    continue
                pwms = np.full((m, 5), -1, dtype=np.int64)
                pwms[:, :4] = np.where(valid[:, None], pwm4, -1).astype(np.int64)
                pwms[:, 4] = 0
                # The accepted API verifies the round trip on the QUANTISED servo angles.
                q_quant = np.zeros((m, 5))
                q_quant[:, :4] = np.radians(
                    (pwms[:, :4] - SERVO_ZERO_PWM) / (signs * SERVO_US_PER_DEG))
                tip = fk_tip_numpy(q_quant, off[sl], bias[sl])
                err = np.where(valid, np.linalg.norm(tip - tgt_phys[sl], axis=1), np.inf)
                better = valid & (
                    (key_a < best_a)
                    | ((key_a == best_a) & (key_b < best_b))
                    | ((key_a == best_a) & (key_b == best_b) & (el_rank < best_c))
                    | ((key_a == best_a) & (key_b == best_b) & (el_rank == best_c)
                       & (err < best_d)))
                if not better.any():
                    continue
                best_a[better] = key_a
                best_b[better] = key_b
                best_c[better] = el_rank
                best_d[better] = err[better]
                best_angles[better] = np.degrees(ang[better])
                best_pwms[better] = pwms[better]
                best_tip[better] = tip[better]
                best_phi[better] = phi_deg
                best_sign[better] = el_sign
        reach = np.isfinite(best_d)
        out['reachable'][sl] = reach
        out['angles_deg'][sl] = best_angles
        out['pwms'][sl] = best_pwms
        out['tip_err_mm'][sl] = np.where(reach, best_d, np.inf)
        out['tip_xyz_mm'][sl] = best_tip
        out['approach_pitch_deg'][sl] = best_phi
        out['elbow_sign'][sl] = best_sign
    return out


# ---------------------------------------------------------------------------
# 4-axis analytic IK expert #2: continuous canonical teacher (training labels)
# ---------------------------------------------------------------------------
def _solution_for_pitch(tgt_xyz, l3e, pitch_deg, yaw, r_target):
    """Closed-form 4-axis solution for a per-row tool pitch (degrees), elbow branch +acos.

    All arguments are per-row arrays (``tgt_xyz`` is the effective target).  Returns
    ``(angles_rad (N,5), cos_el (N,))``; column 4 (wrist_roll / ID 4) is exactly 0.
    """
    l0, l1, l2, _ = LINK_MM
    phi = np.radians(np.asarray(pitch_deg, dtype=np.float64))
    r_w = r_target - l3e * np.sin(phi)
    z_w = (tgt_xyz[:, 2] - l0) - l3e * np.cos(phi)
    d2 = r_w * r_w + z_w * z_w
    cos_el = (d2 - l1 * l1 - l2 * l2) / (2.0 * l1 * l2)
    el = np.arccos(np.clip(cos_el, -1.0, 1.0))
    sh = np.arctan2(r_w, z_w) - np.arctan2(l2 * np.sin(el), l1 + l2 * np.cos(el))
    wr = phi - sh - el
    return np.stack([yaw, sh, el, wr, np.zeros_like(sh)], axis=-1), cos_el


def _canonical_feasible(tgt_xyz, l3e, pitch_deg, yaw, r_target):
    """Feasibility of a tool pitch under the canonical reach / joint-limit margins."""
    q, cos_el = _solution_for_pitch(tgt_xyz, l3e, pitch_deg, yaw, r_target)
    ok = (np.abs(cos_el) <= CANONICAL_COS_EL_MAX) & np.isfinite(q).all(axis=1)
    ok &= np.abs(np.degrees(q[:, :4])).max(axis=1) <= CANONICAL_Q_LIMIT_DEG
    return ok, q


def solve_ik_canonical(target_xyz, tip_axial_offset_mm=0.0, tip_x_bias_mm=0.0, *,
                       step_deg=CANONICAL_PITCH_STEP_DEG,
                       bisect_iters=CANONICAL_BISECT_ITERS, batch_chunk=200000):
    """Continuous canonical expert: vertical-first tool pitch, exact analytic solution.

    Solves for the effective target ``target + [tip_x_bias_mm, 0, 0]`` with the same
    branch decision as the accepted API restricted to ``phi <= 180`` (largest feasible
    tool pitch, elbow branch ``+acos``), resolving the boundary continuously by bisection.

    Returns dict with ``reachable`` (N,), ``angles_rad`` (N,5), ``angles_deg`` (N,5),
    ``pwms`` (N,5, index 4 = 0), ``tip_err_mm`` (post-PWM-quantisation physical tip error
    against the requested physical target), ``tip_xyz_mm`` and ``approach_pitch_deg``.
    """
    tgt_phys_all = np.asarray(target_xyz, dtype=np.float64).reshape(-1, 3)
    n = len(tgt_phys_all)
    off_all = _broadcast_offsets(tip_axial_offset_mm, n)
    bias_all = _broadcast_biases(tip_x_bias_mm, n)
    tgt_all = tgt_phys_all.copy()
    tgt_all[:, 0] += bias_all
    out = {
        'reachable': np.zeros(n, dtype=bool),
        'angles_rad': np.full((n, 5), np.nan),
        'angles_deg': np.full((n, 5), np.nan),
        'pwms': np.full((n, 5), -1, dtype=np.int64),
        'tip_err_mm': np.full(n, np.inf),
        'tip_xyz_mm': np.full((n, 3), np.nan),
        'approach_pitch_deg': np.full(n, np.nan),
        'effective_target_xyz_mm': tgt_all.copy(),
    }
    if n == 0:
        return out
    grid = np.arange(PITCH_HI_DEG, PITCH_LO_DEG - 1e-9, -abs(float(step_deg)))
    if len(grid) == 0 or abs(grid[-1] - PITCH_LO_DEG) > 1e-9:
        grid = np.append(grid, PITCH_LO_DEG)
    for start in range(0, n, batch_chunk):
        sl = slice(start, min(n, start + batch_chunk))
        tgt = tgt_all[sl]
        tgt_phys = tgt_phys_all[sl]
        m = len(tgt)
        l3e = L3_NOMINAL_MM + off_all[sl]
        yaw = np.arctan2(tgt[:, 1], tgt[:, 0])
        r_target = np.hypot(tgt[:, 0], tgt[:, 1])
        phi = np.full(m, np.nan)
        found = np.zeros(m, dtype=bool)
        for p in grid:
            ok, _ = _canonical_feasible(tgt, l3e, np.full(m, p), yaw, r_target)
            take = ok & ~found
            if take.any():
                phi[take] = p
                found |= take
        # Refine the winning pitch against the next (infeasible) grid pitch.
        lo = np.where(found, phi, PITCH_LO_DEG)
        hi = np.minimum(lo + abs(float(step_deg)), PITCH_HI_DEG)
        for _ in range(int(bisect_iters)):
            mid = 0.5 * (lo + hi)
            ok, _ = _canonical_feasible(tgt, l3e, mid, yaw, r_target)
            ok &= found
            lo = np.where(ok, mid, lo)
            hi = np.where(ok, hi, mid)
        phi_sel = np.where(found, lo, PITCH_HI_DEG)
        q, _ = _solution_for_pitch(tgt, l3e, phi_sel, yaw, r_target)
        deg5 = np.degrees(q)
        deg = deg5[:, :4]
        good = found & np.isfinite(q).all(axis=1) & \
            (np.abs(deg).max(axis=1) <= CANONICAL_Q_LIMIT_DEG)
        pwm = np.full((m, 5), -1, dtype=np.int64)
        pwm[good, :4] = np.rint(
            SERVO_ZERO_PWM + np.asarray(SERVO_SIGNS[:4]) * deg[good]
            * SERVO_US_PER_DEG).astype(np.int64)
        pwm[good, 4] = 0
        q_quant = np.zeros((m, 5))
        q_quant[good, :4] = np.radians(
            (pwm[good, :4] - SERVO_ZERO_PWM)
            / (np.asarray(SERVO_SIGNS[:4]) * SERVO_US_PER_DEG))
        tip = np.full((m, 3), np.nan)
        tip[good] = fk_tip_numpy(q_quant[good], off_all[sl][good], bias_all[sl][good])
        err = np.full(m, np.inf)
        if good.any():
            err[good] = np.linalg.norm(tip[good] - tgt_phys[good], axis=1)
        out['reachable'][sl] = good
        out['angles_rad'][sl] = np.where(good[:, None], q, np.nan)
        out['angles_deg'][sl] = np.where(good[:, None], deg5, np.nan)
        out['pwms'][sl] = pwm
        out['tip_err_mm'][sl] = err
        out['tip_xyz_mm'][sl] = tip
        out['approach_pitch_deg'][sl] = np.where(good, phi_sel, np.nan)
    return out


# ---------------------------------------------------------------------------
# Exact-solution projection (smooth supervised-refinement teacher)
# ---------------------------------------------------------------------------
def solve_ik_projection(target_xyz, q_ref_rad, tip_axial_offset_mm=0.0,
                        tip_x_bias_mm=0.0, *,
                        phi_lo_deg=PITCH_LO_DEG, phi_hi_deg=PITCH_HI_DEG,
                        phi_step_deg=0.5, refine_iters=30, batch_chunk=200000):
    """Project ``q_ref`` onto the exact 4-axis solution manifold nearest to it.

    The target is the effective target ``target + [bias, 0, 0]``; finds the tool pitch
    <= 180 deg whose exact solution is closest (joint-space L2 over the four active
    joints) to the reference prediction, then refines the pitch with a golden-section
    search.  ``physical_tip(q)`` equals the requested physical target to floating-point
    precision for every valid row.

    Returns dict with ``angles_rad`` (N,5), ``valid`` (N,), ``phi_deg`` (N,).
    """
    tgt_phys_all = np.asarray(target_xyz, dtype=np.float64).reshape(-1, 3)
    ref_all = np.asarray(q_ref_rad, dtype=np.float64)
    n = len(tgt_phys_all)
    if ref_all.shape != (n, 5):
        raise ValueError('q_ref_rad must be (N, 5)')
    off_all = _broadcast_offsets(tip_axial_offset_mm, n)
    bias_all = _broadcast_biases(tip_x_bias_mm, n)
    tgt_all = tgt_phys_all.copy()
    tgt_all[:, 0] += bias_all
    angles = np.full((n, 5), np.nan)
    valid_out = np.zeros(n, dtype=bool)
    phi_out = np.full(n, np.nan)
    if n == 0:
        return {'angles_rad': angles, 'valid': valid_out, 'phi_deg': phi_out}
    grid = np.arange(phi_lo_deg, phi_hi_deg + 1e-9, abs(float(phi_step_deg)))
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    for start in range(0, n, batch_chunk):
        sl = slice(start, min(n, start + batch_chunk))
        tgt = tgt_all[sl]
        ref = ref_all[sl]
        m = len(tgt)
        l3e = L3_NOMINAL_MM + off_all[sl]
        yaw = np.arctan2(tgt[:, 1], tgt[:, 0])
        r_target = np.hypot(tgt[:, 0], tgt[:, 1])
        best_cost = np.full(m, np.inf)
        best_ang = np.full((m, 5), np.nan)
        best_phi = np.full(m, np.nan)
        for p in grid:
            ang, cos_el = _solution_for_pitch(tgt, l3e, np.full(m, p), yaw, r_target)
            ok = (np.abs(cos_el) <= 1.0) & np.isfinite(ang).all(axis=1)
            ok &= np.abs(np.degrees(ang[:, :4])).max(axis=1) <= CANONICAL_Q_LIMIT_DEG
            d = ang[:, :4] - ref[:, :4]
            cost = np.where(ok, np.sum(d * d, axis=1), np.inf)
            better = cost < best_cost
            if better.any():
                best_cost[better] = cost[better]
                best_phi[better] = p
                best_ang[better] = ang[better]
        sel = np.where(np.isfinite(best_cost))[0]
        if len(sel):
            lo = np.maximum(best_phi[sel] - abs(float(phi_step_deg)), phi_lo_deg)
            hi = np.minimum(best_phi[sel] + abs(float(phi_step_deg)), phi_hi_deg)
            cost = best_cost[sel].copy()
            ang = best_ang[sel].copy()
            phi_cur = best_phi[sel].copy()
            t = tgt[sel]
            r = ref[sel][:, :4]
            les = l3e[sel]
            ys = yaw[sel]
            rs = r_target[sel]
            for _ in range(int(refine_iters)):
                c = hi - gr * (hi - lo)
                d_ = lo + gr * (hi - lo)
                ac, cos_c = _solution_for_pitch(t, les, c, ys, rs)
                ad, cos_d = _solution_for_pitch(t, les, d_, ys, rs)
                ok_c = (np.abs(cos_c) <= 1.0) & np.isfinite(ac).all(axis=1)
                ok_d = (np.abs(cos_d) <= 1.0) & np.isfinite(ad).all(axis=1)
                ok_c &= np.abs(np.degrees(ac[:, :4])).max(axis=1) <= CANONICAL_Q_LIMIT_DEG
                ok_d &= np.abs(np.degrees(ad[:, :4])).max(axis=1) <= CANONICAL_Q_LIMIT_DEG
                dc = np.where(ok_c, np.sum((ac[:, :4] - r) ** 2, axis=1), np.inf)
                dd = np.where(ok_d, np.sum((ad[:, :4] - r) ** 2, axis=1), np.inf)
                left = dc <= dd
                hi = np.where(left, d_, hi)
                lo = np.where(left, lo, c)
                cand_cost = np.minimum(dc, dd)
                cand_ang = np.where(left[:, None], ac, ad)
                cand_phi = np.where(left, c, d_)
                upd = cand_cost < cost
                cost = np.where(upd, cand_cost, cost)
                phi_cur = np.where(upd, cand_phi, phi_cur)
                ang = np.where(upd[:, None], cand_ang, ang)
            k = sl_start(sl) + sel
            angles[k] = ang
            phi_out[k] = phi_cur
            valid_out[k] = np.isfinite(ang).all(axis=1)
    if valid_out.any():
        angles[valid_out, 4] = 0.0
    return {'angles_rad': angles, 'valid': valid_out, 'phi_deg': phi_out}


def sl_start(sl: slice) -> int:
    """Start index of a slice (helper for chunked writes)."""
    return 0 if sl.start is None else int(sl.start)


# ---------------------------------------------------------------------------
# Target / observation sampling
# ---------------------------------------------------------------------------
def sample_targets(n, rng, *, include_canonical=True):
    """Uniform targets over the required C26 desk workspace (+ canonical grasp/hover heights)."""
    x = rng.uniform(*TARGET_BOX_MM['x'], size=n)
    y = rng.uniform(*TARGET_BOX_MM['y'], size=n)
    z = rng.uniform(*TARGET_BOX_MM['z'], size=n)
    if include_canonical and n >= 8:
        x[:2] = rng.uniform(*TARGET_BOX_MM['x'], size=2)
        y[:2] = rng.uniform(*TARGET_BOX_MM['y'], size=2)
        z[0] = CUBE_GRASP_Z_MM          # 30 mm cube grasp centre (-64.4)
        z[1] = DESK_Z_MM + DEFAULT_HOVER_MM  # +50 mm supervised hover (-29.4)
    return np.stack([x, y, z], axis=-1)


def sample_tip_offsets(n, rng, *, values=None, include_eval_levels=True):
    """Per-target open-jaw axial fingertip offsets (mm) over the v2 field range."""
    if values is not None:
        v = np.asarray(values, dtype=np.float64).reshape(-1)
        if v.size == 1:
            return np.full(n, float(v[0]))
        if v.size == n:
            return v.copy()
        reps = int(math.ceil(n / v.size))
        return np.tile(v, reps)[:n]
    off = rng.uniform(TIP_OFFSET_MM_MIN, TIP_OFFSET_MM_MAX, size=n)
    if include_eval_levels and n >= 24:
        idx = rng.choice(n, size=len(TIP_OFFSET_EVAL_MM), replace=False)
        off[idx] = np.asarray(TIP_OFFSET_EVAL_MM, dtype=np.float64)
    return off


def sample_tip_x_biases(n, rng, *, values=None, include_eval_levels=True):
    """Per-target physical gripper base-X biases (mm) over the v3 field range."""
    if values is not None:
        v = np.asarray(values, dtype=np.float64).reshape(-1)
        if v.size == 1:
            return np.full(n, float(v[0]))
        if v.size == n:
            return v.copy()
        reps = int(math.ceil(n / v.size))
        return np.tile(v, reps)[:n]
    bias = rng.uniform(TIP_X_BIAS_MM_MIN, TIP_X_BIAS_MM_MAX, size=n)
    if include_eval_levels and n >= 24:
        idx = rng.choice(n, size=len(TIP_X_BIAS_EVAL_MM), replace=False)
        bias[idx] = np.asarray(TIP_X_BIAS_EVAL_MM, dtype=np.float64)
    return bias


def solved_or_zero(angles_deg, n):
    """Replace unreachable (NaN) solutions with zeros so downstream maths stays finite."""
    q = np.array(angles_deg, dtype=np.float64, copy=True)
    if q.shape != (n, 5):
        raise ValueError('angles_deg must be (N, 5)')
    bad = ~np.isfinite(q).all(axis=1)
    if bad.any():
        q[bad] = 0.0
    return q


def sample_proprio(target_xyz, tip_offsets_mm, rng, *, tip_x_biases_mm=0.0,
                   expert=None, jitter_deg=PROPRIO_JITTER_DEG, dq_max=1.5):
    """Sample a plausible measured arm state for each (target, axial offset, X bias).

    Returns (N,10): 5 measured joint angles (rad, index 4 = 0) and 5 joint velocities.
    """
    tgt = np.asarray(target_xyz, dtype=np.float64).reshape(-1, 3)
    n = len(tgt)
    off = _broadcast_offsets(tip_offsets_mm, n)
    bias = _broadcast_biases(tip_x_biases_mm, n)
    if expert is None:
        expert = solve_ik_canonical(tgt, off, bias)
    q = solved_or_zero(expert['angles_deg'], n)
    q = q + rng.uniform(-jitter_deg, jitter_deg, size=(n, 5))
    q[:, 4] = 0.0
    np.clip(q, -JOINT_LIMIT_DEG, JOINT_LIMIT_DEG, out=q)
    q_rad = np.radians(q)
    dq = rng.uniform(-dq_max, dq_max, size=(n, 5))
    dq[:, 4] = 0.0
    return np.concatenate([q_rad, dq], axis=-1)


def make_target_input(xyz_mm, tip_offsets_mm, tip_x_biases_mm=0.0):
    """Assemble the v3 ``target`` tensor input ``(N,7)``.

    Layout: ``[x_m, y_m, z_m, is_pregrasp, is_grasp, tip_axial_offset_m,
    tip_x_bias_m]`` — base-frame metres, exactly as declared in :func:`io_contract`.
    """
    xyz = np.asarray(xyz_mm, dtype=np.float64).reshape(-1, 3)
    off = _broadcast_offsets(tip_offsets_mm, len(xyz))
    bias = _broadcast_biases(tip_x_biases_mm, len(xyz))
    flags = stage_flags_from_z(xyz[:, 2])
    return np.stack([xyz[:, 0] / 1000.0, xyz[:, 1] / 1000.0, xyz[:, 2] / 1000.0,
                     flags[:, 0], flags[:, 1], off / 1000.0, bias / 1000.0], axis=-1)


def build_observation(target_xyz, tip_offsets_mm, rng, *, tip_x_biases_mm=0.0,
                      expert=None, target_noise_mm=TARGET_OBS_NOISE_MM,
                      apply_noise=True, backlash_deg=BACKLASH_DEG):
    """Assemble the (proprio (N,10), target (N,7)) policy inputs.

    Domain randomisation (task contract):
      * target observation noise: uniform +-target_noise_mm on the observed base XYZ;
      * servo backlash: uniform +-backlash_deg added to the measured joints in proprio.
    The returned ``obs_xyz`` / ``obs_off`` / ``obs_bias`` are the observation the policy
    actually sees and therefore also the teacher's commanded target (self-consistent
    supervision).
    """
    tgt = np.asarray(target_xyz, dtype=np.float64).reshape(-1, 3)
    n = len(tgt)
    off = _broadcast_offsets(tip_offsets_mm, n)
    bias = _broadcast_biases(tip_x_biases_mm, n)
    obs_xyz = tgt.copy()
    obs_off = off.copy()
    obs_bias = bias.copy()
    if apply_noise and target_noise_mm > 0:
        obs_xyz += rng.uniform(-target_noise_mm, target_noise_mm, size=(n, 3))
    proprio = sample_proprio(obs_xyz, obs_off, rng, tip_x_biases_mm=obs_bias, expert=expert)
    if apply_noise and backlash_deg > 0:
        proprio[:, :5] += np.radians(rng.uniform(-backlash_deg, backlash_deg, size=(n, 5)))
        proprio[:, 4] = 0.0
    target = make_target_input(obs_xyz, obs_off, obs_bias)
    return proprio, target, obs_xyz, obs_off, obs_bias


# ---------------------------------------------------------------------------
# Policy network
# ---------------------------------------------------------------------------
class Grasp4DofActor(nn.Module):
    """Feed-forward 4-DOF grasp target policy: (proprio, target) -> 5 joint angles (rad).

    Inputs (fixed batch 1 at deployment):
      * ``proprio`` (1,10): measured joint angles (rad) + joint velocities (rad/s)
      * ``target``  (1,7): [x_m, y_m, z_m, is_pregrasp, is_grasp, tip_axial_offset_m,
        tip_x_bias_m]
    Output:
      * ``target_joints`` (1,5) rad, index 4 (wrist_roll / ID 4) is exactly 0.0 and the
        active joint magnitudes stay strictly below the verified 81.0044559 deg PWM limit.
    """

    INPUT_NAMES = ('proprio', 'target')
    OUTPUT_NAMES = ('target_joints',)
    PROPRIO_DIM = 10
    TARGET_DIM = 7
    ACTION_DIM = 5
    N_ENGINEERED = len(ENGINEERED_FEATURE_NAMES)
    INPUT_DIM = PROPRIO_DIM + TARGET_DIM + N_ENGINEERED
    HIDDEN = (512, 512, 256)

    def __init__(self, hidden=HIDDEN):
        super().__init__()
        layers = []
        last = self.INPUT_DIM
        for width in hidden:
            layers += [nn.Linear(last, width), nn.SiLU()]
            last = width
        layers += [nn.Linear(last, 4)]
        self.net = nn.Sequential(*layers)
        self.register_buffer('tanh_limit', torch.tensor(JOINT_LIMIT_RAD, dtype=torch.float32))
        self.register_buffer('xyz_centre', torch.tensor(XYZ_CENTRE_M, dtype=torch.float32))
        self.register_buffer('xyz_scale', torch.tensor(XYZ_SCALE_M, dtype=torch.float32))
        self.register_buffer('off_centre',
                             torch.tensor([TIP_OFFSET_CENTRE_M], dtype=torch.float32))
        self.register_buffer('off_scale',
                             torch.tensor([TIP_OFFSET_SCALE_M], dtype=torch.float32))
        self.register_buffer('bias_centre',
                             torch.tensor([TIP_X_BIAS_CENTRE_M], dtype=torch.float32))
        self.register_buffer('bias_scale',
                             torch.tensor([TIP_X_BIAS_SCALE_M], dtype=torch.float32))
        self.register_buffer('r_centre',
                             torch.tensor([R_CENTRE_MM], dtype=torch.float32))
        self.register_buffer('r_scale', torch.tensor([R_SCALE_MM], dtype=torch.float32))
        self.register_buffer('yaw_scale',
                             torch.tensor([YAW_SCALE_RAD], dtype=torch.float32))
        self.register_buffer('d180_centre',
                             torch.tensor([D180_CENTRE_MM], dtype=torch.float32))
        self.register_buffer('d180_scale',
                             torch.tensor([D180_SCALE_MM], dtype=torch.float32))
        self.register_buffer('d180_z_offset',
                             torch.tensor([D180_Z_OFFSET_MM], dtype=torch.float32))
        self.register_buffer('mm', torch.tensor([1000.0], dtype=torch.float32))

    def forward(self, proprio: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # Physical-unit normalisation is baked into the exported graph.
        xyz_m = target[:, 0:3]
        off_m = target[:, 5:6]
        bias_m = target[:, 6:7]
        # Engineered geometric features, derived from `target` only (no extra inputs).
        # They use the effective target x_eff = x + tip_x_bias (the nominal FK point).
        x_mm = xyz_m[:, 0:1] * self.mm
        y_mm = xyz_m[:, 1:2] * self.mm
        z_mm = xyz_m[:, 2:3] * self.mm
        off_mm = off_m * self.mm
        bias_mm = bias_m * self.mm
        x_eff_mm = x_mm + bias_mm
        r_mm = torch.sqrt(x_eff_mm * x_eff_mm + y_mm * y_mm)
        yaw = torch.atan2(y_mm, x_eff_mm)
        d180_mm = torch.sqrt(r_mm * r_mm
                             + (z_mm + self.d180_z_offset + off_mm) ** 2)
        inp = torch.cat([
            proprio[:, 0:5] / Q_SCALE_RAD,
            proprio[:, 5:10] / DQ_SCALE_RAD_S,
            (xyz_m - self.xyz_centre) / self.xyz_scale,
            target[:, 3:5],
            (off_m - self.off_centre) / self.off_scale,
            (bias_m - self.bias_centre) / self.bias_scale,
            (r_mm - self.r_centre) / self.r_scale,
            yaw / self.yaw_scale,
            (d180_mm - self.d180_centre) / self.d180_scale,
        ], dim=-1)
        raw = self.net(inp)
        q4 = self.tanh_limit * torch.tanh(raw)
        zeros = torch.zeros_like(q4[..., :1])
        return torch.cat([q4, zeros], dim=-1)


def count_parameters(module):
    return int(sum(p.numel() for p in module.parameters()))


def set_seed(seed: int):
    torch.manual_seed(int(seed))
    np.random.seed(int(seed) % (2 ** 32))


# ---------------------------------------------------------------------------
# Scoring / gates
# ---------------------------------------------------------------------------
def score_commands(q_rad, targets_xyz, tip_offsets_mm=0.0, tip_x_biases_mm=0.0):
    """Score an absolute joint-target command vector against physical tip targets.

    The command is quantised with the verified servo mapping (round to integer PWM ticks),
    the executed joints are recovered from those ticks, and the PHYSICAL fingertip position
    (FK + axial offset along wrist Z - tip_x_bias along base X) is compared with the target.
    """
    q = np.asarray(q_rad, dtype=np.float64)
    tgt = np.asarray(targets_xyz, dtype=np.float64).reshape(-1, 3)
    if q.shape != (len(tgt), 5):
        raise ValueError('q_rad must be (N, 5)')
    off = _broadcast_offsets(tip_offsets_mm, len(tgt))
    bias = _broadcast_biases(tip_x_biases_mm, len(tgt))
    pwms = angles_rad_to_pwms(q)
    active = pwms[:, :4]
    violations = int(np.count_nonzero((active < PWM_MIN) | (active > PWM_MAX)))
    deg = np.degrees(q)
    joint_limit_violations = int(np.count_nonzero(
        np.abs(deg[:, :4]) > JOINT_LIMIT_DEG + 1e-9))
    id4_nonzero = int(np.count_nonzero(q[:, 4] != 0.0))
    tip = fk_tip_numpy(pwms_to_angles_rad(pwms), off, bias)
    err = np.linalg.norm(tip - tgt, axis=1)
    return {
        'n': int(len(tgt)),
        'errors_mm': err,
        'median_mm': round(float(np.median(err)), 4),
        'p95_mm': round(float(np.percentile(err, 95)), 4),
        'max_mm': round(float(np.max(err)), 4),
        'mean_mm': round(float(np.mean(err)), 4),
        'soft_limit_violations': violations,
        'soft_limit_violation_rate': round(violations / max(1, active.size), 6),
        'joint_limit_violations': joint_limit_violations,
        'id4_nonzero': id4_nonzero,
        'id4_nonzero_rate': round(id4_nonzero / max(1, len(tgt)), 6),
        'wrist_roll_max_abs_rad': float(np.abs(q[:, 4]).max()) if len(q) else 0.0,
        'max_abs_active_deg': float(np.abs(deg[:, :4]).max()) if len(q) else 0.0,
        'pwm_min': int(active.min()) if active.size else 0,
        'pwm_max': int(active.max()) if active.size else 0,
        'tip_x_bias_mm_min': float(np.min(bias)) if len(bias) else 0.0,
        'tip_x_bias_mm_max': float(np.max(bias)) if len(bias) else 0.0,
    }


GATE = {'median_mm_max': 0.5, 'p95_mm_max': 1.0, 'max_mm_max': 2.0,
        'soft_limit_violations_max': 0, 'id4_nonzero_max': 0}


def gate_passed(score):
    """Official v3 offline gate (physical fingertip error + safety)."""
    return bool(score['median_mm'] <= GATE['median_mm_max']
                and score['p95_mm'] <= GATE['p95_mm_max']
                and score['max_mm'] <= GATE['max_mm_max']
                and score['soft_limit_violations'] <= GATE['soft_limit_violations_max']
                and score['id4_nonzero'] <= GATE['id4_nonzero_max'])


# ---------------------------------------------------------------------------
# Self-checks
# ---------------------------------------------------------------------------
def expert_consistency_report(api_solver, n=500, seed=20261218):
    """Prove the vectorised v3 expert matches the accepted analytic IK API exactly.

    ``api_solver`` must be ``EyeInHandKinematics.solve_4axis_ik_pwms``; it is called with
    the v2 field settings ``preferred_pitch_deg=180.0, tip_axial_offset_mm=...`` at the
    effective target ``target + [tip_x_bias_mm, 0, 0]``.
    """
    rng = np.random.default_rng(int(seed))
    tgt = sample_targets(n, rng)
    off = sample_tip_offsets(n, rng)
    bias = sample_tip_x_biases(n, rng)
    vec = solve_ik_expert(tgt, off, bias)
    tgt_eff = tgt.copy()
    tgt_eff[:, 0] += bias
    mismatch_pwm = 0
    mismatch_reach = 0
    mismatch_pitch = 0
    mismatch_sign = 0
    max_angle_diff = 0.0
    max_err_diff = 0.0
    id4_nonzero = 0
    api_reachable = 0
    channels = (0, 1, 2, 3)
    for i in range(n):
        api = api_solver([float(v) for v in tgt_eff[i]],
                         preferred_pitch_deg=PREFERRED_PITCH_DEG,
                         tip_axial_offset_mm=float(off[i]))
        api_ok = bool(api['reachable'])
        api_reachable += int(api_ok)
        if api_ok != bool(vec['reachable'][i]):
            mismatch_reach += 1
            continue
        if not api_ok:
            continue
        if [int(api['pwms'][ch]) for ch in channels] != \
                [int(vec['pwms'][i, ch]) for ch in channels]:
            mismatch_pwm += 1
        if abs(float(api['approach_pitch_deg'])
               - float(vec['approach_pitch_deg'][i])) > 1e-9:
            mismatch_pitch += 1
        el = float(api['angles_deg']['elbow_pitch'])
        if (el >= 0.0) != (float(vec['angles_deg'][i, 2]) >= 0.0):
            mismatch_sign += 1
        if float(vec['angles_deg'][i, 4]) != 0.0 or int(vec['pwms'][i, 4]) != 0:
            id4_nonzero += 1
        for j, name in enumerate(JOINT_NAMES[:4]):
            max_angle_diff = max(max_angle_diff,
                                 abs(float(api['angles_deg'][name])
                                     - float(vec['angles_deg'][i, j])))
        # The API reports fk_err_mm after quantised PWM FK with the axial offset.
        api_eff = np.array([float(v) for v in tgt_eff[i]])
        api_eff[0] -= float(bias[i])
        # Recompute the same physical tip error the API's fk_err reports on the
        # effective target shifted back into physical coordinates.
        max_err_diff = max(max_err_diff,
                           abs(float(api['fk_err_mm']) - float(vec['tip_err_mm'][i])))
        del api_eff
    return {
        'targets': int(n),
        'seed': int(seed),
        'preferred_pitch_deg': PREFERRED_PITCH_DEG,
        'tip_offset_range_mm': list(TIP_OFFSET_MM_RANGE),
        'tip_x_bias_range_mm': list(TIP_X_BIAS_MM_RANGE),
        'api_reachable': int(api_reachable),
        'vectorised_reachable': int(vec['reachable'].sum()),
        'reach_mismatches': int(mismatch_reach),
        'pwm_mismatches': int(mismatch_pwm),
        'pitch_mismatches': int(mismatch_pitch),
        'elbow_sign_mismatches': int(mismatch_sign),
        'id4_nonzero_rows': int(id4_nonzero),
        'max_angle_diff_deg': round(max_angle_diff, 9),
        'max_tip_err_diff_mm': round(max_err_diff, 9),
        'angle_tolerance_deg': 0.005,
        'tip_err_tolerance_mm': 0.0005,
        'passed': bool(mismatch_reach == 0 and mismatch_pwm == 0 and mismatch_pitch == 0
                       and mismatch_sign == 0 and id4_nonzero == 0
                       and max_angle_diff <= 0.0050001
                       and max_err_diff <= 0.0005001),
    }


def canonical_expert_report(n=2048, seed=20261218):
    """Prove the continuous canonical expert is exact, safe, smooth and well-covering."""
    rng = np.random.default_rng(int(seed))
    tgt = sample_targets(n, rng)
    off = sample_tip_offsets(n, rng)
    bias = sample_tip_x_biases(n, rng)
    exp = solve_ik_canonical(tgt, off, bias)
    ok = exp['reachable']
    q = exp['angles_rad'][ok]
    analytic = np.linalg.norm(fk_tip_numpy(q, off[ok], bias[ok]) - tgt[ok], axis=1)
    deg = np.degrees(q[:, :4])
    pwms = exp['pwms'][ok][:, :4]
    # Continuity: a 0.05 mm target/offset/bias step must not move any joint by > 0.5 deg.
    base_t, base_o, base_b = tgt[:400], off[:400], bias[:400]
    qa = solve_ik_canonical(base_t, base_o, base_b)
    d = rng.normal(size=base_t.shape)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    qb = solve_ik_canonical(base_t + 0.05 * d, base_o, base_b)
    qc = solve_ik_canonical(base_t, base_o + 0.05, base_b)
    qd = solve_ik_canonical(base_t, base_o, base_b + 0.05)
    both = qa['reachable'] & qb['reachable']
    both_off = qa['reachable'] & qc['reachable']
    both_bias = qa['reachable'] & qd['reachable']
    jump = np.degrees(np.abs(qb['angles_rad'][both, :4]
                             - qa['angles_rad'][both, :4]).max(axis=1)) if both.any() else [0.0]
    jump_off = np.degrees(np.abs(qc['angles_rad'][both_off, :4]
                                 - qa['angles_rad'][both_off, :4]).max(axis=1)) \
        if both_off.any() else [0.0]
    jump_bias = np.degrees(np.abs(qd['angles_rad'][both_bias, :4]
                                  - qa['angles_rad'][both_bias, :4]).max(axis=1)) \
        if both_bias.any() else [0.0]
    per_level = {}
    for lvl in TIP_OFFSET_EVAL_MM:
        e = solve_ik_canonical(tgt, np.full(n, lvl), np.zeros(n))
        per_level[f'{lvl:g}'] = {
            'reachable_rate': round(float(e['reachable'].mean()), 6),
            'quant_median_mm': round(float(np.median(e['tip_err_mm'][e['reachable']])), 4),
            'quant_p95_mm': round(float(np.percentile(e['tip_err_mm'][e['reachable']], 95)), 4),
        }
    per_bias_level = {}
    for lvl in TIP_X_BIAS_EVAL_MM:
        e = solve_ik_canonical(tgt, np.zeros(n), np.full(n, lvl))
        per_bias_level[f'{lvl:g}'] = {
            'reachable_rate': round(float(e['reachable'].mean()), 6),
            'quant_median_mm': round(float(np.median(e['tip_err_mm'][e['reachable']])), 4),
            'quant_p95_mm': round(float(np.percentile(e['tip_err_mm'][e['reachable']], 95)), 4),
        }
    return {
        'targets': int(n),
        'seed': int(seed),
        'reachable': int(ok.sum()),
        'reachable_rate': round(float(ok.mean()), 6),
        'max_analytic_tip_err_mm': round(float(analytic.max()) if ok.any() else 0.0, 12),
        'max_abs_active_deg': round(float(np.abs(deg).max()) if ok.any() else 0.0, 9),
        'joint_limit_deg': CANONICAL_Q_LIMIT_DEG,
        'pwm_min': int(pwms.min()) if pwms.size else 0,
        'pwm_max': int(pwms.max()) if pwms.size else 0,
        'pwm_violations': int(np.count_nonzero((pwms < PWM_MIN) | (pwms > PWM_MAX))),
        'id4_nonzero_rows': int(np.count_nonzero(exp['angles_rad'][ok][:, 4] != 0.0)),
        'quantised_tip_error_mm': {
            'median': round(float(np.median(exp['tip_err_mm'][ok])) if ok.any() else 0.0, 4),
            'p95': round(float(np.percentile(exp['tip_err_mm'][ok], 95)) if ok.any() else 0.0, 4),
            'max': round(float(exp['tip_err_mm'][ok].max()) if ok.any() else 0.0, 4),
        },
        'continuity': {
            'target_step_mm': 0.05,
            'max_joint_jump_deg': round(float(np.max(jump)), 6),
            'p99_joint_jump_deg': round(float(np.percentile(jump, 99)), 6),
            'max_joint_jump_deg_per_offset_mm': round(float(np.max(jump_off)), 6),
            'p99_joint_jump_deg_per_offset_mm': round(float(np.percentile(jump_off, 99)), 6),
            'max_joint_jump_deg_per_bias_mm': round(float(np.max(jump_bias)), 6),
            'p99_joint_jump_deg_per_bias_mm': round(float(np.percentile(jump_bias, 99)), 6),
            'samples': int(both.sum()),
            'note': 'the label field is continuous; isolated rows that sit on a joint-limit '
                    'or reach boundary have a large local derivative (position-neutral '
                    'direction), which is why the gate is on the 99th percentile',
        },
        'per_offset_level': per_level,
        'per_bias_level': per_bias_level,
        'passed': bool(ok.mean() > 0.95
                       and (not ok.any() or float(analytic.max()) < 1e-9)
                       and (not ok.any() or float(np.abs(deg).max()) <= CANONICAL_Q_LIMIT_DEG + 1e-9)
                       and float(np.percentile(jump, 99)) < 0.5
                       and float(np.percentile(jump_off, 99)) < 0.5
                       and float(np.percentile(jump_bias, 99)) < 0.5
                       and float(np.max(jump)) < 5.0
                       and float(np.max(jump_off)) < 5.0
                       and float(np.max(jump_bias)) < 5.0),
    }


def projection_selfcheck(n=256, seed=20261218):
    """Every projection must reach its target exactly and stay inside the joint limits."""
    rng = np.random.default_rng(int(seed))
    tgt = sample_targets(n, rng)
    off = sample_tip_offsets(n, rng)
    bias = sample_tip_x_biases(n, rng)
    ref = np.radians(np.stack([np.zeros(n), np.full(n, 45.0), np.full(n, 40.0),
                               np.full(n, 85.0), np.zeros(n)], axis=-1))
    proj = solve_ik_projection(tgt, ref, off, bias)
    ok = proj['valid']
    out = {'targets': int(n), 'valid': int(ok.sum()),
           'valid_rate': round(float(ok.mean()), 6),
           'max_analytic_tip_err_mm': 0.0, 'max_abs_deg': 0.0, 'id4_nonzero': 0}
    if ok.any():
        pos = fk_tip_numpy(proj['angles_rad'][ok], off[ok], bias[ok])
        err = np.linalg.norm(pos - tgt[ok], axis=1)
        deg = np.degrees(proj['angles_rad'][ok])
        out['max_analytic_tip_err_mm'] = round(float(err.max()), 12)
        out['max_abs_deg'] = round(float(np.abs(deg[:, :4]).max()), 6)
        out['id4_nonzero'] = int(np.count_nonzero(proj['angles_rad'][ok][:, 4]))
        out['passed'] = bool(ok.mean() > 0.95 and float(err.max()) < 1e-6
                             and float(np.abs(deg[:, :4]).max())
                             <= CANONICAL_Q_LIMIT_DEG + 1e-9
                             and out['id4_nonzero'] == 0)
    else:
        out['passed'] = False
    return out


# ---------------------------------------------------------------------------
# Provenance / contract
# ---------------------------------------------------------------------------
def artifact_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def calibration_provenance():
    """Hash the immutable verified calibration truth used by this environment."""
    eye = WORKTREE / 'calibration' / 'eye_in_hand_c26_20261208.json'
    intr = WORKTREE / 'calibration' / 'charuco_intrinsics_640x480.json'
    data = json.loads(eye.read_text(encoding='utf-8'))
    return {
        'eye_in_hand_path': str(eye),
        'eye_in_hand_sha256': artifact_sha256(eye),
        'intrinsics_path': str(intr),
        'intrinsics_sha256': artifact_sha256(intr),
        'eye_in_hand_session_id': data.get('session_id'),
        'T_cam2gripper_mm': data.get('T_cam2gripper_mm'),
        'desk_z_mm': DESK_Z_MM,
        'link_lengths_mm': list(LINK_MM),
        'servo': {
            'zero_pwm': SERVO_ZERO_PWM,
            'us_per_deg': SERVO_US_PER_DEG,
            'signs': list(SERVO_SIGNS),
            'min_pwm': PWM_MIN,
            'max_pwm': PWM_MAX,
            'disabled_joint_index': DISABLED_JOINT_INDEX,
            'disabled_joint': 'wrist_roll (ID 4)',
        },
        'joint_limit_deg': JOINT_LIMIT_DEG,
        'target_box_mm': TARGET_BOX_MM,
        'cube_grasp_z_mm': CUBE_GRASP_Z_MM,
        'backlash_deg': BACKLASH_DEG,
        'target_obs_noise_mm': TARGET_OBS_NOISE_MM,
        'preferred_pitch_deg': PREFERRED_PITCH_DEG,
        'tip_axial_offset_mm_range': list(TIP_OFFSET_MM_RANGE),
        'tip_x_bias_mm_range': list(TIP_X_BIAS_MM_RANGE),
        'tip_x_bias_convention': (
            'physical_tip = FK_nominal(q) + tip_axial_offset*z_axis(q) - tip_x_bias*[1,0,0] '
            '(base frame, mm); positive bias advances the commanded nominal FK point by '
            '+tip_x_bias along base +X, equivalent to legacy manual UI delta X = +bias'),
        'l3_nominal_mm': L3_NOMINAL_MM,
    }


def io_contract():
    return {
        'schema': MODEL_SCHEMA,
        'inputs': {
            'proprio': {'shape': [1, 10], 'dtype': 'float32',
                        'meaning': 'measured joint angles (rad, index 4 = 0) then joint '
                                   'velocities (rad/s)'},
            'target': {'shape': [1, 7], 'dtype': 'float32',
                       'meaning': '[x_m, y_m, z_m, is_pregrasp, is_grasp, '
                                  'tip_axial_offset_m, tip_x_bias_m] '
                                  '(base frame, metres)'},
        },
        'outputs': {
            'target_joints': {'shape': [1, 5], 'dtype': 'float32',
                              'meaning': 'absolute joint targets (rad); index 4 = '
                                         'wrist_roll = exactly 0.0'},
        },
        'joint_names': list(JOINT_NAMES),
        'joint_limit_deg': JOINT_LIMIT_DEG,
        'id4_pinned_zero': True,
        'target_units': {'xyz': 'metre', 'stage_flags': 'unitless 0/1',
                         'tip_axial_offset': 'metre', 'tip_x_bias': 'metre'},
        'target_columns': ['x_m', 'y_m', 'z_m', 'is_pregrasp', 'is_grasp',
                           'tip_axial_offset_m', 'tip_x_bias_m'],
        'stage_flags': {'encoding': '[is_pregrasp, is_grasp]',
                        'grasp': [0, 1], 'pregrasp': [1, 0], 'approach': [0, 0],
                        'thresholds_mm': [STAGE_GRASP_MAX_Z_MM, STAGE_HOVER_MAX_Z_MM]},
        'preferred_pitch_deg': PREFERRED_PITCH_DEG,
        'tip_axial_offset_mm_range': list(TIP_OFFSET_MM_RANGE),
        'tip_x_bias_mm_range': list(TIP_X_BIAS_MM_RANGE),
        'tip_x_bias_convention': (
            'physical_tip = FK_nominal(q) + tip_axial_offset*z_axis(q) - tip_x_bias*[1,0,0] '
            '(base frame, mm); positive bias advances the nominal FK target by +tip_x_bias '
            'along base +X (replaces legacy manual UI delta X = +bias)'),
        'l3_eff_mm': list(effective_l3_mm(np.array([TIP_OFFSET_MM_MIN, TIP_OFFSET_MM_MAX]))),
        'input_normalisation': {
            'proprio_angles_rad_div': Q_SCALE_RAD,
            'proprio_velocities_rad_s_div': DQ_SCALE_RAD_S,
            'xyz_centre_m': list(XYZ_CENTRE_M), 'xyz_scale_m': list(XYZ_SCALE_M),
            'tip_offset_centre_m': TIP_OFFSET_CENTRE_M,
            'tip_offset_scale_m': TIP_OFFSET_SCALE_M,
            'tip_x_bias_centre_m': TIP_X_BIAS_CENTRE_M,
            'tip_x_bias_scale_m': TIP_X_BIAS_SCALE_M,
        },
        'engineered_features': {
            'names': list(ENGINEERED_FEATURE_NAMES),
            'note': 'computed inside the exported graph from the target tensor only, '
                    'using the effective target x_eff = x_m + tip_x_bias_m',
            'r_centre_mm': R_CENTRE_MM, 'r_scale_mm': R_SCALE_MM,
            'yaw_scale_rad': YAW_SCALE_RAD,
            'd180_centre_mm': D180_CENTRE_MM, 'd180_scale_mm': D180_SCALE_MM,
            'd180_definition': 'sqrt(r_eff^2 + (z + 55 + tip_axial_offset)^2) mm',
        },
        'network_input_width': Grasp4DofActor.INPUT_DIM,
    }


# ---------------------------------------------------------------------------
# Selftest
# ---------------------------------------------------------------------------
def _selftest():
    import sys
    sys.path.insert(0, str(WORKTREE))
    from calibration.arm_hand_eye_tool import EyeInHandKinematics

    t0 = time.time()
    kin = EyeInHandKinematics()

    # 1) numpy / torch FK (incl. axial tip offset + base-frame X bias) vs calibration FK.
    rng = np.random.default_rng(20261218)
    q = np.radians(rng.uniform(-70.0, 70.0, size=(200, 5)))
    q[:, 4] = 0.0
    off = rng.uniform(*TIP_OFFSET_MM_RANGE, size=200)
    bias = rng.uniform(*TIP_X_BIAS_MM_RANGE, size=200)
    ours = fk_tip_numpy(q, off, bias)
    ref = np.array([kin.forward_kinematics_mm(np.degrees(row).tolist()) for row in q])
    ref_tip = ref[:, :3, 3] + off[:, None] * ref[:, :3, 2]
    ref_tip[:, 0] -= bias
    fk_err = float(np.abs(ours - ref_tip).max())
    torch_tip = fk_tip_batch(torch.as_tensor(q, dtype=torch.float64),
                             torch.as_tensor(off, dtype=torch.float64),
                             torch.as_tensor(bias, dtype=torch.float64)).numpy()
    fk_torch_err = float(np.abs(torch_tip - ref_tip).max())

    # 2) accepted-API parity expert.
    cons = expert_consistency_report(kin.solve_4axis_ik_pwms, n=500, seed=20261218)
    # 3) continuous canonical teacher + projection.
    canon = canonical_expert_report(n=2048, seed=20261218)
    proj = projection_selfcheck(n=256, seed=20261218)

    # 4) actor sanity.
    model = Grasp4DofActor()
    set_seed(7)
    proprio = torch.randn(6, 10) * 0.5
    target = torch.tensor([[0.200, 0.010, -0.0644, 0.0, 1.0, 0.0, 0.025],
                           [0.180, -0.040, -0.0294, 1.0, 0.0, -0.010, 0.0],
                           [0.220, 0.060, 0.0200, 0.0, 0.0, -0.020, 0.035],
                           [0.195, 0.000, -0.0644, 0.0, 1.0, 0.010, -0.010],
                           [0.240, 0.080, -0.0750, 0.0, 1.0, -0.025, 0.040],
                           [0.150, -0.080, 0.0400, 0.0, 0.0, 0.010, 0.000]])
    with torch.no_grad():
        out = model(proprio, target)
    limit_ok = bool(torch.all(torch.abs(out[:, :4]) < JOINT_LIMIT_RAD))
    id4_zero = bool(torch.count_nonzero(out[:, 4]).item() == 0)
    max_abs_active = float(torch.abs(out[:, :4]).max())

    # 5) randomised batch + contract.
    data_rng = np.random.default_rng(20261218)
    tgt = sample_targets(4096, data_rng)
    offs = sample_tip_offsets(4096, data_rng)
    biases = sample_tip_x_biases(4096, data_rng)
    proprio_np, target_np, obs_xyz, obs_off, obs_bias = build_observation(
        tgt, offs, data_rng, tip_x_biases_mm=biases)
    exp = solve_ik_canonical(obs_xyz, obs_off, obs_bias)
    report = {
        'schema': ENV_SCHEMA,
        'fk_tip_max_abs_diff_mm_vs_verified_calibration': fk_err,
        'fk_tip_torch_max_abs_diff_mm_vs_verified_calibration': fk_torch_err,
        'expert_consistency': cons,
        'canonical_expert': canon,
        'projection_selfcheck': proj,
        'actor': {
            'parameters': count_parameters(model),
            'output_shape': list(out.shape),
            'id4_exactly_zero': id4_zero,
            'active_joints_within_pwm_limit': limit_ok,
            'max_abs_active_rad': max_abs_active,
        },
        'randomised_batch': {
            'targets': int(len(tgt)),
            'target_input_shape': list(target_np.shape),
            'proprio_input_shape': list(proprio_np.shape),
            'canonical_reachable_rate': float(exp['reachable'].mean()),
            'tip_offset_mm_min': float(offs.min()),
            'tip_offset_mm_max': float(offs.max()),
            'tip_x_bias_mm_min': float(biases.min()),
            'tip_x_bias_mm_max': float(biases.max()),
        },
        'io_contract': io_contract(),
        'provenance': calibration_provenance(),
        'elapsed_s': round(time.time() - t0, 3),
    }
    report['passed'] = bool(
        fk_err < 1e-9 and fk_torch_err < 1e-9 and cons['passed']
        and canon['passed'] and proj['passed'] and id4_zero and limit_ok
        and report['randomised_batch']['canonical_reachable_rate'] > 0.95)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selftest', action='store_true')
    args = parser.parse_args()
    if args.selftest:
        raise SystemExit(_selftest())
    parser.error('nothing to do: pass --selftest')
