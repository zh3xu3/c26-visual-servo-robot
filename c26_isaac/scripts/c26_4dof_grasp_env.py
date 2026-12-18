"""C26 4-DOF (ID 4 wrist_roll permanently disabled) grasp feed-forward target environment.

Pure-Python + PyTorch; no Isaac Sim, no hardware, single-GPU serial by design.

Physical truth baked into this module (all verified / immutable):
  * link lengths (mm): L0=100, L1=105, L2=88, L3=155
    (``calibration/eye_in_hand_c26_20261208.json`` ``link_lengths_mm``)
  * ZX bus servo, 270 deg mode = 7.407 us/deg, zero_pwm=1500, soft limits [900, 2100]
  * ID 0 base_yaw sign +1, ID 1 shoulder_pitch sign -1, ID 2 elbow_pitch sign +1,
    ID 3 wrist_pitch sign -1, ID 4 wrist_roll hardware-disabled (frozen at 0 deg),
    ID 5 gripper sign +1.  #004 must never be commanded.
  * verified desk plane desk_z_mm = -79.4; 30 mm cube grasp centre z = -64.4
  * required training/eval workspace X in [150, 240], Y in [-80, 80], Z in [-75, +40] mm

4-axis IK expert: vectorised replica of
``calibration.arm_hand_eye_tool.EyeInHandKinematics.solve_4axis_ik_pwms`` (the accepted
analytic expert).  ``solve_ik_expert`` is checked bit-for-bit against that function by
``--selftest`` and by the training script before any label is produced.

``solve_ik_projection`` projects a predicted joint vector onto the exact 4-axis solution
manifold nearest to that prediction.  Every projection reaches the commanded target
exactly (pre-PWM-quantisation) while staying on the same solution branch as the policy,
which makes it a smooth supervised-refinement teacher (no branch jumps in the labels).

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

ENV_SCHEMA = 'c26-4dof-grasp-env-v1'
MODEL_SCHEMA = 'c26-s2-ff-target-4dof-v1'
WORKTREE = Path(__file__).resolve().parents[2]
JOINT_NAMES = ('base_yaw', 'shoulder_pitch', 'elbow_pitch', 'wrist_pitch', 'wrist_roll')
LINK_MM = (100.0, 105.0, 88.0, 155.0)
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
PREFERRED_PITCH_DEG = 170.0
PITCH_CANDIDATES_DEG = tuple(sorted(range(115, 186, 5), key=lambda d: abs(d - PREFERRED_PITCH_DEG)))

# Domain randomisation from the task contract.
BACKLASH_DEG = 1.0
TARGET_OBS_NOISE_MM = 2.0

# Stage encoding for the target input's 4th element (deterministic from Z height).
STAGE_GRASP = 0.0
STAGE_HOVER = 1.0
STAGE_APPROACH = 2.0


# ---------------------------------------------------------------------------
# Kinematics (translation only; wrist_roll is structurally 0)
# ---------------------------------------------------------------------------
def fk_batch(q_rad: torch.Tensor) -> torch.Tensor:
    """Forward kinematics (N,3) base-frame tip position (mm) for (N,5) joint angles (rad)."""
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
    deg[..., DISABLED_JOINT_INDEX] = 0.0
    return np.radians(deg)


def stage_from_z(z_mm):
    """Deterministic stage tag for a base-frame target height."""
    z = np.asarray(z_mm, dtype=np.float64)
    return np.where(z <= -55.0, STAGE_GRASP, np.where(z <= -15.0, STAGE_HOVER, STAGE_APPROACH))


# ---------------------------------------------------------------------------
# 4-axis analytic IK expert (exact vectorised replica of the accepted API)
# ---------------------------------------------------------------------------
def _pitch_candidates():
    return PITCH_CANDIDATES_DEG


def solve_ik_expert(target_xyz, *, batch_chunk=200000):
    """Vectorised replica of ``EyeInHandKinematics.solve_4axis_ik_pwms``.

    Returns dict with per-target ``reachable`` (bool), analytic ``angles_deg`` (N,5),
    quantised ``pwms`` (N,5), ``fk_err_mm`` (analytic angles -> quantised PWM -> FK),
    ``approach_pitch_deg`` and ``fk_xyz_mm``.  Unreachable rows are NaN / zero.
    """
    tgt = np.asarray(target_xyz, dtype=np.float64).reshape(-1, 3)
    n = len(tgt)
    out = {
        'reachable': np.zeros(n, dtype=bool),
        'angles_deg': np.full((n, 5), np.nan),
        'pwms': np.full((n, 5), -1, dtype=np.int64),
        'fk_err_mm': np.full(n, np.inf),
        'fk_xyz_mm': np.full((n, 3), np.nan),
        'approach_pitch_deg': np.full(n, np.nan),
    }
    if n == 0:
        return out
    l0, l1, l2, l3 = LINK_MM
    signs = np.asarray(SERVO_SIGNS[:4], dtype=np.float64)
    cands = _pitch_candidates()
    for start in range(0, n, batch_chunk):
        sl = slice(start, min(n, start + batch_chunk))
        xyz = tgt[sl]
        x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
        yaw_deg = np.degrees(np.arctan2(y, x))
        r_target = np.hypot(x, y)
        best_a = np.full(len(xyz), np.inf)   # abs(phi - preferred pitch)
        best_b = np.full(len(xyz), np.inf)   # elbow-branch rank (API prefers +acos)
        best_err = np.full(len(xyz), np.inf)
        best_angles = np.full((len(xyz), 5), np.nan)
        best_pwms = np.full((len(xyz), 5), -1, dtype=np.int64)
        best_fk = np.full((len(xyz), 3), np.nan)
        best_phi = np.full(len(xyz), np.nan)
        for phi_deg in cands:
            phi = math.radians(phi_deg)
            r_w = r_target - l3 * math.sin(phi)
            z_w = (z - l0) - l3 * math.cos(phi)
            d2 = r_w * r_w + z_w * z_w
            cos_el = (d2 - l1 * l1 - l2 * l2) / (2.0 * l1 * l2)
            base_ok = np.abs(cos_el) <= 1.0
            cos_el = np.clip(cos_el, -1.0, 1.0)
            for el_sign, el_rank in ((1.0, 0), (-1.0, 1)):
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
                pwms = np.full((len(xyz), 5), -1, dtype=np.int64)
                pwms[:, :4] = np.where(valid[:, None], pwm4, -1).astype(np.int64)
                pwms[:, 4] = 0
                # API FK uses the QUANTISED servo angles recovered from PWMs.
                q_quant = np.zeros((len(xyz), 5))
                q_quant[:, :4] = np.radians(
                    (pwms[:, :4] - SERVO_ZERO_PWM) / (signs * SERVO_US_PER_DEG))
                fk = fk_numpy(q_quant)
                err = np.where(valid, np.linalg.norm(fk - xyz, axis=1), np.inf)
                key_a = abs(phi_deg - PREFERRED_PITCH_DEG)
                better = valid & (
                    (key_a < best_a)
                    | ((key_a == best_a) & (el_rank < best_b))
                    | ((key_a == best_a) & (el_rank == best_b) & (err < best_err)))
                if not better.any():
                    continue
                best_a[better] = key_a
                best_b[better] = el_rank
                best_err[better] = err[better]
                best_angles[better] = np.degrees(ang[better])
                best_pwms[better] = pwms[better]
                best_fk[better] = fk[better]
                best_phi[better] = phi_deg
        reach = np.isfinite(best_err)
        out['reachable'][sl] = reach
        out['angles_deg'][sl] = best_angles
        out['pwms'][sl] = best_pwms
        out['fk_err_mm'][sl] = np.where(reach, best_err, np.inf)
        out['fk_xyz_mm'][sl] = best_fk
        out['approach_pitch_deg'][sl] = best_phi
    return out


# ---------------------------------------------------------------------------
# Exact-solution projection (smooth supervised-refinement teacher)
# ---------------------------------------------------------------------------
def _solution_for_phi(tgt_xyz, phi_deg, el_sign):
    """Closed-form 4-axis solution for a given tool pitch phi and elbow branch.

    Returns (angles_rad (N,5), valid (N,)).  angles_rad[:, 4] is always exactly 0.
    """
    x, y, z = tgt_xyz[:, 0], tgt_xyz[:, 1], tgt_xyz[:, 2]
    l0, l1, l2, l3 = LINK_MM
    phi = np.radians(np.asarray(phi_deg, dtype=np.float64))
    yaw = np.arctan2(y, x)
    r_target = np.hypot(x, y)
    r_w = r_target - l3 * np.sin(phi)
    z_w = (z - l0) - l3 * np.cos(phi)
    d2 = r_w * r_w + z_w * z_w
    cos_el = (d2 - l1 * l1 - l2 * l2) / (2.0 * l1 * l2)
    valid = np.abs(cos_el) <= 1.0 + 1e-12
    cos_el = np.clip(cos_el, -1.0, 1.0)
    el = el_sign * np.arccos(cos_el)
    sh = np.arctan2(r_w, z_w) - np.arctan2(l2 * np.sin(el), l1 + l2 * np.cos(el))
    wr = phi - sh - el
    ang = np.stack([yaw, sh, el, wr, np.zeros_like(sh)], axis=-1)
    deg = np.degrees(ang[:, :4])
    valid &= np.isfinite(ang).all(axis=1)
    valid &= np.abs(deg).max(axis=1) <= JOINT_LIMIT_DEG
    return ang, valid


def solve_ik_projection(target_xyz, q_ref_rad, *, phi_lo_deg=100.0, phi_hi_deg=185.0,
                        phi_step_deg=0.25, refine_iters=28):
    """Project ``q_ref`` onto the exact 4-axis solution manifold nearest to it.

    Finds the pair (tool pitch phi, elbow branch) whose exact solution to ``target``
    is closest (weighted joint-space L2) to the reference prediction, then refines phi
    with a golden-section search.  FK(solution) == target to floating-point precision.
    Returns dict with ``angles_rad`` (N,5), ``valid`` (N,), ``phi_deg`` (N,).
    """
    tgt = np.asarray(target_xyz, dtype=np.float64).reshape(-1, 3)
    ref = np.asarray(q_ref_rad, dtype=np.float64)
    if ref.shape != (len(tgt), 5):
        raise ValueError('q_ref_rad must be (N, 5)')
    n = len(tgt)
    angles = np.full((n, 5), np.nan)
    valid_out = np.zeros(n, dtype=bool)
    phi_out = np.full(n, np.nan)
    if n == 0:
        return {'angles_rad': angles, 'valid': valid_out, 'phi_deg': phi_out}
    grid = np.arange(phi_lo_deg, phi_hi_deg + 1e-9, phi_step_deg)
    best_cost = np.full(n, np.inf)
    best_phi = np.full(n, np.nan)
    best_ang = np.full((n, 5), np.nan)
    best_valid = np.zeros(n, dtype=bool)
    for el_sign in (1.0, -1.0):
        for phi_deg in grid:
            ang, ok = _solution_for_phi(tgt, phi_deg, el_sign)
            if not ok.any():
                continue
            d = ang[:, :4] - ref[:, :4]
            cost = np.sum(d * d, axis=1)
            cost = np.where(ok, cost, np.inf)
            better = cost < best_cost
            if better.any():
                best_cost[better] = cost[better]
                best_phi[better] = phi_deg
                best_ang[better] = ang[better]
                best_valid[better] = ok[better]
    # Golden-section refinement of phi around the grid winner (same elbow branch).
    sel = np.where(best_valid)[0]
    if len(sel):
        # Recover which elbow branch won by comparing against a re-evaluation.
        for sign in (1.0, -1.0):
            ref_ang, _ = _solution_for_phi(tgt[sel], best_phi[sel], sign)
            d = ref_ang[:, :4] - best_ang[sel, :4]
            match = np.sum(d * d, axis=1) < 1e-12
            if not match.any():
                continue
            idx = sel[match]
            lo = best_phi[idx] - phi_step_deg
            hi = best_phi[idx] + phi_step_deg
            best = best_cost[idx].copy()
            best_phi_sel = best_phi[idx].copy()
            best_ang_sel = best_ang[idx].copy()
            gr = (math.sqrt(5.0) - 1.0) / 2.0
            t = tgt[idx]
            r = ref[idx]
            for _ in range(refine_iters):
                c = hi - gr * (hi - lo)
                d = lo + gr * (hi - lo)
                ac, okc = _solution_for_phi(t, c, sign)
                ad, okd = _solution_for_phi(t, d, sign)
                dc = np.sum((ac[:, :4] - r[:, :4]) ** 2, axis=1)
                dd = np.sum((ad[:, :4] - r[:, :4]) ** 2, axis=1)
                dc = np.where(okc, dc, np.inf)
                dd = np.where(okd, dd, np.inf)
                left = dc <= dd
                hi = np.where(left, d, hi)
                lo = np.where(left, lo, c)
                cand_cost = np.minimum(dc, dd)
                cand_ang = np.where(left[:, None], ac, ad)
                cand_phi = np.where(left, c, d)
                cand_ok = np.where(left, okc, okd)
                upd = cand_cost < best
                best = np.where(upd, cand_cost, best)
                best_phi_sel = np.where(upd, cand_phi, best_phi_sel)
                best_ang_sel = np.where(upd[:, None], cand_ang, best_ang_sel)
            angles[idx] = best_ang_sel
            valid_out[idx] = np.isfinite(best_ang_sel).all(axis=1)
            phi_out[idx] = best_phi_sel
    mask = valid_out
    if mask.any():
        angles[mask, 4] = 0.0
    return {'angles_rad': angles, 'valid': valid_out, 'phi_deg': phi_out}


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


def sample_proprio(target_xyz, rng, *, expert=None, jitter_deg=4.0, dq_max=1.5):
    """Sample a plausible measured arm state for each target (proprio feedback contract)."""
    tgt = np.asarray(target_xyz, dtype=np.float64).reshape(-1, 3)
    n = len(tgt)
    if expert is None:
        expert = solve_ik_expert(tgt)
    q = np.array(expert['angles_deg'], dtype=np.float64)
    bad = ~np.isfinite(q[:, 0])
    if bad.any():
        q[bad] = 0.0
    q = q + rng.uniform(-jitter_deg, jitter_deg, size=(n, 5))
    q[:, 4] = 0.0
    np.clip(q, -JOINT_LIMIT_DEG, JOINT_LIMIT_DEG, out=q)
    q_rad = np.radians(q)
    dq = rng.uniform(-dq_max, dq_max, size=(n, 5))
    dq[:, 4] = 0.0
    return np.concatenate([q_rad, dq], axis=-1)


def build_observation(target_xyz, rng, *, stage=None, expert=None,
                      target_noise_mm=TARGET_OBS_NOISE_MM,
                      apply_noise=True, backlash_deg=BACKLASH_DEG):
    """Assemble the (proprio (N,10), target (N,5)) policy inputs.

    Domain randomisation (task contract):
      * target observation noise: uniform +-target_noise_mm on the observed base XYZ;
      * servo backlash: uniform +-backlash_deg added to the measured joints in proprio.
    The returned ``obs_target_xyz`` is the observation the policy actually sees and is
    therefore also the teacher's commanded target (self-consistent supervision).
    """
    tgt = np.asarray(target_xyz, dtype=np.float64).reshape(-1, 3)
    n = len(tgt)
    obs_xyz = tgt.copy()
    if apply_noise and target_noise_mm > 0:
        obs_xyz += rng.uniform(-target_noise_mm, target_noise_mm, size=(n, 3))
    proprio = sample_proprio(obs_xyz, rng, expert=expert)
    if apply_noise and backlash_deg > 0:
        proprio[:, :5] += np.radians(rng.uniform(-backlash_deg, backlash_deg, size=(n, 5)))
        proprio[:, 4] = 0.0
    st = stage_from_z(obs_xyz[:, 2]) if stage is None else np.asarray(stage, dtype=np.float64)
    target = np.stack([obs_xyz[:, 0], obs_xyz[:, 1], obs_xyz[:, 2], st,
                       np.zeros(n)], axis=-1)
    return proprio, target, obs_xyz


# ---------------------------------------------------------------------------
# Policy network
# ---------------------------------------------------------------------------
class Grasp4DofActor(nn.Module):
    """Feed-forward 4-DOF grasp target policy: (proprio, target) -> 5 joint angles (rad).

    Inputs (fixed batch 1 at deployment):
      * ``proprio`` (1,10): measured joint angles (rad) + joint velocities (rad/s)
      * ``target``  (1,5) : [x_mm, y_mm, z_mm, stage, reserved=0]
    Output:
      * ``target_joints`` (1,5) rad, index 4 (wrist_roll / ID 4) is exactly 0.0 and the
        active joint magnitudes are strictly below the verified 81.0044559 deg PWM limit.
    """

    INPUT_NAMES = ('proprio', 'target')
    OUTPUT_NAMES = ('target_joints',)
    PROPRIO_DIM = 10
    TARGET_DIM = 5
    ACTION_DIM = 5
    INPUT_DIM = PROPRIO_DIM + TARGET_DIM

    def __init__(self, hidden=(256, 256, 128)):
        super().__init__()
        layers = []
        last = self.INPUT_DIM
        for width in hidden:
            layers += [nn.Linear(last, width), nn.SiLU()]
            last = width
        layers += [nn.Linear(last, 4)]
        self.net = nn.Sequential(*layers)
        self.register_buffer('tanh_limit', torch.tensor(JOINT_LIMIT_RAD, dtype=torch.float32))

    def forward(self, proprio: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # Physical-unit normalisation is baked into the exported graph.
        inp = torch.cat([
            proprio[:, 0:5] / 1.4,
            proprio[:, 5:10] / 2.0,
            target[:, 0:3] / 250.0,
            target[:, 3:4] / 2.0,
            target[:, 4:5],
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


def expert_consistency_report(api_solver, n=400, seed=20261208):
    """Prove the vectorised expert matches the accepted analytic IK API exactly."""
    rng = np.random.default_rng(seed)
    tgt = sample_targets(n, rng)
    vec = solve_ik_expert(tgt)
    mismatch_pwm = 0
    mismatch_reach = 0
    max_angle_diff = 0.0
    max_err_diff = 0.0
    for i in range(n):
        api = api_solver([float(v) for v in tgt[i]])
        if bool(api['reachable']) != bool(vec['reachable'][i]):
            mismatch_reach += 1
            continue
        if not api['reachable']:
            continue
        api_pwms = [int(api['pwms'][ch]) for ch in (0, 1, 2, 3)]
        vec_pwms = [int(vec['pwms'][i, ch]) for ch in (0, 1, 2, 3)]
        if api_pwms != vec_pwms:
            mismatch_pwm += 1
        for j, name in enumerate(JOINT_NAMES[:4]):
            max_angle_diff = max(max_angle_diff, abs(float(api['angles_deg'][name]) - float(vec['angles_deg'][i, j])))
        max_err_diff = max(max_err_diff, abs(float(api['fk_err_mm']) - float(vec['fk_err_mm'][i])))
    return {
        'targets': n,
        'reachable': int(vec['reachable'].sum()),
        'reach_mismatches': mismatch_reach,
        'pwm_mismatches': mismatch_pwm,
        'max_angle_diff_deg': round(max_angle_diff, 9),
        'max_fk_err_diff_mm': round(max_err_diff, 9),
        # The accepted API rounds angles_deg to 2 dp and fk_err_mm to 3 dp in its
        # returned dict, so exact PWM equality is the decisive criterion.
        'angle_tolerance_deg': 0.005,
        'fk_err_tolerance_mm': 0.0005,
        'passed': (mismatch_reach == 0 and mismatch_pwm == 0
                   and max_angle_diff <= 0.0050001 and max_err_diff <= 0.0005001),
    }


def projection_selfcheck(n=256, seed=20261208):
    """Every projection must reach its target exactly (pre-PWM) and stay inside limits."""
    rng = np.random.default_rng(seed)
    tgt = sample_targets(n, rng)
    ref = np.radians(np.stack([np.full(n, 0.0), np.full(n, 45.0), np.full(n, 40.0),
                               np.full(n, 85.0), np.zeros(n)], axis=-1))
    proj = solve_ik_projection(tgt, ref)
    ok = proj['valid']
    pos = fk_numpy(np.where(ok[:, None], proj['angles_rad'], 0.0))
    err = np.linalg.norm(pos[ok] - tgt[ok], axis=1)
    deg = np.degrees(proj['angles_rad'][ok])
    return {
        'targets': n,
        'valid': int(ok.sum()),
        'max_fk_err_mm': round(float(err.max()) if len(err) else 0.0, 12),
        'max_abs_deg': round(float(np.abs(deg[:, :4]).max()) if ok.any() else 0.0, 6),
        'id4_nonzero': int(np.count_nonzero(proj['angles_rad'][ok][:, 4])),
        'passed': bool(ok.all() and (len(err) == 0 or float(err.max()) < 1e-6)
                       and float(np.abs(deg[:, :4]).max()) <= JOINT_LIMIT_DEG + 1e-9),
    }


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
    }


def io_contract():
    return {
        'schema': MODEL_SCHEMA,
        'inputs': {
            'proprio': {'shape': [1, 10], 'dtype': 'float32',
                        'meaning': 'measured joint angles (rad, index 4 = 0) then joint velocities (rad/s)'},
            'target': {'shape': [1, 5], 'dtype': 'float32',
                       'meaning': '[x_mm, y_mm, z_mm, stage(0 grasp/1 hover/2 approach), reserved=0]'},
        },
        'outputs': {
            'target_joints': {'shape': [1, 5], 'dtype': 'float32',
                              'meaning': 'absolute joint targets (rad); index 4 = wrist_roll = exactly 0.0'},
        },
        'joint_names': list(JOINT_NAMES),
        'joint_limit_deg': JOINT_LIMIT_DEG,
        'id4_pinned_zero': True,
    }


def _selftest():
    import sys
    sys.path.insert(0, str(WORKTREE))
    from calibration.arm_hand_eye_tool import EyeInHandKinematics

    t0 = time.time()
    kin = EyeInHandKinematics()
    rng = np.random.default_rng(20261208)
    q = np.radians(rng.uniform(-70.0, 70.0, size=(200, 5)))
    q[:, 4] = 0.0
    ours = fk_numpy(q)
    ref = np.array([kin.forward_kinematics_mm(np.degrees(row).tolist())[:3, 3] for row in q])
    fk_err = float(np.abs(ours - ref).max())

    cons = expert_consistency_report(lambda xyz: kin.solve_4axis_ik_pwms(xyz))
    proj = projection_selfcheck()
    model = Grasp4DofActor()
    set_seed(7)
    proprio = torch.randn(4, 10) * 0.5
    target = torch.tensor([[200.0, 10.0, -64.4, 0.0, 0.0],
                           [180.0, -40.0, -29.4, 1.0, 0.0],
                           [220.0, 60.0, 20.0, 2.0, 0.0],
                           [200.0, 0.0, -64.4, 0.0, 0.0]])
    with torch.no_grad():
        out = model(proprio, target)
    limit_ok = bool(torch.all(torch.abs(out[:, :4]) < JOINT_LIMIT_RAD))
    id4_zero = bool(torch.count_nonzero(out[:, 4]).item() == 0)
    max_abs_active = float(torch.abs(out[:, :4]).max())
    data_rng = np.random.default_rng(20261208)
    tgt = sample_targets(2048, data_rng)
    proprio_np, target_np, obs = build_observation(tgt, data_rng)
    exp = solve_ik_expert(obs)
    report = {
        'schema': ENV_SCHEMA,
        'fk_max_abs_diff_mm_vs_verified_calibration': fk_err,
        'expert_consistency': cons,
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
            'expert_reachable_rate': float(exp['reachable'].mean()),
        },
        'io_contract': io_contract(),
        'provenance': calibration_provenance(),
        'elapsed_s': round(time.time() - t0, 3),
    }
    report['passed'] = bool(
        fk_err < 1e-9 and cons['passed'] and proj['passed'] and id4_zero and limit_ok
        and report['randomised_batch']['expert_reachable_rate'] > 0.99)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selftest', action='store_true')
    args = parser.parse_args()
    if args.selftest:
        raise SystemExit(_selftest())
    parser.error('nothing to do: pass --selftest')
