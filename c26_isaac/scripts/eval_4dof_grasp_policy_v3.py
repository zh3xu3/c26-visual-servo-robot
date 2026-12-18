"""100-target offline acceptance benchmark for the C26 4-DOF v3 grasp policy.

Official v3 protocol (fixed seed, deterministic, reproducible; no hardware, no network):

  * target selection -- 100 independent targets are drawn from ``TARGET_BOX_MM`` with
    ``np.random.default_rng(seed)`` through
    ``env.sample_targets(1, rng, include_canonical=False)``.  A target is ACCEPTED only if
    ``env.solve_ik_canonical`` reports ``reachable`` and PWM-safe for ALL THREE official
    X-bias levels ``env.TIP_X_BIAS_EVAL_MM = (0, +25, +35) mm`` at the official axial
    offset 0 mm; otherwise it is resampled.
  * observation modes -- for every accepted target and every bias level the v3 ONNX policy
    is evaluated in four modes:
      - ``analytic`` (OFFICIAL GATE): proprio = canonical IK joints of the observed
        effective target with zero jitter and zero velocities; target = TRUE target plus
        the bias level.
      - ``zeroed`` (OFFICIAL GATE, anti-leak control): proprio = all zeros; target = TRUE.
      - ``jittered`` (informational): canonical joints +-4.0 deg.
      - ``randomised`` (informational): +-2 mm target noise, +-1 deg servo backlash and
        +-4 deg proprio jitter; physical error is still measured against the TRUE target.
  * physical error -- always ``env.score_commands(q, true_xyz, axial_offset, bias)``:
    commanded joints -> integer PWM ticks -> executed joints -> physical fingertip
    ``FK + axial*z_axis - bias*[1,0,0]`` -> distance to the TRUE target.
  * baseline -- the accepted analytic API expert called at ``target + [bias, 0, 0]`` with
    ``preferred_pitch_deg=180.0, tip_axial_offset_mm=0.0``, scored with the same scorer.
  * side-by-side comparison -- the accepted v1 and v2 ONNX policies are evaluated on the
    SAME targets and SAME three bias levels, but using the legacy manual UI delta-X
    convention (their target X input is shifted by +bias while v3 consumes ``tip_x_bias_m``
    directly with zero manual offset).  All three are scored through the same physical-tip
    model so the comparison isolates the zero-manual-offset capability of v3.
  * gates -- aggregated over 100 targets x 3 bias settings = 300 samples.  BOTH ``analytic``
    and ``zeroed`` must satisfy ``env.GATE`` (median <= 0.5 mm, p95 <= 1.0 mm, max <= 2.0
    mm, soft-limit violations == 0, ID 4 non-zero == 0).
  * outputs -- ``eval-100-targets.json/csv/md`` in ``--out-dir`` plus a comprehensive
    ``eval_report.json`` (default ``--report-path`` = ``<out-dir>/eval_report.json``).

Usage:
    python -B c26_isaac/scripts/eval_4dof_grasp_policy_v3.py \
        --onnx <delivery>/s2_ff_target_4dof_v3.onnx --out-dir <delivery>/eval \
        --report-path <delivery>/eval_report.json
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import sys
import time
import warnings
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Path bootstrap -- must work both from the worktree and as delivered eval_100_targets.py
# ---------------------------------------------------------------------------
SCRIPT_PATH = Path(__file__).resolve()
SCRIPT_DIR = SCRIPT_PATH.parent
ENV_MODULE = 'c26_4dof_grasp_env_v3'
DEFAULT_WORKTREE = 'D:/c26_isaac/.worktrees/dsh2-policy-v3'
_WORKTREE_CANDIDATES = (
    Path(DEFAULT_WORKTREE),
    Path('D:/c26_isaac/.worktrees/codex/visual-servo-nav-20261122'),
)
WORKTREE = _WORKTREE_CANDIDATES[0]
for _cand in _WORKTREE_CANDIDATES:
    if (_cand / 'c26_isaac' / 'scripts' / (ENV_MODULE + '.py')).is_file():
        WORKTREE = _cand
        break
if (SCRIPT_DIR / (ENV_MODULE + '.py')).is_file():
    ENV_DIR = SCRIPT_DIR
else:
    ENV_DIR = WORKTREE / 'c26_isaac' / 'scripts'
for _bootstrap_path in (str(WORKTREE), str(ENV_DIR)):
    if _bootstrap_path not in sys.path:
        sys.path.insert(0, _bootstrap_path)

try:
    import c26_4dof_grasp_env_v3 as env  # noqa: E402
except ImportError as _exc:  # pragma: no cover - operator guidance only
    raise SystemExit(
        'cannot import {mod}: searched next to {script_dir} and in {env_dir}; '
        'pass --workspace <worktree> or place {mod}.py next to this script'.format(
            mod=ENV_MODULE, script_dir=SCRIPT_DIR, env_dir=ENV_DIR)) from _exc

# Default prior accepted policies for the side-by-side comparison (read-only).
DEFAULT_V1_ONNX = (
    'D:/c26_isaac/.validation/visual-servo-nav-dsh-20261122/'
    'arm-4dof-grasp-20261208/s2_ff_target_4dof.onnx')
DEFAULT_V2_ONNX = (
    'D:/c26_isaac/.validation/visual-servo-nav-dsh-20261122/'
    'arm-4dof-grasp-v2-20261212/s2_ff_target_4dof_v2.onnx')

REPORT_SCHEMA = 'c26-4dof-grasp-eval-100-v3'
COMPARISON_SCHEMA = 'c26-4dof-grasp-v1-v2-v3-comparison'
JOINTS4 = ('base_yaw', 'shoulder_pitch', 'elbow_pitch', 'wrist_pitch')

MODE_ANALYTIC = 'analytic'
MODE_ZEROED = 'zeroed'
MODE_JITTERED = 'jittered'
MODE_RANDOMISED = 'randomised'
MODES = (MODE_ANALYTIC, MODE_ZEROED, MODE_JITTERED, MODE_RANDOMISED)
OFFICIAL_MODES = (MODE_ANALYTIC, MODE_ZEROED)
INFORMATIONAL_MODES = (MODE_JITTERED, MODE_RANDOMISED)
MODE_SEED_OFFSET = {MODE_ANALYTIC: 1, MODE_JITTERED: 2, MODE_RANDOMISED: 3}
PROPRIO_VELOCITY_NOISE_RAD_S = 1.5
MAX_ATTEMPTS_PER_TARGET = 200
JSON_NAME = 'eval-100-targets.json'
CSV_NAME = 'eval-100-targets.csv'
MD_NAME = 'eval-100-targets.md'


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def resolve_workspace(workspace):
    candidates = [Path(str(workspace)), Path(env.WORKTREE)]
    for cand in candidates:
        if (cand / 'calibration' / 'arm_hand_eye_tool.py').is_file():
            root = cand.resolve()
            if str(root) not in sys.path:
                sys.path.insert(0, str(root))
            return root
    raise SystemExit(
        'cannot locate the calibration package; tried: '
        + ', '.join(str(c) for c in candidates)
        + ' -- pass --workspace <worktree>')


def load_api_kinematics(workspace_root):
    root = str(Path(workspace_root))
    if root not in sys.path:
        sys.path.insert(0, root)
    from calibration.arm_hand_eye_tool import EyeInHandKinematics
    return EyeInHandKinematics()


def compact(score):
    return {k: v for k, v in score.items() if k != 'errors_mm'}


def score_commands(q_rad, targets_xyz, tip_offsets_mm, tip_x_biases_mm):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return env.score_commands(q_rad, targets_xyz, tip_offsets_mm, tip_x_biases_mm)


def _empty_score():
    return {
        'n': 0, 'errors_mm': np.zeros(0, dtype=np.float64),
        'median_mm': None, 'p95_mm': None, 'max_mm': None, 'mean_mm': None,
        'soft_limit_violations': 0, 'soft_limit_violation_rate': 0.0,
        'joint_limit_violations': 0, 'id4_nonzero': 0, 'id4_nonzero_rate': 0.0,
        'wrist_roll_max_abs_rad': 0.0, 'max_abs_active_deg': 0.0,
        'pwm_min': 0, 'pwm_max': 0, 'tip_x_bias_mm_min': 0.0,
        'tip_x_bias_mm_max': 0.0,
    }


def _fresh_rng(mode, seed):
    if mode not in MODE_SEED_OFFSET:
        return None
    return np.random.default_rng(int(seed) + MODE_SEED_OFFSET[mode])


def _cell(value, digits=4):
    if value is None:
        return ''
    val = float(value)
    return round(val, digits) if math.isfinite(val) else ''


def _num(value, digits=4):
    if value is None:
        return 'n/a'
    try:
        val = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(val):
        return 'n/a'
    return f'{val:.{digits}f}'


def _sanitise(obj):
    if isinstance(obj, dict):
        return {str(k): _sanitise(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitise(v) for v in obj]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    return obj


# ---------------------------------------------------------------------------
# 1) Deterministic official target selection
# ---------------------------------------------------------------------------
def pick_targets(n, seed, *, bias_levels=env.TIP_X_BIAS_EVAL_MM,
                 axial_offsets=(0.0,), max_attempts=None):
    """Draw ``n`` canonical-reachable, PWM-safe targets at all official (bias, axial) levels."""
    n = int(n)
    if n <= 0:
        raise ValueError('n must be positive')
    biases = np.asarray(bias_levels, dtype=np.float64).reshape(-1)
    axials = np.asarray(axial_offsets, dtype=np.float64).reshape(-1)
    kb, ka = len(biases), len(axials)
    limit = int(max_attempts) if max_attempts is not None else n * MAX_ATTEMPTS_PER_TARGET
    rng = np.random.default_rng(int(seed))

    targets = np.zeros((n, 3), dtype=np.float64)
    angles_deg = np.full((kb, ka, n, 5), np.nan)
    angles_rad = np.full((kb, ka, n, 5), np.nan)
    pwms = np.full((kb, ka, n, 5), -1, dtype=np.int64)
    tip_err_mm = np.full((kb, ka, n), np.inf)
    reachable = np.zeros((kb, ka, n), dtype=bool)
    rejects = {'unreachable': 0, 'pwm_unsafe': 0, 'nonfinite': 0}

    picked = 0
    attempts = 0
    while picked < n:
        attempts += 1
        if attempts > limit:
            raise RuntimeError(
                f'could not sample {n} canonical-reachable, PWM-safe targets in '
                f'{limit} attempts (picked {picked}, rejects {rejects})')
        cand = np.asarray(env.sample_targets(1, rng, include_canonical=False)[0],
                          dtype=np.float64)
        ok_all = True
        block = {}
        for bi, b_lvl in enumerate(biases):
            for ai, a_lvl in enumerate(axials):
                tgt = cand[None, :]
                ik = env.solve_ik_canonical(tgt, np.array([float(a_lvl)]),
                                            np.array([float(b_lvl)]))
                if not bool(ik['reachable'][0]):
                    rejects['unreachable'] += 1
                    ok_all = False
                    break
                if not (np.isfinite(ik['angles_rad']).all()
                        and np.isfinite(ik['tip_err_mm']).all()):
                    rejects['nonfinite'] += 1
                    ok_all = False
                    break
                sc = score_commands(ik['angles_rad'], tgt,
                                    np.array([float(a_lvl)]), np.array([float(b_lvl)]))
                if sc['soft_limit_violations'] != 0 or sc['id4_nonzero'] != 0:
                    rejects['pwm_unsafe'] += 1
                    ok_all = False
                    break
                block[(bi, ai)] = ik
            if not ok_all:
                break
        if not ok_all:
            continue
        targets[picked] = cand
        for (bi, ai), ik in block.items():
            angles_deg[bi, ai, picked] = ik['angles_deg'][0]
            angles_rad[bi, ai, picked] = ik['angles_rad'][0]
            pwms[bi, ai, picked] = ik['pwms'][0]
            tip_err_mm[bi, ai, picked] = ik['tip_err_mm'][0]
            reachable[bi, ai, picked] = ik['reachable'][0]
        picked += 1

    return {
        'targets': targets,
        'bias_levels_mm': biases,
        'axial_offsets_mm': axials,
        'attempts': int(attempts),
        'max_attempts': int(limit),
        'rejects': rejects,
        'canonical': {
            'angles_deg': angles_deg,
            'angles_rad': angles_rad,
            'pwms': pwms,
            'tip_err_mm': tip_err_mm,
            'reachable': reachable,
        },
    }


# ---------------------------------------------------------------------------
# 2) Observation modes
# ---------------------------------------------------------------------------
def build_observations(mode, targets_xyz, axial_offset_mm, bias_mm,
                       canonical_angles_deg, rng):
    """Build ``(proprio (N,10), target_input (N,7))`` for one observation mode."""
    tgt = np.asarray(targets_xyz, dtype=np.float64).reshape(-1, 3)
    n = len(tgt)
    off = np.full(n, float(axial_offset_mm), dtype=np.float64)
    bias = np.full(n, float(bias_mm), dtype=np.float64)

    if mode == MODE_ZEROED:
        return (np.zeros((n, 10), dtype=np.float64),
                env.make_target_input(tgt, off, bias))

    if mode == MODE_RANDOMISED:
        proprio, target_input, _obs_xyz, _obs_off, _obs_bias = env.build_observation(
            tgt, off, rng, tip_x_biases_mm=bias)
        return proprio, target_input

    if mode in (MODE_ANALYTIC, MODE_JITTERED):
        q_deg = np.asarray(canonical_angles_deg, dtype=np.float64)
        if q_deg.shape != (n, 5):
            raise ValueError(f'canonical_angles_deg must be ({n}, 5), got {q_deg.shape}')
        expert = {'angles_deg': q_deg}
        if mode == MODE_ANALYTIC:
            proprio = env.sample_proprio(tgt, off, rng, tip_x_biases_mm=bias,
                                         expert=expert, jitter_deg=0.0, dq_max=0.0)
        else:
            proprio = env.sample_proprio(tgt, off, rng, tip_x_biases_mm=bias,
                                         expert=expert,
                                         jitter_deg=float(env.PROPRIO_JITTER_DEG))
        return proprio, env.make_target_input(tgt, off, bias)

    raise ValueError(f'unknown observation mode: {mode!r}')


def observation_mode_contract(seed):
    seed = int(seed)
    return {
        MODE_ANALYTIC: {
            'official': True,
            'description': 'deterministic settled-state feed-forward (official gate)',
            'proprio': 'canonical solution of target+[bias,0,0] with zero jitter/velocity',
            'target_input': 'env.make_target_input(true_xyz, axial, bias)',
            'proprio_jitter_deg': 0.0,
            'proprio_velocity_noise_rad_s': 0.0,
            'rng_seed': seed + 1,
        },
        MODE_ZEROED: {
            'official': True,
            'description': 'uninformative proprio anti-leak control (official gate)',
            'proprio': 'zeros((N, 10))',
            'target_input': 'env.make_target_input(true_xyz, axial, bias)',
            'rng_seed': None,
        },
        MODE_JITTERED: {
            'official': False,
            'description': 'measured-joint jitter robustness (informational)',
            'proprio': 'canonical solution +-4.0 deg jitter',
            'target_input': 'env.make_target_input(true_xyz, axial, bias)',
            'proprio_jitter_deg': float(env.PROPRIO_JITTER_DEG),
            'proprio_velocity_noise_rad_s': PROPRIO_VELOCITY_NOISE_RAD_S,
            'rng_seed': seed + 2,
        },
        MODE_RANDOMISED: {
            'official': False,
            'description': 'domain-randomised robustness, scored against the TRUE target',
            'proprio': 'env.build_observation(true_xyz, axial, bias, rng(seed+3))',
            'target_input': 'env.make_target_input(observed_xyz, axial, bias)',
            'target_obs_noise_mm': float(env.TARGET_OBS_NOISE_MM),
            'servo_backlash_deg': float(env.BACKLASH_DEG),
            'proprio_jitter_deg': float(env.PROPRIO_JITTER_DEG),
            'proprio_velocity_noise_rad_s': PROPRIO_VELOCITY_NOISE_RAD_S,
            'error_reference': 'true target',
            'rng_seed': seed + 3,
        },
    }


# ---------------------------------------------------------------------------
# 3) ONNX policy wrappers (v1 target[5], v2 target[6], v3 target[7])
# ---------------------------------------------------------------------------
class OnnxPolicy:
    def __init__(self, path, target_dim):
        try:
            import onnxruntime as ort
        except ImportError as exc:  # pragma: no cover
            raise SystemExit('onnxruntime is required to evaluate the ONNX policy') from exc
        self.path = Path(str(path))
        if not self.path.is_file():
            raise SystemExit(f'ONNX model not found: {self.path}')
        self.target_dim = int(target_dim)
        self.ort_version = getattr(ort, '__version__', 'unknown')
        self.session = ort.InferenceSession(str(self.path),
                                            providers=['CPUExecutionProvider'])
        inputs = {i.name: (tuple(i.shape), i.type) for i in self.session.get_inputs()}
        outputs = [(o.name, tuple(o.shape), o.type) for o in self.session.get_outputs()]
        want_in = {'proprio': ((1, 10), 'tensor(float)'),
                   'target': ((1, self.target_dim), 'tensor(float)')}
        want_out = [('target_joints', (1, 5), 'tensor(float)')]
        if inputs != want_in:
            raise ValueError(f'ONNX input contract mismatch: got {inputs}, '
                             f'expected {want_in}')
        if outputs != want_out:
            raise ValueError(f'ONNX output contract mismatch: got {outputs}, '
                             f'expected {want_out}')
        self.output_name = 'target_joints'

    def predict(self, proprio, target):
        proprio = np.asarray(proprio, dtype=np.float32)
        target = np.asarray(target, dtype=np.float32)
        if proprio.ndim != 2 or proprio.shape[1] != 10:
            raise ValueError(f'proprio must be (N, 10), got {proprio.shape}')
        if target.shape != (len(proprio), self.target_dim):
            raise ValueError(f'target must be ({len(proprio)}, {self.target_dim}), '
                             f'got {target.shape}')
        out = np.empty((len(proprio), 5), dtype=np.float64)
        for i in range(len(proprio)):
            got, = self.session.run([self.output_name], {
                'proprio': np.ascontiguousarray(proprio[i:i + 1]),
                'target': np.ascontiguousarray(target[i:i + 1]),
            })
            values = np.asarray(got, dtype=np.float64).reshape(-1)
            if values.shape != (5,):
                raise ValueError(f'ONNX output must be (1, 5), got {np.shape(got)}')
            out[i] = values
        return out


# ---------------------------------------------------------------------------
# 4) Accepted analytic API expert baseline (v3 physical model)
# ---------------------------------------------------------------------------
def api_expert_commands(kin, targets_xyz, tip_offsets_mm, tip_x_biases_mm):
    tgt = np.asarray(targets_xyz, dtype=np.float64).reshape(-1, 3)
    off = np.asarray(tip_offsets_mm, dtype=np.float64).reshape(-1)
    bias = np.asarray(tip_x_biases_mm, dtype=np.float64).reshape(-1)
    n = len(tgt)
    if off.size == 1:
        off = np.full(n, float(off[0]))
    if bias.size == 1:
        bias = np.full(n, float(bias[0]))
    q = np.full((n, 5), np.nan)
    reachable = np.zeros(n, dtype=bool)
    for i in range(n):
        # The accepted API solves the nominal FK point; apply the base +X bias shift.
        ik = kin.solve_4axis_ik_pwms(
            [float(tgt[i, 0] + bias[i]), float(tgt[i, 1]), float(tgt[i, 2])],
            preferred_pitch_deg=float(env.PREFERRED_PITCH_DEG),
            tip_axial_offset_mm=float(off[i]))
        if not bool(ik.get('reachable')):
            continue
        pwms = ik['pwms']
        for ch_s, spec in kin.channels.items():
            name = spec['joint']
            if name not in JOINTS4:
                continue
            pwm = int(pwms[int(ch_s)])
            deg = ((float(pwm) - float(spec['zero_pwm']))
                   / (int(spec['sign']) * float(spec['us_per_deg'])))
            q[i, JOINTS4.index(name)] = math.radians(deg)
        q[i, 4] = 0.0
        reachable[i] = bool(np.isfinite(q[i, :4]).all())
    return q, reachable


# ---------------------------------------------------------------------------
# 5) Legacy target input builders for v1 / v2 comparison
# ---------------------------------------------------------------------------
def v1_stage_from_z(z_mm):
    z = np.asarray(z_mm, dtype=np.float64)
    return np.where(z <= -55.0, 0.0, np.where(z <= -15.0, 1.0, 2.0))


def v1_target_input(targets_xyz, bias_mm):
    tgt = np.asarray(targets_xyz, dtype=np.float64).reshape(-1, 3)
    n = len(tgt)
    stage = v1_stage_from_z(tgt[:, 2])
    x_shift = tgt[:, 0] + float(bias_mm)
    return np.stack([x_shift, tgt[:, 1], tgt[:, 2], stage, np.zeros(n)], axis=-1)


def v2_target_input(targets_xyz, axial_mm, bias_mm):
    tgt = np.asarray(targets_xyz, dtype=np.float64).reshape(-1, 3)
    n = len(tgt)
    flags = env.stage_flags_from_z(tgt[:, 2])  # v3 order [is_pregrasp, is_grasp]
    is_pregrasp, is_grasp = flags[:, 0], flags[:, 1]
    # v2 order is [is_grasp, is_hover], with hover == v3 pregrasp band.
    x_shift_m = (tgt[:, 0] + float(bias_mm)) / 1000.0
    return np.stack([x_shift_m, tgt[:, 1] / 1000.0, tgt[:, 2] / 1000.0,
                     is_grasp, is_pregrasp,
                     np.full(n, float(axial_mm) / 1000.0)], axis=-1)


# ---------------------------------------------------------------------------
# 6) Reporting helpers
# ---------------------------------------------------------------------------
def _per_bias_scores(q_rad, true_xyz, true_off, true_bias, biases, n_per_bias):
    blocks = {}
    for bi, b in enumerate(biases):
        sl = slice(bi * n_per_bias, (bi + 1) * n_per_bias)
        blocks[f'{float(b):g}'] = score_commands(
            q_rad[sl], true_xyz[sl], true_off[sl], true_bias[sl])
    return blocks


def _csv_rows(targets, biases, mode_errors, api_errors):
    rows = []
    n = len(targets)
    for bi, b in enumerate(biases):
        for i in range(n):
            pos = bi * n + i
            row = {
                'index': int(i),
                'tip_x_bias_mm': round(float(b), 3),
                'target_x_mm': round(float(targets[i, 0]), 3),
                'target_y_mm': round(float(targets[i, 1]), 3),
                'target_z_mm': round(float(targets[i, 2]), 3),
            }
            for mode in MODES:
                row[f'{mode}_err_mm'] = _cell(mode_errors[mode][pos])
            row['api_err_mm'] = _cell(api_errors[pos])
            rows.append(row)
    return rows


def _compare_models(policy_v3, v1_policy, v2_policy, targets, biases, seed,
                    canonical_deg, workspace_root):
    """Evaluate v1/v2 (manual delta-X = +bias) and v3 (tip_x_bias input) on same targets."""
    n = len(targets)
    k = len(biases)
    true_xyz = np.tile(targets, (k, 1))
    true_off = np.zeros(k * n, dtype=np.float64)
    true_bias = np.repeat(np.asarray(biases, dtype=np.float64), n)
    rng = np.random.default_rng(int(seed) + 101)

    # Build analytic + zeroed batches for all three models.
    pr_analytic_parts, tg_v3_parts, tg_v2_parts, tg_v1_parts = [], [], [], []
    for bi, b in enumerate(biases):
        offs = np.zeros(n)
        bias_vec = np.full(n, float(b))
        expert = {'angles_deg': canonical_deg[bi, 0]}
        pr = env.sample_proprio(targets, offs, rng, tip_x_biases_mm=bias_vec,
                                expert=expert, jitter_deg=0.0, dq_max=0.0)
        pr_analytic_parts.append(pr)
        tg_v3_parts.append(env.make_target_input(targets, offs, bias_vec))
        tg_v2_parts.append(v2_target_input(targets, 0.0, float(b)))
        tg_v1_parts.append(v1_target_input(targets, float(b)))
    pr_analytic = np.concatenate(pr_analytic_parts, axis=0)
    pr_zeroed = np.zeros_like(pr_analytic)
    tg_v3 = np.concatenate(tg_v3_parts, axis=0)
    tg_v2 = np.concatenate(tg_v2_parts, axis=0)
    tg_v1 = np.concatenate(tg_v1_parts, axis=0)

    models = {
        'v3': {'policy': policy_v3, 'target': tg_v3,
               'manual_delta_x_mm': 0.0, 'consumes_bias_input': True},
        'v2': {'policy': v2_policy, 'target': tg_v2,
               'manual_delta_x_mm': 'bias_level (legacy)', 'consumes_bias_input': False},
        'v1': {'policy': v1_policy, 'target': tg_v1,
               'manual_delta_x_mm': 'bias_level (legacy)', 'consumes_bias_input': False},
    }
    out = {}
    for name, spec in models.items():
        info = {
            'model': name,
            'available': bool(spec['policy'] is not None),
            'manual_delta_x_mm': spec['manual_delta_x_mm'],
            'consumes_bias_input': spec['consumes_bias_input'],
            'mode': {},
        }
        if spec['policy'] is None:
            info['reason'] = 'ONNX model not available'
            out[name] = info
            continue
        info['path'] = str(spec['policy'].path.resolve())
        info['sha256'] = sha256_file(spec['policy'].path)
        for mode, pr in (('analytic', pr_analytic), ('zeroed', pr_zeroed)):
            q = spec['policy'].predict(pr, spec['target'])
            agg = score_commands(q, true_xyz, true_off, true_bias)
            per_bias = _per_bias_scores(q, true_xyz, true_off, true_bias, biases, n)
            info['mode'][mode] = {
                'aggregate': compact(agg),
                'per_bias': {key: compact(sc) for key, sc in per_bias.items()},
                'gate_passed': bool(env.gate_passed(agg)),
            }
        out[name] = info
    return out


def build_markdown(report, rows):
    modes = report['modes']
    gate = report['gate']
    bias_keys = [f'{float(v):g}' for v in report['bias_levels_mm']]
    api_agg = report['api_expert_baseline']['aggregate']
    md = []
    md.append(f'# C26 4-DOF 抓取策略 {report["n_targets"]} 目标离线验收（v3 协议）')
    md.append('')
    md.append('> 目标：ID 4（wrist_roll）硬件禁用、4 轴有效（ID 0~3，7.407 us/deg，'
              '软限位 [900, 2100]）；v3 新增物理夹爪 X 偏置输入 `tip_x_bias_m` '
              '（0 / +25 / +35 mm），零手动 UI ΔX 补偿。本报告只做离线评估，不涉及真机运动。')
    md.append('')
    md.append('## 元信息')
    md.append('')
    md.append('| 项 | 值 |')
    md.append('|---|---|')
    md.append(f"| 生成时间 (UTC) | {report['generated_at_utc']} |")
    md.append(f"| workspace | `{report['workspace']}` |")
    md.append(f"| ONNX | `{Path(report['onnx_path']).name}` |")
    md.append(f"| ONNX sha256 | `{report['onnx_sha256']}` |")
    md.append(f"| 种子 seed | {report['seed']} |")
    md.append(f"| 目标数 n | {report['n_targets']}（采样尝试 "
              f"{report['target_sampling']['attempts']} 次，拒绝 "
              f"{report['target_sampling']['rejected']} 次） |")
    md.append(f"| 评估样本 | {report['n_targets']} 目标 × {len(bias_keys)} X 偏置 = "
              f"{report['n_samples']} |")
    md.append('| X 偏置 (mm) | ' + ' / '.join(bias_keys) + ' |')
    md.append('')
    md.append(f'## 门禁判定（{report["n_samples"]} 样本聚合）')
    md.append('')
    md.append('物理误差定义：命令关节 → 整数 PWM → 实际关节 → 物理指尖'
              '（FK + 轴向偏置 − tip_x_bias·e_x）→ 与真实目标比较。')
    md.append('')
    md.append('| 指标 | 阈值 | analytic（官方） | zeroed（官方） | jittered（参考） | '
              'randomised（参考） | API 解析专家基线 |')
    md.append('|---|---|---|---|---|---|---|')
    md.append('| 中位误差 (mm) | ≤ 0.5 | '
              + ' | '.join(_num(modes[m]['aggregate']['median_mm']) for m in MODES)
              + f" | {_num(api_agg['median_mm'])} |")
    md.append('| P95 误差 (mm) | ≤ 1.0 | '
              + ' | '.join(_num(modes[m]['aggregate']['p95_mm']) for m in MODES)
              + f" | {_num(api_agg['p95_mm'])} |")
    md.append('| 最大误差 (mm) | ≤ 2.0 | '
              + ' | '.join(_num(modes[m]['aggregate']['max_mm']) for m in MODES)
              + f" | {_num(api_agg['max_mm'])} |")
    md.append('| 软限位违例 | = 0 | '
              + ' | '.join(str(modes[m]['aggregate']['soft_limit_violations'])
                           for m in MODES) + ' | 0 |')
    md.append('| ID 4 非零输出 | = 0 | '
              + ' | '.join(str(modes[m]['aggregate']['id4_nonzero']) for m in MODES)
              + ' | 0 |')
    md.append('| 门禁结果 | — | '
              + ' | '.join('PASS' if (m in OFFICIAL_MODES and gate[f'{m}_passed'])
                           else ('FAIL' if m in OFFICIAL_MODES else '—')
                           for m in MODES) + ' | — |')
    md.append('')
    md.append(f"**最终判定：{'PASS' if gate['passed'] else 'FAIL'}**")
    md.append('')
    md.append('## 分 X 偏置明细（analytic 官方档）')
    md.append('')
    md.append('| tip_x_bias (mm) | 中位 (mm) | P95 (mm) | 最大 (mm) | 软限位违例 | '
              'ID4 非零 | 门禁 |')
    md.append('|---|---|---|---|---|---|---|')
    for key in bias_keys:
        sc = modes[MODE_ANALYTIC]['per_bias'][key]
        md.append(f"| {key} | {_num(sc['median_mm'])} | {_num(sc['p95_mm'])} | "
                  f"{_num(sc['max_mm'])} | {sc['soft_limit_violations']} | "
                  f"{sc['id4_nonzero']} | {'PASS' if env.gate_passed(sc) else 'FAIL'} |")
    md.append('')
    md.append('## v1 vs v2 vs v3（同一目标、同一 3 档偏置；v1/v2 使用旧手动 ΔX 平移，'
              'v3 使用 tip_x_bias 零手动偏置）')
    md.append('')
    md.append('| 模型 | 模式 | 中位 (mm) | P95 (mm) | 最大 (mm) | 软限位违例 | '
              'ID4 非零 | 门禁 |')
    md.append('|---|---|---|---|---|---|---|---|')
    cmp_data = report.get('v1_v2_v3_comparison', {}).get('models', {})
    for model in ('v1', 'v2', 'v3'):
        info = cmp_data.get(model) or {}
        if not info.get('available'):
            md.append(f"| {model} | — | unavailable | | | | | {info.get('reason', '')} |")
            continue
        for mode in ('analytic', 'zeroed'):
            entry = (info.get('mode') or {}).get(mode) or {}
            agg = entry.get('aggregate') or {}
            md.append(f"| {model} | {mode} | {_num(agg.get('median_mm'))} | "
                      f"{_num(agg.get('p95_mm'))} | {_num(agg.get('max_mm'))} | "
                      f"{agg.get('soft_limit_violations', 'n/a')} | "
                      f"{agg.get('id4_nonzero', 'n/a')} | "
                      f"{'PASS' if entry.get('gate_passed') else 'FAIL'} |")
    md.append('')
    md.append(f'耗时 {report["elapsed_s"]} s。')
    return '\n'.join(md) + '\n'


# ---------------------------------------------------------------------------
# 7) Driver
# ---------------------------------------------------------------------------
def run(args):
    t0 = time.time()
    seed = int(args.seed)
    n = int(args.n)
    biases = np.asarray(args.bias_levels, dtype=np.float64).reshape(-1)
    axial_offsets = np.asarray(args.axial_offsets, dtype=np.float64).reshape(-1)
    k = len(biases)
    if len(axial_offsets) != 1:
        raise SystemExit('v3 official gate expects a single axial offset (default 0.0 mm)')
    axial = float(axial_offsets[0])

    policy = OnnxPolicy(args.onnx, target_dim=7)
    workspace_root = resolve_workspace(args.workspace)
    kin = load_api_kinematics(workspace_root)
    truth = env.calibration_provenance()
    onnx_sha = sha256_file(policy.path)

    out_dir = Path(str(args.out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = (Path(str(args.report_path)) if args.report_path
                   else out_dir / 'eval_report.json')
    report_path.parent.mkdir(parents=True, exist_ok=True)

    picked = pick_targets(n, seed, bias_levels=biases, axial_offsets=axial_offsets)
    targets = picked['targets']
    canon_deg = picked['canonical']['angles_deg']

    # n*k samples in bias-block order: [bias0 x n, bias1 x n, ...].
    true_xyz = np.tile(targets, (k, 1))
    true_off = np.full(k * n, axial, dtype=np.float64)
    true_bias = np.repeat(biases, n)

    scores = {}
    mode_errors = {}
    mode_nonfinite = {}
    for mode in MODES:
        rng = _fresh_rng(mode, seed)
        proprio_parts, target_parts = [], []
        for bi, b in enumerate(biases):
            proprio, target_input = build_observations(
                mode, targets, axial, float(b), canon_deg[bi, 0], rng)
            proprio_parts.append(np.asarray(proprio, dtype=np.float64))
            target_parts.append(np.asarray(target_input, dtype=np.float64))
        proprio_all = np.concatenate(proprio_parts, axis=0)
        target_all = np.concatenate(target_parts, axis=0)
        q = policy.predict(proprio_all, target_all)
        mode_nonfinite[mode] = int(np.count_nonzero(~np.isfinite(q)))
        agg = score_commands(q, true_xyz, true_off, true_bias)
        mode_errors[mode] = agg['errors_mm']
        scores[mode] = {
            'official': mode in OFFICIAL_MODES,
            'proprio_shape': list(proprio_all.shape),
            'target_input_shape': list(target_all.shape),
            'nonfinite_command_values': mode_nonfinite[mode],
            'aggregate': agg,
            'per_bias': _per_bias_scores(q, true_xyz, true_off, true_bias, biases, n),
        }

    # Accepted analytic API expert baseline, scored through the very same scorer.
    api_q, api_reach = api_expert_commands(kin, true_xyz, true_off, true_bias)
    api_valid = api_reach & np.isfinite(api_q).all(axis=1)
    api_pool = np.flatnonzero(api_valid)
    if not api_pool.size:
        raise RuntimeError('the accepted analytic API expert is unreachable for every target')
    api_agg = score_commands(api_q[api_pool], true_xyz[api_pool], true_off[api_pool],
                             true_bias[api_pool])
    api_errors = np.full(len(true_xyz), np.nan)
    api_errors[api_pool] = api_agg['errors_mm']
    api_per_bias = {}
    for bi, b in enumerate(biases):
        key = f'{float(b):g}'
        sl = slice(bi * n, (bi + 1) * n)
        pool = np.flatnonzero(api_valid[sl])
        if pool.size:
            api_per_bias[key] = compact(score_commands(
                api_q[sl][pool], true_xyz[sl][pool], true_off[sl][pool],
                true_bias[sl][pool]))
        else:  # pragma: no cover
            api_per_bias[key] = compact(_empty_score())

    # v1/v2/v3 side-by-side comparison using the same targets and bias levels.
    v1_policy = None
    v2_policy = None
    v1_reason = None
    v2_reason = None
    if not Path(args.v1_onnx).is_file():
        v1_reason = f'ONNX model not found: {args.v1_onnx}'
    else:
        try:
            v1_policy = OnnxPolicy(args.v1_onnx, target_dim=5)
        except Exception as exc:  # noqa: BLE001
            v1_reason = f'{type(exc).__name__}: {exc}'
    if not Path(args.v2_onnx).is_file():
        v2_reason = f'ONNX model not found: {args.v2_onnx}'
    else:
        try:
            v2_policy = OnnxPolicy(args.v2_onnx, target_dim=6)
        except Exception as exc:  # noqa: BLE001
            v2_reason = f'{type(exc).__name__}: {exc}'
    comparison = {
        'schema': COMPARISON_SCHEMA,
        'protocol': (
            'same 100 targets x 3 official bias levels; v3 consumes tip_x_bias_m directly '
            '(zero manual offset), v1/v2 consume target X shifted by +bias (legacy manual '
            'UI delta-X); all scored with the same physical tip model '
            'FK + axial*z_axis - bias*[1,0,0]'),
        'bias_levels_mm': [float(v) for v in biases],
        'axial_offset_mm': axial,
        'models': {},
    }
    try:
        comp_models = _compare_models(policy, v1_policy, v2_policy, targets, biases, seed,
                                      canon_deg, workspace_root)
        comparison['models'] = comp_models
    except Exception as exc:  # noqa: BLE001 - comparison must not break v3 gate
        comparison['error'] = f'{type(exc).__name__}: {exc}'
    if v1_reason or v2_reason:
        comparison['legacy_load_errors'] = {'v1': v1_reason, 'v2': v2_reason}

    gate = dict(env.GATE)
    gate.update({
        'official_modes': list(OFFICIAL_MODES),
        'informational_modes': list(INFORMATIONAL_MODES),
        'analytic_passed': bool(env.gate_passed(scores[MODE_ANALYTIC]['aggregate'])),
        'zeroed_passed': bool(env.gate_passed(scores[MODE_ZEROED]['aggregate'])),
        'jittered_passed': bool(env.gate_passed(scores[MODE_JITTERED]['aggregate'])),
        'randomised_passed': bool(env.gate_passed(scores[MODE_RANDOMISED]['aggregate'])),
    })
    gate['passed'] = bool(gate['analytic_passed'] and gate['zeroed_passed'])

    rejected = int(sum(picked['rejects'].values()))
    sampling = {
        'criterion': 'env.solve_ik_canonical reachable AND PWM-safe '
                     '(0 soft-limit violations, ID 4 == 0) for all official bias levels',
        'attempts': int(picked['attempts']),
        'max_attempts': int(picked['max_attempts']),
        'rejected': rejected,
        'rejects': dict(picked['rejects']),
        'bias_levels_mm': [float(v) for v in biases],
        'axial_offsets_mm': [float(v) for v in axial_offsets],
    }

    report = {
        'schema': REPORT_SCHEMA,
        'task_id': 'C26-OPT2-POLICY-V3-CALIB-20261218',
        'generated_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'passed': gate['passed'],
        'software': {
            'script': str(SCRIPT_PATH),
            'script_sha256': sha256_file(SCRIPT_PATH),
            'python_version': platform.python_version(),
            'numpy_version': np.__version__,
            'onnxruntime_version': policy.ort_version,
            'torch_version': getattr(getattr(env, 'torch', None), '__version__', None),
            'platform': platform.platform(),
            'device': 'cpu',
            'env_module_path': str(Path(env.__file__).resolve()),
            'env_module_sha256': sha256_file(Path(env.__file__).resolve()),
            'env_schema': env.ENV_SCHEMA,
            'model_schema': env.MODEL_SCHEMA,
        },
        'workspace': str(workspace_root),
        'env_worktree': str(Path(env.WORKTREE)),
        'env_dir': str(ENV_DIR),
        'onnx_path': str(policy.path.resolve()),
        'onnx_sha256': onnx_sha,
        'onnxruntime_version': policy.ort_version,
        'seed': seed,
        'n_targets': n,
        'n_samples': n * k,
        'bias_levels_mm': [float(v) for v in biases],
        'tip_x_bias_eval_mm': list(env.TIP_X_BIAS_EVAL_MM),
        'axial_offsets_mm': [float(v) for v in axial_offsets],
        'tip_offsets_mm': [float(v) for v in axial_offsets],
        'target_box_mm': env.TARGET_BOX_MM,
        'target_sampling_attempts': int(picked['attempts']),
        'target_sampling': sampling,
        'protocol': {
            'name': REPORT_SCHEMA,
            'official_gate_modes': list(OFFICIAL_MODES),
            'informational_modes': list(INFORMATIONAL_MODES),
            'target_sampling': 'independent env.sample_targets(1, rng, '
                               'include_canonical=False) draws; accepted only if '
                               'env.solve_ik_canonical is reachable and PWM-safe for all '
                               'official bias levels',
            'physical_error': 'env.score_commands: quantise to integer PWM ticks, recover '
                              'the executed joints, forward-kinematics the physical '
                              'fingertip (FK + axial*z_axis - bias*[1,0,0]), compare',
            'gate': dict(env.GATE),
            'baseline': 'EyeInHandKinematics.solve_4axis_ik_pwms(target+[bias,0,0], '
                        'preferred_pitch_deg=180.0, tip_axial_offset_mm=offset) scored '
                        'with the same env.score_commands',
        },
        'observation_modes': observation_mode_contract(seed),
        'modes': {
            mode: {
                'official': scores[mode]['official'],
                'proprio_shape': scores[mode]['proprio_shape'],
                'target_input_shape': scores[mode]['target_input_shape'],
                'nonfinite_command_values': scores[mode]['nonfinite_command_values'],
                'aggregate': compact(scores[mode]['aggregate']),
                'per_bias': {key: compact(sc)
                             for key, sc in scores[mode]['per_bias'].items()},
            } for mode in MODES
        },
        'api_expert_baseline': {
            'settings': {'preferred_pitch_deg': float(env.PREFERRED_PITCH_DEG),
                         'bias_levels_mm': [float(v) for v in biases],
                         'axial_offset_mm': axial,
                         'effective_target': 'target + [bias, 0, 0]'},
            'reachable': int(api_valid.sum()),
            'scored_samples': int(api_valid.sum()),
            'aggregate': compact(api_agg),
            'per_bias': api_per_bias,
        },
        'v1_v2_v3_comparison': comparison,
        'gate': gate,
        'provenance': truth,
        'elapsed_s': round(time.time() - t0, 3),
    }

    rows = _csv_rows(targets, biases, mode_errors, api_errors)
    with (out_dir / CSV_NAME).open('w', newline='', encoding='utf-8') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (out_dir / MD_NAME).write_text(build_markdown(report, rows), encoding='utf-8')
    clean = _sanitise(report)
    (out_dir / JSON_NAME).write_text(
        json.dumps(clean, indent=2, ensure_ascii=False), encoding='utf-8')
    report_path.write_text(json.dumps(clean, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({
        'passed': report['passed'],
        'onnx': str(policy.path),
        'onnx_sha256': onnx_sha,
        'n_samples': report['n_samples'],
        'analytic': report['modes'][MODE_ANALYTIC]['aggregate'],
        'zeroed': report['modes'][MODE_ZEROED]['aggregate'],
        'gate': report['gate'],
        'report_path': str(report_path),
    }, indent=2, ensure_ascii=False))
    return 0 if report['passed'] else 2


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--onnx', required=True,
                        help='v3 policy ONNX (proprio (1,10) + target (1,7) -> '
                             'target_joints (1,5))')
    parser.add_argument('--out-dir', required=True,
                        help='directory for eval-100-targets.{json,csv,md}')
    parser.add_argument('--report-path', default=None,
                        help='path for the combined v3 + v1/v2/v3 eval_report.json')
    parser.add_argument('--n', type=int, default=100)
    parser.add_argument('--seed', type=int, default=20261218)
    parser.add_argument('--bias-levels', type=float, nargs='+', default=[0.0, 25.0, 35.0])
    parser.add_argument('--axial-offsets', type=float, nargs='+', default=[0.0])
    parser.add_argument('--workspace', default=DEFAULT_WORKTREE)
    parser.add_argument('--v1-onnx', default=DEFAULT_V1_ONNX)
    parser.add_argument('--v2-onnx', default=DEFAULT_V2_ONNX)
    args = parser.parse_args(argv)
    return run(args)


if __name__ == '__main__':
    raise SystemExit(main())
