"""100-target offline acceptance benchmark for the C26 4-DOF v2 grasp policy.

Official v2 protocol (fixed seed, deterministic, reproducible; no hardware, no network):

  * target selection -- 100 independent targets are drawn from ``TARGET_BOX_MM`` with
    ``np.random.default_rng(seed)`` through
    ``env.sample_targets(1, rng, include_canonical=False)``.  A target is ACCEPTED only if
    ``env.solve_ik_canonical`` reports ``reachable`` and PWM-safe (zero soft-limit
    violations, ID 4 == 0) for ALL THREE official tip offsets
    ``env.TIP_OFFSET_EVAL_MM``; otherwise it is resampled (hard guard: ``n * 200``
    attempts, then ``RuntimeError``).
  * observation modes -- for every accepted target and every one of the 3 tip offsets the
    ONNX policy is evaluated in four modes:
      - ``analytic`` (OFFICIAL GATE): proprio = the canonical IK joints of the observed
        target with zero jitter and zero velocities, i.e.
        ``env.sample_proprio(..., jitter_deg=0.0, dq_max=0.0)``; target input = the TRUE
        target.  This is the deterministic settled-state feed-forward protocol.
      - ``zeroed`` (OFFICIAL GATE, anti-leak control): proprio = all zeros; target input =
        the TRUE target.  Passing it proves the policy computes the command from the
        target instead of copying the measured joints.
      - ``jittered`` (informational): proprio = canonical joints +-4.0 deg measured-joint
        jitter, seeded from ``rng(seed + 2)``; target input = the TRUE target.
      - ``randomised`` (informational): +-2.0 mm target-observation noise, +-1.0 deg servo
        backlash and +-4.0 deg proprio jitter, seeded from ``rng(seed + 3)``; the policy
        consumes the NOISY observed target input while the physical error is measured
        against the TRUE target.
  * physical error -- always ``env.score_commands(q_policy, true_target_xyz, offset_mm)``:
    the commanded joints are quantised to integer PWM ticks, the executed joints are
    recovered from those ticks and the PHYSICAL fingertip (``L3_eff = 155 + offset``) is
    forward-kinematically compared with the true target.
  * baseline -- the accepted analytic API expert
    ``EyeInHandKinematics.solve_4axis_ik_pwms(..., preferred_pitch_deg=180.0,
    tip_axial_offset_mm=offset)`` scored through the SAME ``env.score_commands``.
  * gates -- aggregated over 100 targets x 3 offsets = 300 samples.  BOTH the ``analytic``
    and the ``zeroed`` mode must satisfy ``env.GATE`` (median <= 0.5 mm, p95 <= 1.0 mm,
    max <= 2.0 mm, soft-limit violations == 0, ID 4 non-zero == 0).  ``jittered`` and
    ``randomised`` are reported for information only.
  * outputs -- ``eval-100-targets.json`` (also printed to stdout), ``eval-100-targets.csv``
    and ``eval-100-targets.md`` (Chinese) inside ``--out-dir``; exit code 0 on PASS else 2.

Usage (from the worktree root, or from a delivery directory where this file is copied as
``eval_100_targets.py`` next to ``s2_ff_target_4dof_v2.onnx``)::

    python -B c26_isaac/scripts/eval_4dof_grasp_policy_v2.py \
        --onnx <delivery>/s2_ff_target_4dof_v2.onnx --out-dir <delivery>/eval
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
# Path bootstrap -- must work in both directions
#   (a) run from the worktree: the frozen env module sits next to this script;
#   (b) copied into a delivery directory as ``eval_100_targets.py``: the env module is
#       looked up next to the script first, then in ``<workspace>/c26_isaac/scripts``.
# ``<workspace>`` (for the ``calibration`` package) and the resolved env directory are
# both put on ``sys.path``.
# ---------------------------------------------------------------------------
SCRIPT_PATH = Path(__file__).resolve()
SCRIPT_DIR = SCRIPT_PATH.parent
ENV_MODULE = 'c26_4dof_grasp_env_v2'
DEFAULT_WORKTREE = 'D:/c26_isaac/.worktrees/codex/visual-servo-nav-20261122'
WORKTREE = Path(DEFAULT_WORKTREE)
if (SCRIPT_DIR / (ENV_MODULE + '.py')).is_file():
    ENV_DIR = SCRIPT_DIR
else:
    ENV_DIR = WORKTREE / 'c26_isaac' / 'scripts'
for _bootstrap_path in (str(WORKTREE), str(ENV_DIR)):
    if _bootstrap_path not in sys.path:
        sys.path.insert(0, _bootstrap_path)

try:
    import c26_4dof_grasp_env_v2 as env  # noqa: E402
except ImportError as _exc:  # pragma: no cover - operator guidance only
    raise SystemExit(
        'cannot import {mod}: searched next to {script_dir} and in {env_dir}; '
        'pass --workspace <worktree> or place {mod}.py next to this script'.format(
            mod=ENV_MODULE, script_dir=SCRIPT_DIR, env_dir=ENV_DIR)) from _exc

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
REPORT_SCHEMA = 'c26-4dof-grasp-eval-100-v2'
JOINTS4 = ('base_yaw', 'shoulder_pitch', 'elbow_pitch', 'wrist_pitch')

MODE_ANALYTIC = 'analytic'
MODE_ZEROED = 'zeroed'
MODE_JITTERED = 'jittered'
MODE_RANDOMISED = 'randomised'
MODES = (MODE_ANALYTIC, MODE_ZEROED, MODE_JITTERED, MODE_RANDOMISED)
OFFICIAL_MODES = (MODE_ANALYTIC, MODE_ZEROED)
INFORMATIONAL_MODES = (MODE_JITTERED, MODE_RANDOMISED)
# rng() offsets fixed by the official protocol (zeroed needs no randomness).
MODE_SEED_OFFSET = {MODE_ANALYTIC: 1, MODE_JITTERED: 2, MODE_RANDOMISED: 3}
# ``env.sample_proprio`` default ``dq_max`` (rad/s) used by the jittered/randomised modes.
PROPRIO_VELOCITY_NOISE_RAD_S = 1.5
MAX_ATTEMPTS_PER_TARGET = 200
JSON_NAME = 'eval-100-targets.json'
CSV_NAME = 'eval-100-targets.csv'
MD_NAME = 'eval-100-targets.md'


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def sha256_file(path):
    """SHA-256 hex digest of a file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def resolve_workspace(workspace):
    """Return the first root that actually carries the ``calibration`` package."""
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
    """Import the accepted analytic API expert from the workspace root."""
    root = str(Path(workspace_root))
    if root not in sys.path:
        sys.path.insert(0, root)
    from calibration.arm_hand_eye_tool import EyeInHandKinematics
    return EyeInHandKinematics()


def compact(score):
    """Score dict without the raw per-sample error vector (JSON friendly)."""
    return {k: v for k, v in score.items() if k != 'errors_mm'}


def score_commands(q_rad, targets_xyz, tip_offsets_mm):
    """Official physical-error scorer, tolerant of non-finite policy output."""
    with warnings.catch_warnings():
        # A broken policy can emit inf/nan; the PWM quantisation then casts invalid
        # values.  The resulting scores are non-finite and fail the gate anyway.
        warnings.simplefilter('ignore', RuntimeWarning)
        return env.score_commands(q_rad, targets_xyz, tip_offsets_mm)


def _empty_score():
    """Score-shaped dict for an empty sample subset (keeps the report schema stable)."""
    return {
        'n': 0, 'errors_mm': np.zeros(0, dtype=np.float64),
        'median_mm': None, 'p95_mm': None, 'max_mm': None, 'mean_mm': None,
        'soft_limit_violations': 0, 'soft_limit_violation_rate': 0.0,
        'joint_limit_violations': 0, 'id4_nonzero': 0, 'id4_nonzero_rate': 0.0,
        'wrist_roll_max_abs_rad': 0.0, 'max_abs_active_deg': 0.0,
        'pwm_min': 0, 'pwm_max': 0,
    }


def _fresh_rng(mode, seed):
    """Deterministic per-mode rng (``zeroed`` is noise-free and gets none)."""
    if mode not in MODE_SEED_OFFSET:
        return None
    return np.random.default_rng(int(seed) + MODE_SEED_OFFSET[mode])


def _cell(value, digits=4):
    """CSV cell: rounded float, or empty when missing / non-finite."""
    if value is None:
        return ''
    val = float(value)
    return round(val, digits) if math.isfinite(val) else ''


def _num(value, digits=4):
    """Format a number for markdown; non-finite / missing values render as ``n/a``."""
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
    """Recursively convert numpy scalars and replace non-finite floats with ``None``."""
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
def pick_targets(n, seed, *, max_attempts=None):
    """Draw ``n`` canonical-reachable, PWM-safe targets at all 3 official tip offsets.

    Each attempt consumes EXACTLY one ``env.sample_targets(1, rng, ...)`` draw from a
    single ``np.random.default_rng(seed)`` stream, so the accepted set is fully determined
    by ``(n, seed)``.  The canonical solution of every accepted (target, offset) pair is
    kept -- it is the teacher used by the deterministic/proprio-jittered observation modes.

    Returns a dict with ``targets`` (n,3) mm, ``offsets_mm`` (3,), ``attempts`` and the
    per-offset ``canonical`` arrays (all shaped ``(3, n, ...)``).
    """
    n = int(n)
    if n <= 0:
        raise ValueError('n must be positive')
    offsets = np.asarray(env.TIP_OFFSET_EVAL_MM, dtype=np.float64).reshape(-1)
    k = len(offsets)
    limit = int(max_attempts) if max_attempts is not None else n * MAX_ATTEMPTS_PER_TARGET
    rng = np.random.default_rng(int(seed))

    targets = np.zeros((n, 3), dtype=np.float64)
    angles_deg = np.full((k, n, 5), np.nan)
    angles_rad = np.full((k, n, 5), np.nan)
    pwms = np.full((k, n, 5), -1, dtype=np.int64)
    tip_err_mm = np.full((k, n), np.inf)
    reachable = np.zeros((k, n), dtype=bool)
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
        tgt = np.repeat(cand[None, :], k, axis=0)
        ik = env.solve_ik_canonical(tgt, offsets)
        if not bool(ik['reachable'].all()):
            rejects['unreachable'] += 1
            continue
        if not (np.isfinite(ik['angles_rad']).all() and np.isfinite(ik['tip_err_mm']).all()):
            rejects['nonfinite'] += 1
            continue
        # PWM-safe means: after the verified servo quantisation no active tick may leave
        # [900, 2100] and ID 4 must stay exactly 0 (same definition as the policy gate).
        sc = score_commands(ik['angles_rad'], tgt, offsets)
        if sc['soft_limit_violations'] != 0 or sc['id4_nonzero'] != 0:
            rejects['pwm_unsafe'] += 1
            continue
        targets[picked] = cand
        angles_deg[:, picked] = ik['angles_deg']
        angles_rad[:, picked] = ik['angles_rad']
        pwms[:, picked] = ik['pwms']
        tip_err_mm[:, picked] = ik['tip_err_mm']
        reachable[:, picked] = ik['reachable']
        picked += 1

    return {
        'targets': targets,
        'offsets_mm': offsets,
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
def build_observations(mode, targets_xyz, tip_offsets_mm, canonical_angles_deg, rng):
    """Build ``(proprio (N,10), target_input (N,6))`` for one official observation mode.

    ``canonical_angles_deg`` is the ``env.solve_ik_canonical`` solution of the observed
    target for the SAME per-row tip offsets (degrees, ``(N, 5)``).  The returned
    ``proprio`` is float64 because ``env.score_commands`` consumes float64 joint angles.
    """
    tgt = np.asarray(targets_xyz, dtype=np.float64).reshape(-1, 3)
    n = len(tgt)
    off = np.asarray(tip_offsets_mm, dtype=np.float64).reshape(-1)
    if off.size == 1:
        off = np.full(n, float(off[0]))
    elif off.size != n:
        raise ValueError(f'tip_offsets_mm must be scalar or length {n}, got {off.size}')

    if mode == MODE_ZEROED:
        return np.zeros((n, 10), dtype=np.float64), env.make_target_input(tgt, off)

    if mode == MODE_RANDOMISED:
        # env.build_observation applies the frozen domain randomisation: +-2.0 mm
        # observed-target noise, canonical proprio of the OBSERVED target, +-4.0 deg
        # measured-joint jitter and +-1.0 deg servo backlash.
        proprio, target_input, _obs_xyz, _obs_off = env.build_observation(tgt, off, rng)
        return proprio, target_input

    if mode in (MODE_ANALYTIC, MODE_JITTERED):
        q_deg = np.asarray(canonical_angles_deg, dtype=np.float64)
        if q_deg.shape != (n, 5):
            raise ValueError(f'canonical_angles_deg must be ({n}, 5), got {q_deg.shape}')
        expert = {'angles_deg': q_deg}
        if mode == MODE_ANALYTIC:
            proprio = env.sample_proprio(tgt, off, rng, expert=expert,
                                         jitter_deg=0.0, dq_max=0.0)
        else:
            proprio = env.sample_proprio(tgt, off, rng, expert=expert,
                                         jitter_deg=float(env.PROPRIO_JITTER_DEG))
        return proprio, env.make_target_input(tgt, off)

    raise ValueError(f'unknown observation mode: {mode!r}')


def observation_mode_contract(seed):
    """Exact, machine-readable description of what each mode feeds the policy."""
    seed = int(seed)
    return {
        MODE_ANALYTIC: {
            'official': True,
            'description': 'deterministic settled-state feed-forward (official gate)',
            'proprio': 'env.sample_proprio(true_xyz, offset, rng(seed+1), '
                       'expert=canonical, jitter_deg=0.0, dq_max=0.0)',
            'target_input': 'env.make_target_input(true_xyz, offset)',
            'proprio_jitter_deg': 0.0,
            'proprio_velocity_noise_rad_s': 0.0,
            'rng_seed': seed + 1,
        },
        MODE_ZEROED: {
            'official': True,
            'description': 'uninformative proprio anti-leak control (official gate)',
            'proprio': 'zeros((N, 10))',
            'target_input': 'env.make_target_input(true_xyz, offset)',
            'rng_seed': None,
        },
        MODE_JITTERED: {
            'official': False,
            'description': 'measured-joint jitter robustness (informational)',
            'proprio': 'env.sample_proprio(true_xyz, offset, rng(seed+2), '
                       'expert=canonical, jitter_deg=4.0)',
            'target_input': 'env.make_target_input(true_xyz, offset)',
            'proprio_jitter_deg': float(env.PROPRIO_JITTER_DEG),
            'proprio_velocity_noise_rad_s': PROPRIO_VELOCITY_NOISE_RAD_S,
            'rng_seed': seed + 2,
        },
        MODE_RANDOMISED: {
            'official': False,
            'description': 'domain-randomised robustness, scored against the TRUE target '
                           '(informational)',
            'proprio': 'env.build_observation(true_xyz, offset, rng(seed+3))',
            'target_input': 'env.make_target_input(observed_xyz, offset)',
            'target_obs_noise_mm': float(env.TARGET_OBS_NOISE_MM),
            'servo_backlash_deg': float(env.BACKLASH_DEG),
            'proprio_jitter_deg': float(env.PROPRIO_JITTER_DEG),
            'proprio_velocity_noise_rad_s': PROPRIO_VELOCITY_NOISE_RAD_S,
            'error_reference': 'true target',
            'rng_seed': seed + 3,
        },
    }


# ---------------------------------------------------------------------------
# 3) ONNX policy wrapper (fixed batch-1 v2 contract)
# ---------------------------------------------------------------------------
class OnnxPolicy:
    """Fixed-batch ONNX policy: ``proprio`` (1,10) + ``target`` (1,6) -> ``target_joints``."""

    INPUT_CONTRACT = {'proprio': ((1, 10), 'tensor(float)'),
                      'target': ((1, 6), 'tensor(float)')}
    OUTPUT_CONTRACT = [('target_joints', (1, 5), 'tensor(float)')]
    PROPRIO_DIM = 10
    TARGET_DIM = 6
    ACTION_DIM = 5

    def __init__(self, path):
        try:
            import onnxruntime as ort
        except ImportError as exc:  # pragma: no cover - environment guard
            raise SystemExit('onnxruntime is required to evaluate the ONNX policy') from exc
        self.path = Path(str(path))
        if not self.path.is_file():
            raise SystemExit(f'ONNX model not found: {self.path}')
        self.ort_version = getattr(ort, '__version__', 'unknown')
        self.session = ort.InferenceSession(str(self.path),
                                            providers=['CPUExecutionProvider'])
        inputs = {i.name: (tuple(i.shape), i.type) for i in self.session.get_inputs()}
        outputs = [(o.name, tuple(o.shape), o.type) for o in self.session.get_outputs()]
        if inputs != self.INPUT_CONTRACT:
            raise ValueError(f'ONNX input contract mismatch: got {inputs}, '
                             f'expected {self.INPUT_CONTRACT}')
        if outputs != self.OUTPUT_CONTRACT:
            raise ValueError(f'ONNX output contract mismatch: got {outputs}, '
                             f'expected {self.OUTPUT_CONTRACT}')
        self.output_name = self.OUTPUT_CONTRACT[0][0]

    def predict(self, proprio, target):
        """Per-sample ``session.run`` loop with float32 batch-1 inputs -> (N,5) float64."""
        proprio = np.asarray(proprio, dtype=np.float32)
        target = np.asarray(target, dtype=np.float32)
        if proprio.ndim != 2 or proprio.shape[1] != self.PROPRIO_DIM:
            raise ValueError(f'proprio must be (N, {self.PROPRIO_DIM}), got {proprio.shape}')
        if target.shape != (len(proprio), self.TARGET_DIM):
            raise ValueError(f'target must be ({len(proprio)}, {self.TARGET_DIM}), '
                             f'got {target.shape}')
        out = np.empty((len(proprio), self.ACTION_DIM), dtype=np.float64)
        for i in range(len(proprio)):
            got, = self.session.run([self.output_name], {
                'proprio': np.ascontiguousarray(proprio[i:i + 1]),
                'target': np.ascontiguousarray(target[i:i + 1]),
            })
            values = np.asarray(got, dtype=np.float64).reshape(-1)
            if values.shape != (self.ACTION_DIM,):
                raise ValueError(f'ONNX output must be (1, {self.ACTION_DIM}), '
                                 f'got {np.shape(got)}')
            out[i] = values
        return out


# ---------------------------------------------------------------------------
# 4) Accepted analytic API expert baseline
# ---------------------------------------------------------------------------
def api_expert_commands(kin, targets_xyz, tip_offsets_mm):
    """Accepted API expert -> exact quantised joint vector (ID 4 exactly 0).

    ``solve_4axis_ik_pwms`` returns the rounded per-servo PWM dict; the exact executed
    joint angle that tick realises is recovered per channel from the calibrated
    ``zero_pwm`` / ``sign`` / ``us_per_deg`` (same trick as the v1 eval script).
    """
    tgt = np.asarray(targets_xyz, dtype=np.float64).reshape(-1, 3)
    off = np.asarray(tip_offsets_mm, dtype=np.float64).reshape(-1)
    n = len(tgt)
    q = np.full((n, 5), np.nan)
    reachable = np.zeros(n, dtype=bool)
    for i in range(n):
        ik = kin.solve_4axis_ik_pwms([float(v) for v in tgt[i]],
                                     preferred_pitch_deg=float(env.PREFERRED_PITCH_DEG),
                                     tip_axial_offset_mm=float(off[i]))
        if not bool(ik.get('reachable')):
            continue
        pwms = ik['pwms']
        for ch_s, spec in kin.channels.items():
            name = spec['joint']
            if name not in JOINTS4:
                continue  # gripper / hardware-disabled wrist_roll (ID 4)
            pwm = int(pwms[int(ch_s)])
            deg = ((float(pwm) - float(spec['zero_pwm']))
                   / (int(spec['sign']) * float(spec['us_per_deg'])))
            q[i, JOINTS4.index(name)] = math.radians(deg)
        q[i, 4] = 0.0
        reachable[i] = bool(np.isfinite(q[i, :4]).all())
    return q, reachable


# ---------------------------------------------------------------------------
# 5) Reporting helpers
# ---------------------------------------------------------------------------
def _per_offset_scores(q_rad, true_xyz, true_off, offsets, n_per_offset):
    """Score a full command batch per tip-offset block (block order = official offsets)."""
    blocks = {}
    for oi, off in enumerate(offsets):
        sl = slice(oi * n_per_offset, (oi + 1) * n_per_offset)
        blocks[f'{float(off):g}'] = score_commands(q_rad[sl], true_xyz[sl], true_off[sl])
    return blocks


def _csv_rows(targets, offsets, mode_errors, api_errors):
    """One row per (target, tip offset): target xyz + per-mode policy error + API error."""
    rows = []
    n = len(targets)
    for oi, off in enumerate(offsets):
        for i in range(n):
            pos = oi * n + i
            row = {
                'index': int(i),
                'tip_offset_mm': round(float(off), 3),
                'target_x_mm': round(float(targets[i, 0]), 3),
                'target_y_mm': round(float(targets[i, 1]), 3),
                'target_z_mm': round(float(targets[i, 2]), 3),
            }
            for mode in MODES:
                row[f'{mode}_err_mm'] = _cell(mode_errors[mode][pos])
            row['api_err_mm'] = _cell(api_errors[pos])
            rows.append(row)
    return rows


def build_markdown(report, rows):
    """Chinese markdown report: mode/offset summary vs the gate thresholds + full table."""
    modes = report['modes']
    gate = report['gate']
    off_keys = [f'{float(v):g}' for v in report['tip_offsets_mm']]
    api_agg = report['api_expert_baseline']['aggregate']
    delta = report['policy_minus_api_baseline_mm']
    md = []
    md.append(f'# C26 4-DOF 抓取策略 {report["n_targets"]} 目标离线验收（v2 协议）')
    md.append('')
    md.append('> 目标：ID 4（wrist_roll）硬件禁用、4 轴有效（ID 0~3，7.407 us/deg，'
              '软限位 [900, 2100]）。本报告只做离线评估，不涉及真机运动。')
    md.append('')
    md.append('## 元信息')
    md.append('')
    md.append('| 项 | 值 |')
    md.append('|---|---|')
    md.append(f"| 生成时间 (UTC) | {report['generated_at_utc']} |")
    md.append(f"| workspace | `{report['workspace']}` |")
    md.append(f"| ONNX | `{Path(report['onnx_path']).name}` |")
    md.append(f"| ONNX sha256 | `{report['onnx_sha256']}` |")
    md.append(f"| onnxruntime | {report['onnxruntime_version']} "
              f"(CPUExecutionProvider，逐样本 batch=1) |")
    md.append(f"| 种子 seed | {report['seed']} |")
    md.append(f"| 目标数 n | {report['n_targets']}（采样尝试 "
              f"{report['target_sampling']['attempts']} 次，拒绝 {report['target_sampling']['rejected']} 次） |")
    md.append(f"| 评估样本 | {report['n_targets']} 目标 × {len(off_keys)} tip offset = "
              f"{report['n_samples']} |")
    md.append('| tip offsets (mm) | ' + ' / '.join(off_keys) + ' |')
    md.append(f"| 环境契约 | {report['software']['env_schema']} "
              f"(sha256 `{report['software']['env_module_sha256'][:16]}…`) |")
    md.append(f"| 模型契约 | {report['software']['model_schema']} |")
    md.append('')
    md.append('## 观测模式定义')
    md.append('')
    md.append('| 模式 | proprio（实测关节） | target（目标输入） | 官方门禁 |')
    md.append('|---|---|---|---|')
    md.append('| analytic | 观测目标的 canonical 关节解（零抖动、零速度） | 真实目标 | 是 |')
    md.append('| zeroed | 全 0（无信息，反泄漏对照） | 真实目标 | 是 |')
    md.append('| jittered | canonical 关节 + ±4.0° 关节抖动 | 真实目标 | 否（参考） |')
    md.append('| randomised | ±2.0 mm 目标噪声 + ±1.0° 伺服回差 + ±4.0° 关节抖动 | '
              '带噪声的观测目标 | 否（参考），误差按真实目标计 |')
    md.append('')
    md.append(f'## 门禁判定（{report["n_samples"]} 样本聚合）')
    md.append('')
    md.append('物理误差定义：命令关节 → 整数 PWM ticks（1500 / 7.407 us per deg / '
              '符号 (+1,-1,+1,-1)）→ 由 ticks 还原实际关节 → 正运动学物理指尖'
              '（L3_eff = 155 + tip offset）→ 与真实目标比较。')
    md.append('')
    md.append('| 指标 | 阈值 | analytic（官方） | zeroed（官方） | jittered（参考） | '
              'randomised（参考） | API 解析专家基线 |')
    md.append('|---|---|---|---|---|---|---|')
    md.append('| 中位误差 (mm) | ≤ 0.5 | '
              + ' | '.join(_num(modes[m]['aggregate']['median_mm'])
                           for m in MODES) + f" | {_num(api_agg['median_mm'])} |")
    md.append('| P95 误差 (mm) | ≤ 1.0 | '
              + ' | '.join(_num(modes[m]['aggregate']['p95_mm']) for m in MODES)
              + f" | {_num(api_agg['p95_mm'])} |")
    md.append('| 最大误差 (mm) | ≤ 2.0 | '
              + ' | '.join(_num(modes[m]['aggregate']['max_mm']) for m in MODES)
              + f" | {_num(api_agg['max_mm'])} |")
    md.append('| 平均误差 (mm) | — | '
              + ' | '.join(_num(modes[m]['aggregate']['mean_mm']) for m in MODES)
              + f" | {_num(api_agg['mean_mm'])} |")
    md.append('| 软限位违例 | = 0 | '
              + ' | '.join(str(modes[m]['aggregate']['soft_limit_violations'])
                           for m in MODES) + ' | 0 |')
    md.append('| ID 4 非零输出 | = 0 | '
              + ' | '.join(str(modes[m]['aggregate']['id4_nonzero']) for m in MODES)
              + ' | 0 |')
    md.append('| wrist_roll 最大绝对角 (rad) | = 0 | '
              + ' | '.join(_num(modes[m]['aggregate']['wrist_roll_max_abs_rad'], 6)
                           for m in MODES) + ' | 0.000000 |')
    md.append('| max_abs_active_deg | — | '
              + ' | '.join(_num(modes[m]['aggregate']['max_abs_active_deg'], 3)
                           for m in MODES) + f" | {_num(api_agg['max_abs_active_deg'], 3)} |")
    md.append('| 门禁结果 | — | '
              + ' | '.join('PASS' if gate[f'{m}_passed'] else 'FAIL'
                           for m in MODES) + ' | — |')
    md.append('')
    verdict = 'PASS' if gate['passed'] else 'FAIL'
    md.append(f"**最终判定：{verdict}**（analytic = "
              f"{'PASS' if gate['analytic_passed'] else 'FAIL'}，zeroed = "
              f"{'PASS' if gate['zeroed_passed'] else 'FAIL'}；两项官方门禁必须同时通过。"
              f"jittered / randomised 仅供参考，不计入判定。）")
    md.append('')
    md.append('策略相对 API 解析专家基线的误差差（正数 = 策略更差，mm）：')
    md.append('')
    md.append('| 模式 | 样本数 | 中位差 | P95 差 | 平均差 |')
    md.append('|---|---|---|---|---|')
    for mode in MODES:
        entry = delta[mode]
        md.append(f"| {mode} | {entry['n']} | {_num(entry['median_mm'])} | "
                  f"{_num(entry['p95_mm'])} | {_num(entry['mean_mm'])} |")
    md.append('')
    md.append('## 分 tip offset 明细')
    md.append('')
    md.append('| tip offset (mm) | 模式 | 中位 (mm) | P95 (mm) | 最大 (mm) | 平均 (mm) | '
              '软限位违例 | ID4 非零 | 门禁 |')
    md.append('|---|---|---|---|---|---|---|---|---|')
    for key in off_keys:
        for mode in MODES:
            sc = modes[mode]['per_offset'][key]
            md.append(f"| {key} | {mode} | {_num(sc['median_mm'])} | {_num(sc['p95_mm'])} | "
                      f"{_num(sc['max_mm'])} | {_num(sc['mean_mm'])} | "
                      f"{sc['soft_limit_violations']} | {sc['id4_nonzero']} | "
                      f"{'PASS' if env.gate_passed(sc) else 'FAIL'} |")
        sc = report['api_expert_baseline']['per_offset'][key]
        md.append(f"| {key} | API 专家 | {_num(sc['median_mm'])} | {_num(sc['p95_mm'])} | "
                  f"{_num(sc['max_mm'])} | {_num(sc['mean_mm'])} | "
                  f"{sc['soft_limit_violations']} | {sc['id4_nonzero']} | — |")
    md.append('')
    md.append(f'## 逐目标明细（{report["n_targets"]} 目标 × {len(off_keys)} tip offset = '
              f'{report["n_samples"]} 行，单位 mm）')
    md.append('')
    md.append('| # | tip offset | X | Y | Z | analytic | zeroed | jittered | randomised | '
              'API 专家 |')
    md.append('|---|---|---|---|---|---|---|---|---|---|')
    for row in rows:
        api_err = row['api_err_mm']
        api_txt = _num(api_err) if api_err != '' else 'n/a'
        md.append(f"| {row['index']} | {row['tip_offset_mm']} | {row['target_x_mm']} | "
                  f"{row['target_y_mm']} | {row['target_z_mm']} | "
                  f"{_num(row['analytic_err_mm'])} | {_num(row['zeroed_err_mm'])} | "
                  f"{_num(row['jittered_err_mm'])} | {_num(row['randomised_err_mm'])} | "
                  f"{api_txt} |")
    md.append('')
    md.append('## 抽样与可复现性')
    md.append('')
    sampling = report['target_sampling']
    md.append(f"- 目标抽样：`{sampling['criterion']}`")
    md.append(f"- 采样尝试 {sampling['attempts']} 次（上限 {sampling['max_attempts']}），"
              f"拒绝 {sampling['rejected']} 次 → {sampling['rejects']}")
    md.append(f"- seed = {report['seed']}；analytic/jittered/randomised 观测噪声分别由 "
              f"`rng(seed+1)` / `rng(seed+2)` / `rng(seed+3)` 生成，zeroed 无随机性。")
    md.append(f"- 基线：`EyeInHandKinematics.solve_4axis_ik_pwms("
              f"preferred_pitch_deg=180.0, tip_axial_offset_mm=offset)`；"
              f"API 可达 {report['api_expert_baseline']['reachable']} / "
              f"{report['n_samples']}，参与评分 "
              f"{report['api_expert_baseline']['scored_samples']} 个样本。")
    md.append('')
    md.append('## 溯源（冻结标定真值）')
    md.append('')
    prov = report['provenance']
    servo = prov['servo']
    md.append(f"- eye-in-hand 外参：`{Path(prov['eye_in_hand_path']).name}` "
              f"sha256 `{prov['eye_in_hand_sha256']}`（session {prov['eye_in_hand_session_id']}）")
    md.append(f"- 内参：`{Path(prov['intrinsics_path']).name}` "
              f"sha256 `{prov['intrinsics_sha256']}`")
    md.append(f"- 伺服映射：zero_pwm {servo['zero_pwm']}，us_per_deg {servo['us_per_deg']}，"
              f"signs {servo['signs']}，软限位 [{servo['min_pwm']}, {servo['max_pwm']}]，"
              f"禁用关节 {servo['disabled_joint']}")
    md.append(f"- 连杆长度 {prov['link_lengths_mm']} mm，关节限位 ±"
              f"{_num(prov['joint_limit_deg'], 4)}°，桌面 z = {prov['desk_z_mm']} mm")
    md.append(f"- 优先俯仰 {prov['preferred_pitch_deg']}°，指尖轴向偏移范围 "
              f"{prov['tip_axial_offset_mm_range']} mm，目标盒 {prov['target_box_mm']}")
    md.append(f"- 域随机化：回差 ±{prov['backlash_deg']}°，目标观测噪声 "
              f"±{prov['target_obs_noise_mm']} mm")
    md.append('')
    md.append(f"耗时 {report['elapsed_s']} s。")
    return '\n'.join(md) + '\n'


# ---------------------------------------------------------------------------
# 6) Driver
# ---------------------------------------------------------------------------
def run(args):
    t0 = time.time()
    seed = int(args.seed)
    n = int(args.n)
    offsets = np.asarray(env.TIP_OFFSET_EVAL_MM, dtype=np.float64).reshape(-1)
    k = len(offsets)

    policy = OnnxPolicy(args.onnx)                      # validates the I/O contract first
    workspace_root = resolve_workspace(args.workspace)  # puts <workspace> on sys.path
    kin = load_api_kinematics(workspace_root)
    truth = env.calibration_provenance()
    onnx_sha = sha256_file(policy.path)

    out_dir = Path(str(args.out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)

    picked = pick_targets(n, seed)
    targets = picked['targets']
    canon_deg = picked['canonical']['angles_deg']

    # 300 samples in official-offset block order: [off0 x n, off1 x n, off2 x n].
    true_xyz = np.tile(targets, (k, 1))
    true_off = np.repeat(offsets, n)

    scores = {}
    mode_errors = {}
    mode_nonfinite = {}
    for mode in MODES:
        rng = _fresh_rng(mode, seed)
        proprio_parts, target_parts = [], []
        for oi, off in enumerate(offsets):
            offs = np.full(n, float(off))
            proprio, target_input = build_observations(
                mode, targets, offs, canon_deg[oi], rng)
            proprio_parts.append(np.asarray(proprio, dtype=np.float64))
            target_parts.append(np.asarray(target_input, dtype=np.float64))
        proprio_all = np.concatenate(proprio_parts, axis=0)
        target_all = np.concatenate(target_parts, axis=0)
        q = policy.predict(proprio_all, target_all)
        mode_nonfinite[mode] = int(np.count_nonzero(~np.isfinite(q)))
        agg = score_commands(q, true_xyz, true_off)
        mode_errors[mode] = agg['errors_mm']
        scores[mode] = {
            'official': mode in OFFICIAL_MODES,
            'proprio_shape': list(proprio_all.shape),
            'target_input_shape': list(target_all.shape),
            'nonfinite_command_values': mode_nonfinite[mode],
            'aggregate': agg,
            'per_offset': _per_offset_scores(q, true_xyz, true_off, offsets, n),
        }

    # Accepted API expert baseline, scored through the very same scorer.
    api_q, api_reach = api_expert_commands(kin, true_xyz, true_off)
    api_valid = api_reach & np.isfinite(api_q).all(axis=1)
    api_pool = np.flatnonzero(api_valid)
    if not api_pool.size:  # pragma: no cover - would mean the API expert disagrees wholly
        raise RuntimeError('the accepted analytic API expert is unreachable for every '
                           'accepted target; target selection and baseline disagree')
    api_agg = score_commands(api_q[api_pool], true_xyz[api_pool], true_off[api_pool])
    api_errors = np.full(len(true_xyz), np.nan)
    api_errors[api_pool] = api_agg['errors_mm']
    api_per_offset = {}
    for oi, off in enumerate(offsets):
        key = f'{float(off):g}'
        sl = slice(oi * n, (oi + 1) * n)
        pool = np.flatnonzero(api_valid[sl])
        sl_xyz = true_xyz[sl]
        sl_off = true_off[sl]
        if pool.size:
            api_per_offset[key] = compact(score_commands(
                api_q[sl][pool], sl_xyz[pool], sl_off[pool]))
        else:  # pragma: no cover
            api_per_offset[key] = compact(_empty_score())

    # Policy minus API baseline (analytic is the official reference comparison).
    delta_api = {}
    for mode in MODES:
        errs = np.asarray(mode_errors[mode], dtype=np.float64)
        both = np.isfinite(errs) & np.isfinite(api_errors)
        diff = errs[both] - api_errors[both]
        delta_api[mode] = {
            'n': int(both.sum()),
            'median_mm': round(float(np.median(diff)), 4) if diff.size else None,
            'p95_mm': round(float(np.percentile(diff, 95)), 4) if diff.size else None,
            'mean_mm': round(float(np.mean(diff)), 4) if diff.size else None,
        }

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
                     '(0 soft-limit violations, ID 4 == 0) for all official tip offsets',
        'attempts': int(picked['attempts']),
        'max_attempts': int(picked['max_attempts']),
        'rejected': rejected,
        'rejects': dict(picked['rejects']),
        'tip_offsets_mm': [float(v) for v in offsets],
    }

    report = {
        'schema': REPORT_SCHEMA,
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
        'tip_offsets_mm': [float(v) for v in offsets],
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
                               'official tip offsets',
            'physical_error': 'env.score_commands: quantise to integer PWM ticks, recover '
                              'the executed joints, forward-kinematics the physical '
                              'fingertip (L3_eff = 155 + offset), compare with the target',
            'gate': dict(env.GATE),
            'baseline': 'EyeInHandKinematics.solve_4axis_ik_pwms('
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
                'per_offset': {key: compact(sc)
                               for key, sc in scores[mode]['per_offset'].items()},
            } for mode in MODES
        },
        'api_expert_baseline': {
            'settings': {'preferred_pitch_deg': float(env.PREFERRED_PITCH_DEG),
                         'tip_axial_offset_mm': [float(v) for v in offsets],
                         'joint_recovery': 'exact quantised angle per calibrated channel '
                                           '(zero_pwm / sign / us_per_deg)'},
            'reachable': int(api_valid.sum()),
            'scored_samples': int(api_valid.sum()),
            'unreachable': [[int(p % n), float(offsets[p // n])]
                            for p in np.flatnonzero(~api_valid)],
            'aggregate': compact(api_agg),
            'per_offset': api_per_offset,
        },
        'policy_minus_api_baseline_mm': delta_api,
        'gate': gate,
        'provenance': truth,
        'elapsed_s': round(time.time() - t0, 3),
    }

    rows = _csv_rows(targets, offsets, mode_errors, api_errors)

    with (out_dir / CSV_NAME).open('w', newline='', encoding='utf-8') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    (out_dir / MD_NAME).write_text(build_markdown(report, rows), encoding='utf-8')

    clean = _sanitise(report)
    (out_dir / JSON_NAME).write_text(
        json.dumps(clean, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(clean, indent=2, ensure_ascii=False))
    return 0 if report['passed'] else 2


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--onnx', required=True,
                        help='v2 policy ONNX (proprio (1,10) + target (1,6) -> '
                             'target_joints (1,5))')
    parser.add_argument('--out-dir', required=True,
                        help='directory for eval-100-targets.{json,csv,md}')
    parser.add_argument('--n', type=int, default=100, help='number of targets (default 100)')
    parser.add_argument('--seed', type=int, default=20261212, help='target-sampling seed')
    parser.add_argument('--workspace', default=DEFAULT_WORKTREE,
                        help='worktree root that carries the calibration package')
    args = parser.parse_args(argv)
    return run(args)


if __name__ == '__main__':
    raise SystemExit(main())
