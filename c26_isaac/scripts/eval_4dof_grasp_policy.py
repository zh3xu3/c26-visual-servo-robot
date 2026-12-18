"""100-target offline acceptance benchmark for the C26 4-DOF (ID 4 frozen) grasp policy.

Protocol (fixed seed, reproducible):
  * 100 independent random reachable C26 desk-workspace targets
    (X 150-240 mm, Y -80..80 mm, Z -75..+40 mm), each cross-checked against the
    verified analytic 4-axis IK and rejected/resampled if unreachable.
  * deterministic mode (official gate): the policy consumes the same localized target
    the analytic IK expert consumes; the commanded joint vector is quantised with the
    verified servo mapping (zero 1500, 7.407 us/deg, [900, 2100]) and the end-effector
    position error is measured against the target.
  * randomised mode (robustness): +-2 mm target-observation noise and +-1.0 deg servo
    backlash in the measured proprio; the policy and the analytic IK are compared on the
    SAME noisy observation against the true target.
  * gates: median <= 2.5 mm, p95 <= 4.0 mm, soft-limit violations == 0, ID 4 non-zero
    output == 0 % (wrist_roll is exactly 0.0 by construction).

Usage (from the worktree root):
    python -B <delivery>/eval_100_targets.py --onnx <delivery>/s2_ff_target_4dof.onnx \
        --out-dir <delivery>/eval
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_WORKTREE = 'D:/c26_isaac/.worktrees/codex/visual-servo-nav-20261122'
WORKTREE = Path(DEFAULT_WORKTREE)
if (SCRIPT_DIR.parent / 'c26_4dof_grasp_env.py').is_file():
    ENV_DIR = SCRIPT_DIR.parent
else:
    ENV_DIR = WORKTREE / 'c26_isaac' / 'scripts'
for p in (str(WORKTREE), str(ENV_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import c26_4dof_grasp_env as env  # noqa: E402
from calibration.arm_hand_eye_tool import EyeInHandKinematics  # noqa: E402

JOINTS4 = ('base_yaw', 'shoulder_pitch', 'elbow_pitch', 'wrist_pitch')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class OnnxPolicy:
    def __init__(self, path):
        import onnxruntime as ort
        self.path = Path(path)
        self.session = ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
        inputs = {i.name: (tuple(i.shape), i.type) for i in self.session.get_inputs()}
        outputs = [(o.name, tuple(o.shape), o.type) for o in self.session.get_outputs()]
        if inputs != {'proprio': ((1, 10), 'tensor(float)'),
                      'target': ((1, 5), 'tensor(float)')}:
            raise ValueError(f'ONNX input contract mismatch: {inputs}')
        if outputs != [('target_joints', (1, 5), 'tensor(float)')]:
            raise ValueError(f'ONNX output contract mismatch: {outputs}')
        self.ort_version = ort.__version__

    def predict(self, proprio, target):
        out = np.empty((len(proprio), 5), dtype=np.float64)
        for i in range(len(proprio)):
            got, = self.session.run(['target_joints'], {
                'proprio': proprio[i:i + 1].astype(np.float32),
                'target': target[i:i + 1].astype(np.float32)})
            out[i] = got[0]
        return out


def score_commands(q_rad, targets):
    q = np.asarray(q_rad, dtype=np.float64)
    pwms = env.angles_rad_to_pwms(q)
    active = pwms[:, :4]
    violations = int(np.count_nonzero((active < env.PWM_MIN) | (active > env.PWM_MAX)))
    id4_nonzero = int(np.count_nonzero(np.abs(q[:, 4]) > 0.0))
    pos = env.fk_numpy(env.pwms_to_angles_rad(pwms))
    err = np.linalg.norm(pos - np.asarray(targets, dtype=np.float64), axis=1)
    return {
        'errors_mm': err,
        'median_mm': round(float(np.median(err)), 4),
        'p95_mm': round(float(np.percentile(err, 95)), 4),
        'max_mm': round(float(np.max(err)), 4),
        'mean_mm': round(float(np.mean(err)), 4),
        'soft_limit_violations': violations,
        'soft_limit_violation_rate': round(violations / max(1, active.size), 6),
        'id4_nonzero': id4_nonzero,
        'id4_nonzero_rate': round(id4_nonzero / max(1, len(targets)), 6),
        'wrist_roll_max_abs_rad': float(np.abs(q[:, 4]).max()) if len(q) else 0.0,
    }


def pick_targets(kin, n, seed):
    """Deterministic 100 independent random reachable targets."""
    rng = np.random.default_rng(seed)
    picked = []
    attempts = 0
    while len(picked) < n:
        attempts += 1
        if attempts > n * 50:
            raise RuntimeError('could not sample enough reachable targets')
        cand = env.sample_targets(1, rng, include_canonical=False)[0]
        ik = kin.solve_4axis_ik_pwms([float(v) for v in cand])
        if not ik['reachable']:
            continue
        if float(ik['fk_err_mm']) > 1.0:
            continue
        picked.append([float(v) for v in cand])
    return np.asarray(picked, dtype=np.float64), attempts


def ik_predict_commands(kin, targets_xyz):
    """Analytic 4-axis expert -> absolute 5-joint target vector (ID 4 exactly 0)."""
    q = np.zeros((len(targets_xyz), 5), dtype=np.float64)
    reach = np.zeros(len(targets_xyz), dtype=bool)
    for i, xyz in enumerate(targets_xyz):
        ik = kin.solve_4axis_ik_pwms([float(v) for v in xyz])
        reach[i] = bool(ik['reachable'])
        if not ik['reachable']:
            q[i] = np.nan
            continue
        for ch in (0, 1, 2, 3):
            pwm = int(ik['pwms'][ch])
            # Recover the exact quantised servo angle that this PWM realises.
            spec = kin.channels[str(ch)]
            deg = (pwm - float(spec['zero_pwm'])) / (int(spec['sign']) * float(spec['us_per_deg']))
            q[i, JOINTS4.index(spec['joint'])] = np.radians(deg)
        q[i, 4] = 0.0
    return q, reach


def build_observation(targets, rng, *, randomise):
    n = len(targets)
    obs = targets.copy()
    if randomise:
        obs = obs + rng.uniform(-env.TARGET_OBS_NOISE_MM, env.TARGET_OBS_NOISE_MM, size=(n, 3))
    proprio = env.sample_proprio(obs, rng)
    if randomise:
        proprio[:, :5] += np.radians(rng.uniform(-env.BACKLASH_DEG, env.BACKLASH_DEG, size=(n, 5)))
        proprio[:, 4] = 0.0
    stage = env.stage_from_z(obs[:, 2])
    target_input = np.stack([obs[:, 0], obs[:, 1], obs[:, 2], stage, np.zeros(n)], axis=-1)
    return proprio, target_input, obs


def compact(score):
    return {k: v for k, v in score.items() if k != 'errors_mm'}


def run(args):
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wk = Path(args.workspace)
    kin = EyeInHandKinematics()
    truth = env.calibration_provenance()
    targets, attempts = pick_targets(kin, args.n, args.seed)
    policy = OnnxPolicy(args.onnx)

    rng_det = np.random.default_rng(args.seed + 1)
    proprio_det, target_det, _ = build_observation(targets, rng_det, randomise=False)
    q_policy_det = policy.predict(proprio_det, target_det)
    q_ik_det, reach_det = ik_predict_commands(kin, target_det[:, :3])
    policy_det = score_commands(q_policy_det, targets)
    ik_det = score_commands(q_ik_det, targets)

    rng_rnd = np.random.default_rng(args.seed + 2)
    proprio_rnd, target_rnd, obs_rnd = build_observation(targets, rng_rnd, randomise=True)
    q_policy_rnd = policy.predict(proprio_rnd, target_rnd)
    q_ik_rnd, reach_rnd = ik_predict_commands(kin, obs_rnd)
    policy_rnd = score_commands(q_policy_rnd, targets)
    ik_rnd = score_commands(q_ik_rnd, targets)

    delta = policy_det['errors_mm'] - ik_det['errors_mm']
    gate = {
        'median_mm_max': 2.5,
        'p95_mm_max': 4.0,
        'soft_limit_violations_max': 0,
        'id4_nonzero_max': 0,
        'deterministic_passed': bool(policy_det['median_mm'] <= 2.5
                                     and policy_det['p95_mm'] <= 4.0
                                     and policy_det['soft_limit_violations'] == 0
                                     and policy_det['id4_nonzero'] == 0),
        'randomised_passed': bool(policy_rnd['median_mm'] <= 2.5
                                  and policy_rnd['p95_mm'] <= 4.0
                                  and policy_rnd['soft_limit_violations'] == 0
                                  and policy_rnd['id4_nonzero'] == 0),
    }
    gate['passed'] = bool(gate['deterministic_passed'])

    rows = []
    for i in range(len(targets)):
        rows.append({
            'index': i,
            'target_x_mm': round(float(targets[i, 0]), 3),
            'target_y_mm': round(float(targets[i, 1]), 3),
            'target_z_mm': round(float(targets[i, 2]), 3),
            'policy_det_err_mm': round(float(policy_det['errors_mm'][i]), 4),
            'ik_det_err_mm': round(float(ik_det['errors_mm'][i]), 4),
            'delta_det_mm': round(float(delta[i]), 4),
            'policy_rand_err_mm': round(float(policy_rnd['errors_mm'][i]), 4),
            'ik_rand_err_mm': round(float(ik_rnd['errors_mm'][i]), 4),
        })

    report = {
        'schema': 'c26-4dof-grasp-eval-100-v1',
        'task_id': 'C26-ARM-4DOF-GRASP-20261208',
        'generated_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'workspace': str(wk),
        'onnx_path': str(args.onnx),
        'onnx_sha256': sha256(args.onnx),
        'onnxruntime_version': policy.ort_version,
        'mode': 'deterministic (official gate) + randomised robustness (reported)',
        'seed': args.seed,
        'n_targets': int(args.n),
        'target_sampling_attempts': int(attempts),
        'target_box_mm': env.TARGET_BOX_MM,
        'target_reachability': {
            'policy_det_ik_reachable': int(reach_det.sum()),
            'policy_rnd_ik_reachable': int(reach_rnd.sum()),
        },
        'domain_randomisation': {'target_obs_noise_mm': env.TARGET_OBS_NOISE_MM,
                                 'servo_backlash_deg': env.BACKLASH_DEG},
        'policy': {'deterministic': compact(policy_det), 'randomised': compact(policy_rnd)},
        'ik_expert_baseline': {'deterministic': compact(ik_det), 'randomised': compact(ik_rnd)},
        'policy_minus_ik_deterministic_mm': {
            'median_mm': round(float(np.median(delta)), 4),
            'p95_mm': round(float(np.percentile(delta, 95)), 4),
        },
        'gate': gate,
        'provenance': {
            'eye_in_hand_sha256': truth['eye_in_hand_sha256'],
            'intrinsics_sha256': truth['intrinsics_sha256'],
            'eye_in_hand_session_id': truth['eye_in_hand_session_id'],
            'servo': truth['servo'],
            'desk_z_mm': truth['desk_z_mm'],
            'cube_grasp_z_mm': truth['cube_grasp_z_mm'],
        },
        'elapsed_s': round(time.time() - t0, 3),
    }
    report['passed'] = gate['passed']
    (out_dir / 'eval-100-targets.json').write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')

    with (out_dir / 'eval-100-targets.csv').open('w', newline='', encoding='utf-8') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    md = []
    md.append('# C26 4-DOF 100 目标离线对照验收 (ID 4 frozen)\n')
    md.append(f"- seed = {args.seed}, n = {args.n}, ONNX = `{Path(args.onnx).name}` "
              f"sha256 = `{report['onnx_sha256'][:16]}…`")
    md.append(f"- gate: median <= 2.5 mm, p95 <= 4.0 mm, soft-limit violations = 0, "
              f"ID 4 non-zero = 0\n")
    md.append('## 汇总\n')
    md.append('| 指标 | 4 轴 ONNX 策略 (det) | 解析 IK 专家 (det) | 策略 (rand ±2mm/±1°) | IK (rand) | 门禁 |')
    md.append('|---|---|---|---|---|---|')
    md.append(f"| 中位误差 (mm) | {policy_det['median_mm']} | {ik_det['median_mm']} | "
              f"{policy_rnd['median_mm']} | {ik_rnd['median_mm']} | <= 2.5 |")
    md.append(f"| P95 误差 (mm) | {policy_det['p95_mm']} | {ik_det['p95_mm']} | "
              f"{policy_rnd['p95_mm']} | {ik_rnd['p95_mm']} | <= 4.0 |")
    md.append(f"| 最大误差 (mm) | {policy_det['max_mm']} | {ik_det['max_mm']} | "
              f"{policy_rnd['max_mm']} | {ik_rnd['max_mm']} | — |")
    md.append(f"| 软限位违例 | {policy_det['soft_limit_violations']} | "
              f"{ik_det['soft_limit_violations']} | {policy_rnd['soft_limit_violations']} | "
              f"{ik_rnd['soft_limit_violations']} | = 0 |")
    md.append(f"| ID 4 非零输出 | {policy_det['id4_nonzero']} | 0 | "
              f"{policy_rnd['id4_nonzero']} | 0 | = 0 |")
    md.append(f"| wrist_roll 最大 |q| (rad) | {policy_det['wrist_roll_max_abs_rad']} | 0.0 | "
              f"{policy_rnd['wrist_roll_max_abs_rad']} | 0.0 | = 0 |")
    md.append(f"\n**gate: {'PASS' if gate['passed'] else 'FAIL'}** "
              f"(deterministic={gate['deterministic_passed']}, "
              f"randomised={gate['randomised_passed']})\n")
    md.append('## 100 目标逐点对照表 (mm)\n')
    md.append('| # | X | Y | Z | 策略误差 | IK 误差 | 策略-IK | 策略(rand) | IK(rand) |')
    md.append('|---|---|---|---|---|---|---|---|---|')
    for row in rows:
        md.append(f"| {row['index']} | {row['target_x_mm']} | {row['target_y_mm']} | "
                  f"{row['target_z_mm']} | {row['policy_det_err_mm']} | "
                  f"{row['ik_det_err_mm']} | {row['delta_det_mm']} | "
                  f"{row['policy_rand_err_mm']} | {row['ik_rand_err_mm']} |")
    (out_dir / 'eval-100-targets.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report['passed'] else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--onnx', required=True)
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--n', type=int, default=100)
    parser.add_argument('--seed', type=int, default=20261208)
    parser.add_argument('--workspace', default=DEFAULT_WORKTREE)
    args = parser.parse_args(argv)
    return run(args)


if __name__ == '__main__':
    raise SystemExit(main())
