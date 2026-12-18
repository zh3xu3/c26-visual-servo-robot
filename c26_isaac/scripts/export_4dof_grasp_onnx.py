"""Export the trained C26 4-DOF grasp policy to ONNX + parity.npz + verify.py + SHA256.

Artifacts written into the delivery directory (all self-contained for the Pi):
  * ``s2_ff_target_4dof.onnx``  fixed-batch ONNX (opset 17)
  * ``parity.npz``              96 fixed inputs + PyTorch golden outputs for ARM64 parity
  * ``verify.py``               self-contained ARM64 ONNX Runtime parity/latency/safety check
  * ``model-card.json``         IO contract, training metrics, provenance, limitations
  * ``SHA256SUMS.json``         digests for every artifact above (verify.py re-computes them)

Usage:
    python -B c26_isaac/scripts/export_4dof_grasp_onnx.py \
        --checkpoint <delivery>/checkpoints/best.pt \
        --out-dir    <delivery>
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
WORKTREE = SCRIPT_DIR.parents[1]
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import c26_4dof_grasp_env as env  # noqa: E402


VERIFY_TEMPLATE = '''"""C26 4-DOF (ID 4 wrist_roll frozen) grasp policy ONNX parity/latency/safety check.

Fully offline and read-only: no camera, serial port, servo or actuator interface is
imported or touched.  Runs on the Raspberry Pi ARM64 (ONNX Runtime CPU) and on the
Windows build machine with the SAME expectations.

Checks:
  1. Re-computes every SHA-256 in SHA256SUMS.json.
  2. Enforces the exported ONNX tensor contract (names / shapes / dtypes).
  3. Rejects invalid inputs before inference (NaN/Inf, out-of-envelope XYZ, bad stage).
  4. Reproduces parity.npz PyTorch golden outputs with max |diff| < PARITY_TOL (1e-4).
  5. Safety: output wrist_roll (index 4) is exactly 0.0, the four active joints stay
     within the verified +-81.0044559 deg PWM limit, and PWM ticks stay in [900, 2100].
  6. Single-sample inference latency: max < 5 ms over --ticks measurements.

Usage:
    /home/zh3/c26_deploy/.venv/bin/python -B verify.py --json verify-pi.json
"""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent
PARITY_TOL = 1e-4
MAX_LATENCY_MS = 5.0
LIMIT_DEG = 81.00445524503847          # (2100-1500)/7.407 deg — verified ZX servo range
ZERO_PWM = 1500
US_PER_DEG = 7.407
SIGNS = (1, -1, 1, -1)                 # servo ID 0..3; ID 4 is hardware-disabled
PWM_MIN, PWM_MAX = 900, 2100
INPUTS = {
    'proprio': ((1, 10), np.dtype('float32'), 'tensor(float)'),
    'target': ((1, 5), np.dtype('float32'), 'tensor(float)'),
}
OUTPUTS = {'target_joints': ((1, 5), np.dtype('float32'), 'tensor(float)')}
X_ENVELOPE = (100.0, 320.0)
Y_ENVELOPE = (-160.0, 160.0)
Z_ENVELOPE = (-140.0, 120.0)


class Policy:
    def __init__(self, graph, threads=2):
        options = ort.SessionOptions()
        options.intra_op_num_threads = int(threads)
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(graph), sess_options=options,
                                            providers=['CPUExecutionProvider'])
        got_in = {x.name: (tuple(x.shape), x.type) for x in self.session.get_inputs()}
        want_in = {name: (spec[0], spec[2]) for name, spec in INPUTS.items()}
        if got_in != want_in:
            raise ValueError(f'ONNX input contract mismatch: {got_in}')
        got_out = [(x.name, tuple(x.shape), x.type) for x in self.session.get_outputs()]
        want_out = [(name, spec[0], spec[2]) for name, spec in OUTPUTS.items()]
        if got_out != want_out:
            raise ValueError(f'ONNX output contract mismatch: {got_out}')

    def infer(self, proprio, target):
        tensors = {'proprio': proprio, 'target': target}
        for name, value in tensors.items():
            shape, dtype, _ = INPUTS[name]
            if value.shape != shape or value.dtype != dtype or not np.isfinite(value).all():
                raise ValueError(f'invalid {name}')
        if not (X_ENVELOPE[0] <= target[0, 0] <= X_ENVELOPE[1]
                and Y_ENVELOPE[0] <= target[0, 1] <= Y_ENVELOPE[1]
                and Z_ENVELOPE[0] <= target[0, 2] <= Z_ENVELOPE[1]):
            raise ValueError('target outside the verified C26 workspace envelope')
        if int(target[0, 3]) not in (0, 1, 2):
            raise ValueError('invalid stage')
        action, = self.session.run(list(OUTPUTS), tensors)
        if action.shape != (1, 5) or not np.isfinite(action).all():
            raise ValueError('invalid policy output')
        return action


def stats(values):
    v = np.asarray(values, dtype=np.float64)
    return {'n': int(len(v)), 'p50_ms': float(np.median(v)),
            'p95_ms': float(np.percentile(v, 95)), 'max_ms': float(np.max(v))}


def safety_report(actions):
    act = np.asarray(actions, dtype=np.float64)
    deg = np.degrees(act[:, :4])
    pwm = np.rint(ZERO_PWM + np.asarray(SIGNS) * deg * US_PER_DEG).astype(np.int64)
    rolled = act[:, 4]
    return {
        'samples': int(len(act)),
        'max_abs_joint_deg': round(float(np.abs(deg).max()), 9),
        'joint_limit_deg': LIMIT_DEG,
        'joint_limit_violations': int(np.count_nonzero(np.abs(deg) > LIMIT_DEG + 1e-9)),
        'pwm_min': int(pwm.min()),
        'pwm_max': int(pwm.max()),
        'pwm_limit_violations': int(np.count_nonzero((pwm < PWM_MIN) | (pwm > PWM_MAX))),
        'wrist_roll_id4_nonzero': int(np.count_nonzero(rolled != 0.0)),
        'id4_exactly_zero': bool(np.all(rolled == 0.0)),
    }


def verify(threads, ticks):
    manifest = json.loads((ROOT / 'SHA256SUMS.json').read_text(encoding='utf-8'))
    digests = {}
    for name, digest in manifest.items():
        actual = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        if actual != digest:
            raise ValueError(f'artifact digest mismatch: {name}')
        digests[name] = actual

    data = np.load(ROOT / 'parity.npz', allow_pickle=False)
    proprio_all = data['proprio']
    target_all = data['target']
    golden_all = data['golden']
    if not (proprio_all.shape[1:] == (10,) and target_all.shape[1:] == (5,)
            and golden_all.shape == target_all.shape):
        raise ValueError('parity.npz array contract mismatch')
    policy = Policy(ROOT / 's2_ff_target_4dof.onnx', threads)

    # Invalid-input gate: NaN / Inf / out-of-envelope targets must be rejected.
    invalid_cases = []
    bad = target_all[0:1].copy()
    bad[0, 0] = np.nan
    invalid_cases.append(('nan_target', proprio_all[0:1], bad))
    bad = target_all[0:1].copy()
    bad[0, 2] = 1e6
    invalid_cases.append(('far_target', proprio_all[0:1], bad))
    bad = proprio_all[0:1].copy()
    bad[0, 0] = np.inf
    invalid_cases.append(('inf_proprio', bad, target_all[0:1]))
    rejected = 0
    for _name, pr, tg in invalid_cases:
        try:
            policy.infer(pr.astype(np.float32), tg.astype(np.float32))
        except ValueError:
            rejected += 1
    invalid_gate_passed = rejected == len(invalid_cases)

    for i in range(32):
        policy.infer(proprio_all[i % len(proprio_all)][None, :].astype(np.float32),
                     target_all[i % len(target_all)][None, :].astype(np.float32))

    max_abs_diff = 0.0
    actions = []
    latencies = []
    for i in range(len(proprio_all)):
        pr = proprio_all[i:i + 1].astype(np.float32)
        tg = target_all[i:i + 1].astype(np.float32)
        start = time.perf_counter()
        action = policy.infer(pr, tg)
        latencies.append((time.perf_counter() - start) * 1000.0)
        actions.append(action[0])
        max_abs_diff = max(max_abs_diff, float(np.max(np.abs(action[0] - golden_all[i]))))
    parity_passed = max_abs_diff < PARITY_TOL

    safety = safety_report(np.asarray(actions, dtype=np.float64))

    measured = []
    for i in range(int(ticks)):
        idx = i % len(proprio_all)
        start = time.perf_counter()
        action = policy.infer(proprio_all[idx:idx + 1].astype(np.float32),
                              target_all[idx:idx + 1].astype(np.float32))
        measured.append((time.perf_counter() - start) * 1000.0)
        safety_check = safety_report(np.asarray(action, dtype=np.float64))
        if (safety_check['joint_limit_violations'] or safety_check['pwm_limit_violations']
                or safety_check['wrist_roll_id4_nonzero']):
            raise AssertionError(f'unsafe output during latency loop: {safety_check}')
    latency = stats(measured)
    latency_passed = latency['max_ms'] < MAX_LATENCY_MS

    report = {
        'schema': 'c26-s2-ff-target-4dof-verify-v1',
        'task_id': 'C26-ARM-4DOF-GRASP-20261208',
        'machine': platform.machine(),
        'platform': platform.platform(),
        'python': platform.python_version(),
        'ort_version': ort.__version__,
        'threads': int(threads),
        'provider': policy.session.get_providers(),
        'hardware_interface': 'none (offline ONNX Runtime inference only)',
        'artifact_digests_verified': len(digests),
        'artifact_digests': digests,
        'parity': {
            'samples': int(len(golden_all)),
            'max_abs_diff': max_abs_diff,
            'tolerance': PARITY_TOL,
            'passed': bool(parity_passed),
        },
        'safety': {**safety, 'passed': bool(
            safety['joint_limit_violations'] == 0 and safety['pwm_limit_violations'] == 0
            and safety['wrist_roll_id4_nonzero'] == 0)},
        'invalid_input_gate': {'cases': len(invalid_cases), 'rejected': rejected,
                               'passed': bool(invalid_gate_passed)},
        'single_sample_latency': {**latency, 'limit_ms': MAX_LATENCY_MS,
                                  'passed': bool(latency_passed)},
    }
    report['passed'] = bool(parity_passed and invalid_gate_passed
                            and report['safety']['passed'] and latency_passed)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--ticks', type=int, default=288)
    parser.add_argument('--json', type=Path, default=None)
    args = parser.parse_args(argv)
    if args.threads < 1 or args.ticks < 1:
        parser.error('threads and ticks must be >= 1')
    report = verify(args.threads, args.ticks)
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.json is not None:
        args.json.write_text(text, encoding='utf-8')
    print(text)
    return 0 if report['passed'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
'''


def build_parity(model, m=96, seed=20261211):
    """Fixed parity vectors: clean desk targets + randomised observations + edge cases."""
    rng = np.random.default_rng(seed)
    targets = env.sample_targets(m - 8, rng, include_canonical=True)
    edge = np.array([
        [150.0, -80.0, -75.0], [240.0, 80.0, -75.0], [150.0, 80.0, 40.0],
        [240.0, -80.0, 40.0], [195.0, 0.0, -64.4], [207.69, 8.3, -29.4],
        [240.0, 0.0, 40.0], [150.0, 0.0, -75.0],
    ])
    targets = np.concatenate([targets, edge], axis=0)
    n = len(targets)
    obs = targets.copy()
    noise_mask = rng.random(n) < 0.5
    obs[noise_mask] += rng.uniform(-env.TARGET_OBS_NOISE_MM, env.TARGET_OBS_NOISE_MM,
                                   size=(noise_mask.sum(), 3))
    proprio = env.sample_proprio(obs, rng)
    proprio[:, :5] += np.where(noise_mask[:, None],
                               np.radians(rng.uniform(-env.BACKLASH_DEG, env.BACKLASH_DEG,
                                                      size=(n, 5))), 0.0)
    proprio[:, 4] = 0.0
    stage = env.stage_from_z(obs[:, 2])
    target = np.stack([obs[:, 0], obs[:, 1], obs[:, 2], stage, np.zeros(n)], axis=-1)
    with torch.no_grad():
        golden = model(torch.as_tensor(proprio, dtype=torch.float32),
                       torch.as_tensor(target, dtype=torch.float32)).numpy().astype(np.float32)
    return {
        'proprio': proprio.astype(np.float32),
        'target': target.astype(np.float32),
        'golden': golden,
        'seed': np.array(seed, dtype=np.int64),
        'noise_mask': noise_mask.astype(np.int8),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--opset', type=int, default=17)
    parser.add_argument('--parity-samples', type=int, default=96)
    parser.add_argument('--parity-seed', type=int, default=20261211)
    parser.add_argument('--eval-script', default=str(WORKTREE / 'c26_isaac' / 'scripts'
                                                     / 'eval_4dof_grasp_policy.py'))
    args = parser.parse_args(argv)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = {'schema': env.MODEL_SCHEMA + ':export-report',
              'task_id': 'C26-ARM-4DOF-GRASP-20261208',
              'generated_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}

    ckpt_path = Path(args.checkpoint)
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    if ckpt.get('schema') != env.MODEL_SCHEMA:
        raise SystemExit(f'unexpected checkpoint schema: {ckpt.get("schema")!r}')
    model = env.Grasp4DofActor()
    model.load_state_dict(ckpt['state_dict'], strict=True)
    model.eval()
    report['checkpoint'] = str(ckpt_path)
    report['checkpoint_sha256'] = env.artifact_sha256(ckpt_path)
    report['checkpoint_metrics'] = ckpt.get('metrics')
    report['parameters'] = env.count_parameters(model)
    report['io_contract'] = env.io_contract()

    onnx_path = out / 's2_ff_target_4dof.onnx'
    dummy_proprio = torch.zeros(1, 10, dtype=torch.float32)
    dummy_target = torch.zeros(1, 5, dtype=torch.float32)
    with torch.no_grad():
        torch.onnx.export(
            model, (dummy_proprio, dummy_target), str(onnx_path),
            input_names=list(env.Grasp4DofActor.INPUT_NAMES),
            output_names=list(env.Grasp4DofActor.OUTPUT_NAMES),
            opset_version=int(args.opset), do_constant_folding=True, dynamo=False)
    import onnx
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)
    report['onnx'] = {
        'path': str(onnx_path),
        'bytes': onnx_path.stat().st_size,
        'sha256': env.artifact_sha256(onnx_path),
        'opset': int(args.opset),
        'ir_version': int(onnx_model.ir_version),
        'inputs': [{'name': i.name, 'shape': [d.dim_value for d in i.type.tensor_type.shape.dim]}
                   for i in onnx_model.graph.input],
        'outputs': [{'name': o.name, 'shape': [d.dim_value for d in o.type.tensor_type.shape.dim]}
                    for o in onnx_model.graph.output],
    }

    # --- PyTorch <-> ONNX Runtime parity on a fixed local set ---
    parity = build_parity(model, m=args.parity_samples, seed=args.parity_seed)
    np.savez_compressed(out / 'parity.npz', **parity)
    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
    diffs = []
    for i in range(len(parity['golden'])):
        got, = sess.run(['target_joints'], {
            'proprio': parity['proprio'][i:i + 1],
            'target': parity['target'][i:i + 1]})
        diffs.append(float(np.max(np.abs(got[0] - parity['golden'][i]))))
    max_diff = float(np.max(diffs))
    id4_ok = bool(np.all(parity['golden'][:, 4] == 0.0))
    deg = np.degrees(parity['golden'][:, :4])
    limit_ok = bool(np.abs(deg).max() < env.JOINT_LIMIT_DEG)
    report['parity'] = {
        'samples': int(len(diffs)),
        'seed': args.parity_seed,
        'max_abs_diff': max_diff,
        'tolerance': 1e-5,
        'torch_vs_onnx_passed': bool(max_diff < 1e-5),
        'golden_id4_exactly_zero': id4_ok,
        'golden_active_within_pwm_limit': limit_ok,
        'max_abs_active_deg': round(float(np.abs(deg).max()), 6),
    }
    if not (report['parity']['torch_vs_onnx_passed'] and id4_ok and limit_ok):
        raise SystemExit(f'export parity/safety failed: {report["parity"]}')

    (out / 'verify.py').write_text(VERIFY_TEMPLATE, encoding='utf-8')
    model_card = {
        'schema': env.MODEL_SCHEMA,
        'task_id': 'C26-ARM-4DOF-GRASP-20261208',
        'name': 's2_ff_target_4dof',
        'purpose': ('Absolute 4-DOF joint-target policy for the C26 Eye-in-Hand grasp '
                    'bridge; wrist_roll (ID 4) is hardware-disabled and pinned to exactly 0.0.'),
        'io_contract': env.io_contract(),
        'joint_limit_deg': env.JOINT_LIMIT_DEG,
        'servo_mapping': {
            'zero_pwm': env.SERVO_ZERO_PWM,
            'us_per_deg': env.SERVO_US_PER_DEG,
            'signs': list(env.SERVO_SIGNS),
            'pwm_min': env.PWM_MIN,
            'pwm_max': env.PWM_MAX,
            'disabled_channel': 4,
        },
        'target_workspace_mm': env.TARGET_BOX_MM,
        'desk_z_mm': env.DESK_Z_MM,
        'cube_grasp_z_mm': env.CUBE_GRASP_Z_MM,
        'domain_randomisation': {'servo_backlash_deg': env.BACKLASH_DEG,
                                 'target_observation_noise_mm': env.TARGET_OBS_NOISE_MM},
        'expert': ('calibration.arm_hand_eye_tool.EyeInHandKinematics.solve_4axis_ik_pwms '
                   '(verified 4-axis analytic IK) + smooth nearest-exact-solution projection'),
        'training': ckpt.get('metrics'),
        'provenance': env.calibration_provenance(),
        'limitations': [
            'Hardware qualification is NOT claimed by this artifact; only offline parity/'
            'kinematic metrics were verified.',
            'No camera image input: the policy consumes the already-localized base-frame '
            'target from the Eye-in-Hand bridge (search640/grasp320 localization unchanged).',
            'Servo backlash is modelled as +-1.0 deg proprio/observation uncertainty; a '
            'static +-1 deg execution offset is a field-calibration item.',
            'The prior image-conditioned 5-DOF s2_ff_target.onnx is not resumed: its native '
            'simulation archives are required for a valid fine-tune and it has no ID 4 freeze.',
        ],
        'hardware_qualified': False,
    }
    (out / 'model-card.json').write_text(
        json.dumps(model_card, indent=2, ensure_ascii=False), encoding='utf-8')

    # Copy the 100-target evaluation script into the delivery directory as a deliverable.
    eval_src = Path(args.eval_script)
    if eval_src.is_file():
        shutil.copyfile(eval_src, out / 'eval_100_targets.py')
        report['eval_script'] = {'path': str(out / 'eval_100_targets.py'),
                                 'sha256': env.artifact_sha256(out / 'eval_100_targets.py')}
    else:
        report['eval_script'] = {'path': None, 'warning': 'eval script not found'}

    artifacts = ['s2_ff_target_4dof.onnx', 'parity.npz', 'verify.py', 'model-card.json']
    if (out / 'eval_100_targets.py').is_file():
        artifacts.append('eval_100_targets.py')
    manifest = {name: env.artifact_sha256(out / name) for name in artifacts}
    (out / 'SHA256SUMS.json').write_text(
        json.dumps(manifest, indent=2), encoding='utf-8')
    report['artifacts'] = manifest
    report['passed'] = bool(report['parity']['torch_vs_onnx_passed'])
    (out / 'export-report.json').write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report['passed'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
