"""C26 4-DOF (ID 4 wrist_roll frozen) grasp policy ONNX parity/latency/safety check.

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
