"""C26 4-DOF v3 (ID 4 wrist_roll frozen) grasp policy ONNX parity/latency/safety check.

Fully offline and read-only: no camera, serial port, servo or actuator interface is
imported or touched.  Runs on the Raspberry Pi ARM64 (ONNX Runtime CPU) and on the
Windows build machine with the SAME expectations.

Checks:
  1. Re-computes every SHA-256 digest listed in SHA256SUMS.json.
  2. Enforces the exported v3 ONNX tensor contract (names / shapes / dtypes):
     proprio (1,10) float, target (1,7) float -> target_joints (1,5) float.
  3. Rejects invalid inputs BEFORE inference: NaN/Inf, target XYZ outside the verified
     base-frame envelope in METRES, axial tip offset or physical X bias outside their
     envelopes, and stage flags that are not exactly 0 or 1.
  4. Reproduces the parity.npz PyTorch golden outputs with max |diff| < PARITY_TOL (1e-4)
     and re-derives every target column from the stored (xyz_mm, axial_mm, bias_mm) truth.
  5. Safety: the output wrist_roll (index 4) is exactly 0.0, the four active joints stay
     within the verified +-81.0044559 deg PWM limit, and the PWM ticks computed from
     1500 + sign * deg * 7.407 stay in [900, 2100].
  6. Single-sample inference latency: max < 5 ms over --ticks measurements.

Usage:
    python -B verify.py --json verify.json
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
ONNX_NAME = 's2_ff_target_4dof_v3.onnx'
INPUTS = {
    'proprio': ((1, 10), np.dtype('float32'), 'tensor(float)'),
    'target': ((1, 7), np.dtype('float32'), 'tensor(float)'),
}
OUTPUTS = {'target_joints': ((1, 5), np.dtype('float32'), 'tensor(float)')}
REQUIRED_ARTIFACTS = [ONNX_NAME, 'parity.npz', 'verify.py', 'model-card.json']

# Verified base-frame workspace envelope, METRES (the unit of the v3 target input).
X_ENVELOPE_M = (0.10, 0.32)
Y_ENVELOPE_M = (-0.16, 0.16)
Z_ENVELOPE_M = (-0.14, 0.12)
TIP_OFFSET_ENVELOPE_M = (-0.030, 0.015)
TIP_X_BIAS_ENVELOPE_M = (-0.010, 0.040)
# Stage encoding thresholds (mm): grasp | pregrasp | approach, see c26_4dof_grasp_env_v3.
GRASP_MAX_Z_MM = -55.0
HOVER_MAX_Z_MM = -15.0


def stage_flags_from_z(z_mm):
    """Return ``[is_pregrasp, is_grasp]`` for the v3 target tensor."""
    z = np.asarray(z_mm, dtype=np.float64)
    is_grasp = (z <= GRASP_MAX_Z_MM).astype(np.float64)
    is_pregrasp = ((z > GRASP_MAX_Z_MM) & (z <= HOVER_MAX_Z_MM)).astype(np.float64)
    return np.stack([is_pregrasp, is_grasp], axis=-1)


def validate_inputs(proprio, target):
    """Reject anything the exported policy was not verified for.  Raises ValueError."""
    for name, value in (('proprio', proprio), ('target', target)):
        shape, dtype, _ = INPUTS[name]
        if not isinstance(value, np.ndarray):
            raise ValueError('invalid ' + name + ': not a numpy array')
        if tuple(value.shape) != shape:
            raise ValueError('invalid ' + name + ' shape ' + str(tuple(value.shape)))
        if value.dtype != dtype:
            raise ValueError('invalid ' + name + ' dtype ' + str(value.dtype))
        if not np.isfinite(value).all():
            raise ValueError('invalid ' + name + ': NaN or Inf')
    x, y, z = float(target[0, 0]), float(target[0, 1]), float(target[0, 2])
    if not X_ENVELOPE_M[0] <= x <= X_ENVELOPE_M[1]:
        raise ValueError('target x outside the verified workspace envelope (metres)')
    if not Y_ENVELOPE_M[0] <= y <= Y_ENVELOPE_M[1]:
        raise ValueError('target y outside the verified workspace envelope (metres)')
    if not Z_ENVELOPE_M[0] <= z <= Z_ENVELOPE_M[1]:
        raise ValueError('target z outside the verified workspace envelope (metres)')
    off = float(target[0, 5])
    if not TIP_OFFSET_ENVELOPE_M[0] <= off <= TIP_OFFSET_ENVELOPE_M[1]:
        raise ValueError('tip axial offset outside the verified envelope (metres)')
    bias = float(target[0, 6])
    if not TIP_X_BIAS_ENVELOPE_M[0] <= bias <= TIP_X_BIAS_ENVELOPE_M[1]:
        raise ValueError('tip_x_bias outside the verified envelope (metres)')
    for col in (3, 4):
        flag = float(target[0, col])
        if flag not in (0.0, 1.0):
            raise ValueError('stage flag ' + str(col) + ' must be exactly 0 or 1')
    return True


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
            raise ValueError('ONNX input contract mismatch: ' + str(got_in))
        got_out = [(x.name, tuple(x.shape), x.type) for x in self.session.get_outputs()]
        want_out = [(name, spec[0], spec[2]) for name, spec in OUTPUTS.items()]
        if got_out != want_out:
            raise ValueError('ONNX output contract mismatch: ' + str(got_out))

    def infer(self, proprio, target):
        validate_inputs(proprio, target)
        action, = self.session.run(list(OUTPUTS), {'proprio': proprio, 'target': target})
        if tuple(action.shape) != (1, 5) or action.dtype != np.float32:
            raise ValueError('invalid policy output shape/dtype')
        if not np.isfinite(action).all():
            raise ValueError('invalid policy output: NaN or Inf')
        return action


def stats(values):
    v = np.asarray(values, dtype=np.float64)
    return {'n': int(len(v)), 'p50_ms': float(np.median(v)),
            'p95_ms': float(np.percentile(v, 95)), 'max_ms': float(np.max(v))}


def safety_report(actions):
    act = np.asarray(actions, dtype=np.float64)
    if act.ndim == 1:
        act = act[None, :]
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


def input_consistency(target, xyz_mm, offsets_mm, biases_mm):
    """The stored metre target must be reproducible from the stored mm ground truth."""
    xyz = np.asarray(xyz_mm, dtype=np.float64)
    off = np.asarray(offsets_mm, dtype=np.float64).reshape(-1)
    bias = np.asarray(biases_mm, dtype=np.float64).reshape(-1)
    flags = stage_flags_from_z(xyz[:, 2])
    rebuilt = np.stack([xyz[:, 0] / 1000.0, xyz[:, 1] / 1000.0, xyz[:, 2] / 1000.0,
                        flags[:, 0], flags[:, 1], off / 1000.0, bias / 1000.0],
                       axis=-1).astype(np.float32)
    max_abs = float(np.max(np.abs(rebuilt - target)))
    return {'samples': int(len(xyz)), 'max_abs_diff': max_abs,
            'tolerance': 1e-5, 'passed': bool(max_abs < 1e-5)}


def verify(threads, ticks):
    manifest = json.loads((ROOT / 'SHA256SUMS.json').read_text(encoding='utf-8'))
    missing = [name for name in REQUIRED_ARTIFACTS if name not in manifest]
    if missing:
        raise ValueError('SHA256SUMS.json is missing artifacts: ' + str(missing))
    digests = {}
    for name, digest in manifest.items():
        path = ROOT / name
        if not path.is_file():
            raise ValueError('artifact listed but absent: ' + name)
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != digest:
            raise ValueError('artifact digest mismatch: ' + name)
        digests[name] = actual

    data = np.load(ROOT / 'parity.npz', allow_pickle=False)
    proprio_all = data['proprio']
    target_all = data['target']
    golden_all = data['golden']
    xyz_mm_all = data['target_xyz_mm']
    offsets_mm_all = data['tip_offsets_mm']
    biases_mm_all = data['tip_x_biases_mm']
    seed = int(data['seed'])
    n_samples = int(len(golden_all))
    if proprio_all.shape != (n_samples, 10) or target_all.shape != (n_samples, 7)             or golden_all.shape != (n_samples, 5):
        raise ValueError('parity.npz array contract mismatch')
    if xyz_mm_all.shape != (n_samples, 3) or offsets_mm_all.shape != (n_samples, 1)             or biases_mm_all.shape != (n_samples, 1):
        raise ValueError('parity.npz ground-truth array contract mismatch')

    policy = Policy(ROOT / ONNX_NAME, threads)
    onnx_contract = {
        'inputs': [{'name': x.name, 'shape': list(x.shape), 'type': x.type}
                   for x in policy.session.get_inputs()],
        'outputs': [{'name': x.name, 'shape': list(x.shape), 'type': x.type}
                    for x in policy.session.get_outputs()],
        'expected_inputs': {name: {'shape': list(spec[0]), 'type': spec[2]}
                            for name, spec in INPUTS.items()},
        'expected_outputs': {name: {'shape': list(spec[0]), 'type': spec[2]}
                             for name, spec in OUTPUTS.items()},
        'passed': True,
    }

    # Invalid-input gate: every malformed vector must be rejected before inference.
    base_p = proprio_all[0:1].astype(np.float32)
    base_t = target_all[0:1].astype(np.float32)
    cases = []
    bad = base_t.copy()
    bad[0, 0] = np.nan
    cases.append(('nan_target', base_p, bad))
    bad = base_t.copy()
    bad[0, 2] = 1e6
    cases.append(('far_target', base_p, bad))
    bad = base_t.copy()
    bad[0, 0] = 0.9
    cases.append(('target_x_below_envelope', base_p, bad))
    bad = base_t.copy()
    bad[0, 5] = -0.05
    cases.append(('tip_offset_out_of_envelope', base_p, bad))
    bad = base_t.copy()
    bad[0, 6] = 0.06
    cases.append(('tip_x_bias_out_of_envelope', base_p, bad))
    bad = base_t.copy()
    bad[0, 3] = 2.0
    cases.append(('stage_flag_not_binary', base_p, bad))
    bad = base_p.copy()
    bad[0, 0] = np.inf
    cases.append(('inf_proprio', bad, base_t))
    bad = base_p.copy()
    bad[0, 9] = np.nan
    cases.append(('nan_proprio', bad, base_t))
    rejected = 0
    rejected_names = []
    for name, pr, tg in cases:
        try:
            policy.infer(pr, tg)
        except ValueError:
            rejected += 1
            rejected_names.append(name)
    invalid_gate_passed = bool(rejected == len(cases))

    # Warm-up (thread pool + allocator) before timing anything.
    for i in range(32):
        policy.infer(proprio_all[i % n_samples][None, :].astype(np.float32),
                     target_all[i % n_samples][None, :].astype(np.float32))

    max_abs_diff = 0.0
    actions = []
    for i in range(n_samples):
        action = policy.infer(proprio_all[i:i + 1].astype(np.float32),
                              target_all[i:i + 1].astype(np.float32))
        actions.append(action[0].astype(np.float64))
        max_abs_diff = max(max_abs_diff,
                           float(np.max(np.abs(action[0] - golden_all[i]))))
    parity_passed = bool(max_abs_diff < PARITY_TOL)

    safety = safety_report(np.asarray(actions, dtype=np.float64))
    safety['passed'] = bool(safety['id4_exactly_zero']
                            and safety['joint_limit_violations'] == 0
                            and safety['pwm_limit_violations'] == 0)

    consistency = input_consistency(target_all, xyz_mm_all, offsets_mm_all, biases_mm_all)

    measured = []
    for i in range(int(ticks)):
        idx = i % n_samples
        start = time.perf_counter()
        action = policy.infer(proprio_all[idx:idx + 1].astype(np.float32),
                              target_all[idx:idx + 1].astype(np.float32))
        measured.append((time.perf_counter() - start) * 1000.0)
        safety_check = safety_report(action)
        if (safety_check['joint_limit_violations'] or safety_check['pwm_limit_violations']
                or safety_check['wrist_roll_id4_nonzero']):
            raise AssertionError('unsafe output during latency loop: ' + str(safety_check))
    latency = stats(measured)
    latency_passed = bool(latency['max_ms'] < MAX_LATENCY_MS)

    report = {
        'schema': 'c26-s2-ff-target-4dof-v3-verify',
        'task_id': 'C26-OPT2-POLICY-V3-CALIB-20261218',
        'machine': platform.machine(),
        'platform': platform.platform(),
        'python': platform.python_version(),
        'ort_version': ort.__version__,
        'threads': int(threads),
        'provider': policy.session.get_providers(),
        'hardware_interface': 'none (offline ONNX Runtime inference only)',
        'artifact_digests_verified': len(digests),
        'artifact_digests': digests,
        'onnx_contract': onnx_contract,
        'parity': {
            'samples': n_samples,
            'seed': seed,
            'max_abs_diff': max_abs_diff,
            'tolerance': PARITY_TOL,
            'passed': parity_passed,
        },
        'parity_input_consistency': consistency,
        'safety': safety,
        'invalid_input_gate': {'cases': len(cases), 'rejected': rejected,
                               'rejected_names': rejected_names,
                               'passed': invalid_gate_passed},
        'single_sample_latency': {**latency, 'limit_ms': MAX_LATENCY_MS,
                                  'passed': latency_passed},
    }
    report['passed'] = bool(parity_passed and consistency['passed']
                            and invalid_gate_passed and safety['passed'] and latency_passed)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--ticks', type=int, default=288)
    parser.add_argument('--json', type=Path, default=None)
    args = parser.parse_args(argv)
    if args.threads < 1 or args.ticks < 1:
        parser.error('threads and ticks must be >= 1')
    try:
        report = verify(args.threads, args.ticks)
    except Exception as exc:  # noqa: BLE001 - a hard failure is a clean exit code 2
        report = {
            'schema': 'c26-s2-ff-target-4dof-v3-verify',
            'task_id': 'C26-OPT2-POLICY-V3-CALIB-20261218',
            'machine': platform.machine(),
            'platform': platform.platform(),
            'python': platform.python_version(),
            'ort_version': ort.__version__,
            'threads': int(args.threads),
            'error': type(exc).__name__ + ': ' + str(exc),
            'passed': False,
        }
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.json is not None:
        args.json.write_text(text, encoding='utf-8')
    print(text)
    return 0 if report['passed'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
