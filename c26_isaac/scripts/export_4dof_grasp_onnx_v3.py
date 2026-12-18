"""Export the trained C26 4-DOF grasp feed-forward target policy (v3) to ONNX + parity.npz.

v3 contract (frozen in ``c26_4dof_grasp_env_v3.py``): the policy consumes a 10-wide measured
proprioception vector plus a 7-wide base-frame target
``[x_m, y_m, z_m, is_pregrasp, is_grasp, tip_axial_offset_m, tip_x_bias_m]`` (metres) and
emits 5 absolute joint targets (rad) whose index 4 (wrist_roll / servo ID 4) is an exact
``0.0``.  The v3 field truth adds a real physical gripper forward-curl / base-frame X bias
(span [-0.01, +0.04] m; official gate levels 0 / +25 / +35 mm, where a positive bias
advances the nominal FK command by +bias along base +X so the physical fingertip lands on
the target with zero manual UI ΔX compensation).

Artifacts written into the delivery directory (all self-contained for the Pi):
  * ``s2_ff_target_4dof_v3.onnx``  fixed-batch ONNX (opset 17)
  * ``parity.npz``                >= 128 fixed inputs + PyTorch golden outputs for ARM64 parity
  * ``verify.py``                 self-contained ARM64 ONNX Runtime parity/latency/safety check
  * ``model-card.json``           IO contract, training metrics, provenance, limitations
  * ``eval_100_targets.py``       copy of the v3 100-target evaluation script (when present)
  * ``SHA256SUMS.json``           digests for every artifact above (verify.py re-computes them)
  * ``export-report.json``        every export check and the overall ``passed`` flag

Usage:
    python -B c26_isaac/scripts/export_4dof_grasp_onnx_v3.py \
        --checkpoint <delivery>/checkpoints/best.pt \
        --out-dir    <delivery>
"""
from __future__ import annotations

import argparse
import json
import re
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

import c26_4dof_grasp_env_v3 as env  # noqa: E402

TASK_ID = 'C26-OPT2-POLICY-V3-CALIB-20261218'
ONNX_NAME_DEFAULT = 's2_ff_target_4dof_v3.onnx'
PARITY_SEED_DEFAULT = 20261218
MIN_PARITY_SAMPLES = 128
PARITY_TOL = 1e-4              # exported Torch-vs-ONNX-Runtime tolerance (both sides float32)

# Fixed v3 target input contract asserted on the exported graph.
EXPECTED_ONNX_INPUTS = [
    {'name': 'proprio', 'shape': [1, env.Grasp4DofActor.PROPRIO_DIM], 'dtype': 'float'},
    {'name': 'target', 'shape': [1, env.Grasp4DofActor.TARGET_DIM], 'dtype': 'float'},
]
EXPECTED_ONNX_OUTPUTS = [
    {'name': 'target_joints', 'shape': [1, env.Grasp4DofActor.ACTION_DIM], 'dtype': 'float'},
]

# Hard-coded in the emitted verify.py too: the exporter refuses to ship parity vectors that
# the delivered verifier would reject as invalid input.
ENVELOPE_X_M = (0.10, 0.32)
ENVELOPE_Y_M = (-0.16, 0.16)
ENVELOPE_Z_M = (-0.14, 0.12)
TIP_OFFSET_ENVELOPE_M = (-0.030, 0.015)
TIP_X_BIAS_ENVELOPE_M = (-0.010, 0.040)

# Derived stage heights used by the parity probe grid.
HOVER_Z_MM = round(env.DESK_Z_MM + env.DEFAULT_HOVER_MM, 6)  # -29.4 mm supervised hover
APPROACH_Z_MM = 20.0                                       # above the hover band -> approach
PARITY_PROBE_XY_MM = ((195.0, 0.0), (220.0, 60.0), (165.0, -55.0))
STAGE_THRESHOLD_GUARD_MM = 0.5   # keep every parity row clear of a stage-flag boundary


VERIFY_TEMPLATE = '''"""C26 4-DOF v3 (ID 4 wrist_roll frozen) grasp policy ONNX parity/latency/safety check.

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
ONNX_NAME = '__ONNX_NAME__'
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
    if proprio_all.shape != (n_samples, 10) or target_all.shape != (n_samples, 7) \
            or golden_all.shape != (n_samples, 5):
        raise ValueError('parity.npz array contract mismatch')
    if xyz_mm_all.shape != (n_samples, 3) or offsets_mm_all.shape != (n_samples, 1) \
            or biases_mm_all.shape != (n_samples, 1):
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
'''


def _write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')


def _graph_signature(onnx_model):
    """Name / shape / dtype triple for every graph input and output, in graph order."""

    def spec(tensor):
        tt = tensor.type.tensor_type
        return {
            'name': tensor.name,
            'shape': [int(d.dim_value) for d in tt.shape.dim],
            'dtype': onnx_dtype_name(tt.elem_type),
        }

    return {'inputs': [spec(i) for i in onnx_model.graph.input],
            'outputs': [spec(o) for o in onnx_model.graph.output]}


def onnx_dtype_name(elem_type):
    """TensorProto element type -> lowercase ONNX name ('float', 'int64', ...)."""
    import onnx

    return onnx.TensorProto.DataType.Name(int(elem_type)).lower()


def parity_edge_xyz_mm():
    """Fixed workspace box corners/edges + the canonical grasp/hover/approach heights."""
    x_lo, x_hi = env.TARGET_BOX_MM['x']
    y_lo, y_hi = env.TARGET_BOX_MM['y']
    z_lo, z_hi = env.TARGET_BOX_MM['z']
    return np.array([
        # 8 corners of the verified training/eval box.
        [x_lo, y_lo, z_lo], [x_hi, y_hi, z_lo], [x_lo, y_hi, z_hi], [x_hi, y_lo, z_hi],
        [x_lo, y_hi, z_lo], [x_hi, y_lo, z_lo], [x_lo, y_lo, z_hi], [x_hi, y_hi, z_hi],
        # box centre, 30 mm cube grasp centre, +50 mm supervised hover, approach height.
        [195.0, 0.0, 0.5 * (z_lo + z_hi)], [195.0, 0.0, env.CUBE_GRASP_Z_MM],
        [195.0, 0.0, HOVER_Z_MM], [195.0, 0.0, APPROACH_Z_MM],
        # face / edge midpoints carried over from the v1/v2 parity sets.
        [x_lo, 0.0, z_lo], [x_hi, 0.0, z_hi], [207.69, 8.3, env.CUBE_GRASP_Z_MM],
        [160.0, -62.0, 12.0],
    ], dtype=np.float64)


def build_parity(model, m=MIN_PARITY_SAMPLES, seed=PARITY_SEED_DEFAULT):
    """Fixed parity vectors: box corners/edges, 3 official X-bias levels, 3 stage heights,
    3 axial tip offsets, plus randomised domain-randomised observations.  Deterministic."""
    m = max(int(m), MIN_PARITY_SAMPLES)
    rng = np.random.default_rng(int(seed))

    xyz_parts = [parity_edge_xyz_mm()]
    off_parts = [np.zeros(len(xyz_parts[0]), dtype=np.float64)]
    bias_parts = [np.zeros(len(xyz_parts[0]), dtype=np.float64)]
    # Official X-bias levels x every stage height on the probe grid (axial offset 0).
    for z_mm in (env.CUBE_GRASP_Z_MM, HOVER_Z_MM, APPROACH_Z_MM):
        for x_mm, y_mm in PARITY_PROBE_XY_MM:
            for bias_mm in env.TIP_X_BIAS_EVAL_MM:
                xyz_parts.append(np.array([[x_mm, y_mm, z_mm]], dtype=np.float64))
                off_parts.append(np.array([0.0], dtype=np.float64))
                bias_parts.append(np.array([float(bias_mm)], dtype=np.float64))
            # Official axial tip offsets at the real bench bias (+25 mm).
            for off_mm in env.TIP_OFFSET_EVAL_MM[1:]:
                xyz_parts.append(np.array([[x_mm, y_mm, z_mm]], dtype=np.float64))
                off_parts.append(np.array([float(off_mm)], dtype=np.float64))
                bias_parts.append(np.array([25.0], dtype=np.float64))
    fixed_xyz = np.concatenate(xyz_parts, axis=0)
    fixed_off = np.concatenate(off_parts, axis=0)
    fixed_bias = np.concatenate(bias_parts, axis=0)
    n_fixed = int(len(fixed_xyz))
    if n_fixed > m:
        fixed_xyz, fixed_off, fixed_bias = fixed_xyz[:m], fixed_off[:m], fixed_bias[:m]
        n_fixed = m
    rest = m - n_fixed
    if rest > 0:
        fixed_xyz = np.concatenate(
            [fixed_xyz, env.sample_targets(rest, rng, include_canonical=True)], axis=0)
        fixed_off = np.concatenate([fixed_off, env.sample_tip_offsets(rest, rng)], axis=0)
        fixed_bias = np.concatenate(
            [fixed_bias, env.sample_tip_x_biases(rest, rng)], axis=0)
    n = len(fixed_xyz)

    # Deterministic half of the rows carries the v3 domain randomisation.
    obs_xyz = fixed_xyz.copy()
    obs_off = fixed_off.copy()
    obs_bias = fixed_bias.copy()
    noise_mask = np.zeros(n, dtype=bool)
    noise_mask[1::2] = True
    n_noise = int(noise_mask.sum())
    if n_noise:
        obs_xyz[noise_mask] += rng.uniform(-env.TARGET_OBS_NOISE_MM, env.TARGET_OBS_NOISE_MM,
                                           size=(n_noise, 3))
    # Keep every row clear of a stage-flag threshold so [is_pregrasp, is_grasp] is unambiguous.
    for threshold in (env.STAGE_GRASP_MAX_Z_MM, env.STAGE_HOVER_MAX_Z_MM):
        near = np.abs(obs_xyz[:, 2] - threshold) < STAGE_THRESHOLD_GUARD_MM
        if near.any():
            obs_xyz[near, 2] += np.where(obs_xyz[near, 2] > threshold,
                                         STAGE_THRESHOLD_GUARD_MM, -STAGE_THRESHOLD_GUARD_MM)

    proprio = env.sample_proprio(obs_xyz, obs_off, rng, tip_x_biases_mm=obs_bias)
    if n_noise:
        proprio[:, :5] += np.where(
            noise_mask[:, None],
            np.radians(rng.uniform(-env.BACKLASH_DEG, env.BACKLASH_DEG, size=(n, 5))), 0.0)
    proprio[:, 4] = 0.0
    target = env.make_target_input(obs_xyz, obs_off, obs_bias)

    expect_flags = env.stage_flags_from_z(obs_xyz[:, 2])
    if not np.array_equal(target[:, 3:5], expect_flags):
        raise SystemExit('parity stage flags disagree with env.stage_flags_from_z')

    with torch.no_grad():
        golden = model(torch.as_tensor(proprio, dtype=torch.float32),
                       torch.as_tensor(target, dtype=torch.float32)).numpy().astype(np.float32)

    payload = {
        'proprio': proprio.astype(np.float32),
        'target': target.astype(np.float32),
        'golden': golden,
        'target_xyz_mm': obs_xyz.astype(np.float32),
        'tip_offsets_mm': obs_off.reshape(-1, 1).astype(np.float32),
        'tip_x_biases_mm': obs_bias.reshape(-1, 1).astype(np.float32),
        'seed': np.array(int(seed), dtype=np.int64),
    }
    tgt32 = payload['target']
    envelope_ok = bool(
        np.all((tgt32[:, 0] >= ENVELOPE_X_M[0]) & (tgt32[:, 0] <= ENVELOPE_X_M[1]))
        and np.all((tgt32[:, 1] >= ENVELOPE_Y_M[0]) & (tgt32[:, 1] <= ENVELOPE_Y_M[1]))
        and np.all((tgt32[:, 2] >= ENVELOPE_Z_M[0]) & (tgt32[:, 2] <= ENVELOPE_Z_M[1]))
        and np.all((tgt32[:, 5] >= TIP_OFFSET_ENVELOPE_M[0])
                   & (tgt32[:, 5] <= TIP_OFFSET_ENVELOPE_M[1]))
        and np.all((tgt32[:, 6] >= TIP_X_BIAS_ENVELOPE_M[0])
                   & (tgt32[:, 6] <= TIP_X_BIAS_ENVELOPE_M[1]))
        and bool(np.isin(tgt32[:, 3:5], (0.0, 1.0)).all()))
    flags = tgt32[:, 3:5]
    meta = {
        'samples': int(n),
        'seed': int(seed),
        'fixed_rows': n_fixed,
        'randomised_rows': int(rest),
        'noise_rows': n_noise,
        'official_tip_offsets_mm': list(env.TIP_OFFSET_EVAL_MM),
        'official_tip_x_biases_mm': list(env.TIP_X_BIAS_EVAL_MM),
        'stage_height_rows_mm': [env.CUBE_GRASP_Z_MM, HOVER_Z_MM, APPROACH_Z_MM],
        'stage_grasp_rows': int(np.count_nonzero(flags[:, 1] == 1.0)),
        'stage_pregrasp_rows': int(np.count_nonzero(flags[:, 0] == 1.0)),
        'stage_approach_rows': int(np.count_nonzero(flags.sum(axis=1) == 0.0)),
        'tip_offset_mm_min': float(payload['tip_offsets_mm'].min()),
        'tip_offset_mm_max': float(payload['tip_offsets_mm'].max()),
        'tip_x_bias_mm_min': float(payload['tip_x_biases_mm'].min()),
        'tip_x_bias_mm_max': float(payload['tip_x_biases_mm'].max()),
        'input_envelope_ok': envelope_ok,
    }
    if not envelope_ok:
        raise SystemExit(f'parity vectors fall outside the verify.py input envelope: {meta}')
    return payload, meta


def build_model_card(report, ckpt, onnx_name):
    """Metadata card shipped next to the ONNX graph."""
    offset_range = np.asarray(env.TIP_OFFSET_MM_RANGE, dtype=np.float64)
    bias_range = np.asarray(env.TIP_X_BIAS_MM_RANGE, dtype=np.float64)
    return {
        'schema': env.MODEL_SCHEMA,
        'task_id': TASK_ID,
        'name': Path(onnx_name).stem,
        'created_at_utc': report['generated_at_utc'],
        'purpose': ('Absolute 4-DOF joint-target policy for the C26 Eye-in-Hand grasp bridge: '
                    'vertical-first 180 deg preferred tool pitch with open-jaw axial tip '
                    'offset awareness and physical gripper forward-curl / base-X bias '
                    '(zero manual UI ΔX compensation).  wrist_roll / servo ID 4 is '
                    'hardware-disabled and structurally frozen to exactly 0.0.'),
        'io_contract': env.io_contract(),
        'joint_limit_deg': env.JOINT_LIMIT_DEG,
        'servo_mapping': {
            'zero_pwm': env.SERVO_ZERO_PWM,
            'us_per_deg': env.SERVO_US_PER_DEG,
            'signs': list(env.SERVO_SIGNS),
            'pwm_min': env.PWM_MIN,
            'pwm_max': env.PWM_MAX,
            'disabled_channel': env.DISABLED_JOINT_INDEX,
            'pwm_formula': 'pwm = round(1500 + sign * q_deg * 7.407)',
        },
        'target_workspace_mm': env.TARGET_BOX_MM,
        'desk_z_mm': env.DESK_Z_MM,
        'cube_grasp_z_mm': env.CUBE_GRASP_Z_MM,
        'preferred_pitch_deg': env.PREFERRED_PITCH_DEG,
        'tip_axial_offset_mm_range': list(env.TIP_OFFSET_MM_RANGE),
        'tip_x_bias_mm_range': list(env.TIP_X_BIAS_MM_RANGE),
        'tip_x_bias_eval_mm': list(env.TIP_X_BIAS_EVAL_MM),
        'tip_x_bias_m': list(bias_range / 1000.0),
        'tip_x_bias_convention': env.io_contract()['tip_x_bias_convention'],
        'physical_tip_model': (
            'physical_tip = FK_nominal(q) + tip_axial_offset * z_axis(q) '
            '- tip_x_bias * [1, 0, 0] (base frame, mm); equivalently the IK/label target is '
            'effective_target = requested_target + [tip_x_bias, 0, 0]'),
        'l3_eff_mm_range': [round(float(v), 6) for v in env.effective_l3_mm(offset_range)],
        'stage_flags': env.io_contract()['stage_flags'],
        'domain_randomisation': {
            'servo_backlash_deg': env.BACKLASH_DEG,
            'target_observation_noise_mm': env.TARGET_OBS_NOISE_MM,
            'proprio_jitter_deg': env.PROPRIO_JITTER_DEG,
        },
        'expert': ('accepted-API parity expert (env.solve_ik_expert, PWM-for-PWM equal to '
                   'EyeInHandKinematics.solve_4axis_ik_pwms with '
                   'preferred_pitch_deg=180.0 + tip_axial_offset_mm at target+[bias,0,0]) '
                   '+ continuous canonical teacher (env.solve_ik_canonical) + exact '
                   'nearest-solution projection (env.solve_ik_projection).'),
        'training': ckpt.get('metrics'),
        'training_seed': ckpt.get('seed'),
        'model_config': report.get('model_config'),
        'parameters': report.get('parameters'),
        'provenance': env.calibration_provenance(),
        'onnx': dict(report['onnx']),
        'parity': dict(report['parity']),
        'gate': dict(env.GATE),
        'hardware_qualified': False,
        'limitations': [
            'Hardware qualification is NOT claimed by this artifact; only offline ONNX '
            'parity, kinematic and safety limits were verified.',
            'No camera image input: the policy consumes the already-localised base-frame '
            'target from the Eye-in-Hand bridge (search640/grasp320 localisation unchanged).',
            'tip_x_bias convention is the base-frame command-advance convention that '
            'replaces the legacy manual UI delta-X compensation: positive bias advances the '
            'nominal FK command by +bias along base +X; it is NOT a tool-frame rotation.',
            'tip_x_bias_m and tip_axial_offset_m must be supplied by the upstream bridge; '
            'a wrong bias converts directly into equivalent millimetre tip error.',
            'Targets outside the verified workspace / offset / bias envelopes are rejected '
            'by verify.py and the bridge solver before inference.',
            'A static execution offset of about +-1 deg (servo backlash / arm compliance) '
            'remains a field-calibration item and is not compensated by this model.',
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--opset', type=int, default=17)
    parser.add_argument('--parity-samples', type=int, default=MIN_PARITY_SAMPLES)
    parser.add_argument('--parity-seed', type=int, default=PARITY_SEED_DEFAULT)
    parser.add_argument('--eval-script',
                        default=str(SCRIPT_DIR / 'eval_4dof_grasp_policy_v3.py'))
    parser.add_argument('--onnx-name', default=ONNX_NAME_DEFAULT)
    args = parser.parse_args(argv)
    if int(args.opset) < 17:
        parser.error('--opset must be >= 17')
    if int(args.parity_samples) < 1:
        parser.error('--parity-samples must be >= 1')
    onnx_name = str(args.onnx_name)
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*\.onnx', onnx_name):
        parser.error('--onnx-name must be a bare *.onnx file name')

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = {
        'schema': env.MODEL_SCHEMA + ':export-report',
        'task_id': TASK_ID,
        'env_schema': env.ENV_SCHEMA,
        'generated_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'opset': int(args.opset),
        'onnx_name': onnx_name,
    }

    # --- 1. checkpoint -> rebuilt actor ---------------------------------------------------
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.is_file():
        raise SystemExit(f'checkpoint not found: {ckpt_path}')
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    if ckpt.get('schema') != env.MODEL_SCHEMA:
        raise SystemExit(f'unexpected checkpoint schema: {ckpt.get("schema")!r} '
                         f'(expected {env.MODEL_SCHEMA!r})')
    if 'state_dict' not in ckpt:
        raise SystemExit('checkpoint has no state_dict')
    model_config = ckpt.get('model_config') or {}
    hidden = model_config.get('hidden')
    if hidden:
        hidden = tuple(int(h) for h in hidden)
        if any(h <= 0 for h in hidden):
            raise SystemExit(f'invalid hidden widths in checkpoint: {hidden}')
        model = env.Grasp4DofActor(hidden=hidden)
    else:
        hidden = tuple(env.Grasp4DofActor.HIDDEN)
        model = env.Grasp4DofActor()
    model.load_state_dict(ckpt['state_dict'], strict=True)
    model.eval()
    report['checkpoint'] = str(ckpt_path)
    report['checkpoint_sha256'] = env.artifact_sha256(ckpt_path)
    report['checkpoint_schema'] = ckpt.get('schema')
    report['checkpoint_metrics'] = ckpt.get('metrics')
    report['checkpoint_seed'] = ckpt.get('seed')
    report['model_config'] = {'hidden': list(hidden)}
    report['parameters'] = env.count_parameters(model)
    report['io_contract'] = env.io_contract()

    # --- 2. ONNX export + graph contract --------------------------------------------------
    import onnx

    onnx_path = out / onnx_name
    dummy_proprio = torch.zeros(1, env.Grasp4DofActor.PROPRIO_DIM, dtype=torch.float32)
    dummy_target = torch.tensor(
        [[0.195, 0.0, env.CUBE_GRASP_Z_MM / 1000.0, 0.0, 1.0, 0.0, 0.025]],
        dtype=torch.float32)
    with torch.no_grad():
        torch.onnx.export(
            model, (dummy_proprio, dummy_target), str(onnx_path),
            input_names=list(env.Grasp4DofActor.INPUT_NAMES),
            output_names=list(env.Grasp4DofActor.OUTPUT_NAMES),
            opset_version=int(args.opset), do_constant_folding=True, dynamo=False)
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)
    signature = _graph_signature(onnx_model)
    contract_ok = bool(signature['inputs'] == EXPECTED_ONNX_INPUTS
                       and signature['outputs'] == EXPECTED_ONNX_OUTPUTS)
    report['onnx'] = {
        'path': str(onnx_path),
        'file': onnx_name,
        'bytes': onnx_path.stat().st_size,
        'sha256': env.artifact_sha256(onnx_path),
        'opset': int(args.opset),
        'ir_version': int(onnx_model.ir_version),
        'producer': f'{onnx_model.producer_name} {onnx_model.producer_version}'.strip(),
        'inputs': signature['inputs'],
        'outputs': signature['outputs'],
        'expected_inputs': EXPECTED_ONNX_INPUTS,
        'expected_outputs': EXPECTED_ONNX_OUTPUTS,
    }
    observed_opset = [int(o.version) for o in onnx_model.opset_import
                      if o.domain in ('', 'ai.onnx')]
    report['onnx_contract'] = {
        'passed': contract_ok,
        'declared_opset': int(args.opset),
        'observed_opset': observed_opset[0] if observed_opset else None,
    }
    if not contract_ok:
        report['passed'] = False
        _write_json(out / 'export-report.json', report)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        raise SystemExit(2)

    # --- 3./4. parity set + Torch-vs-ONNX-Runtime replay ---------------------------------
    import onnxruntime as ort

    parity, parity_meta = build_parity(model, m=args.parity_samples, seed=args.parity_seed)
    np.savez_compressed(out / 'parity.npz', **parity)
    session = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
    diffs = []
    for i in range(len(parity['golden'])):
        got, = session.run(['target_joints'], {
            'proprio': parity['proprio'][i:i + 1],
            'target': parity['target'][i:i + 1]})
        diffs.append(float(np.max(np.abs(got[0] - parity['golden'][i]))))

    golden = parity['golden'].astype(np.float64)
    active_deg = np.degrees(golden[:, :4])
    pwm = np.rint(env.SERVO_ZERO_PWM
                  + np.asarray(env.SERVO_SIGNS[:4]) * active_deg * env.SERVO_US_PER_DEG)
    id4_ok = bool(np.all(golden[:, 4] == 0.0))
    limit_ok = bool(np.abs(active_deg).max() <= env.JOINT_LIMIT_DEG + 1e-9
                    and pwm.min() >= env.PWM_MIN and pwm.max() <= env.PWM_MAX)
    report['parity'] = {
        'path': str(out / 'parity.npz'),
        'sha256': env.artifact_sha256(out / 'parity.npz'),
        'samples': int(len(diffs)),
        'tolerance': PARITY_TOL,
        'max_abs_diff': float(np.max(diffs)),
        'torch_vs_onnx_passed': bool(float(np.max(diffs)) < PARITY_TOL),
        'golden_id4_exactly_zero': id4_ok,
        'golden_id4_nonzero_rows': int(np.count_nonzero(golden[:, 4] != 0.0)),
        'golden_active_within_pwm_limit': limit_ok,
        'max_abs_active_deg': round(float(np.abs(active_deg).max()), 9),
        'joint_limit_deg': env.JOINT_LIMIT_DEG,
        'pwm_min': int(pwm.min()),
        'pwm_max': int(pwm.max()),
        'stage_flags_consistent': True,
        **{k: v for k, v in parity_meta.items() if k != 'samples'},
    }
    if not (report['parity']['torch_vs_onnx_passed'] and id4_ok and limit_ok):
        report['passed'] = False
        _write_json(out / 'export-report.json', report)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        raise SystemExit(2)

    # --- 5. self-contained verifier ------------------------------------------------------
    verify_text = VERIFY_TEMPLATE.replace('__ONNX_NAME__', onnx_name)
    (out / 'verify.py').write_text(verify_text, encoding='utf-8')
    report['verify_py'] = {'path': str(out / 'verify.py'),
                           'bytes': (out / 'verify.py').stat().st_size,
                           'sha256': env.artifact_sha256(out / 'verify.py'),
                           'onnx_name': onnx_name}

    # --- 6. model card -------------------------------------------------------------------
    model_card = build_model_card(report, ckpt, onnx_name)
    _write_json(out / 'model-card.json', model_card)
    report['model_card'] = {'path': str(out / 'model-card.json'),
                            'sha256': env.artifact_sha256(out / 'model-card.json')}

    # --- 7. 100-target evaluation script (optional deliverable) --------------------------
    eval_src = Path(args.eval_script)
    eval_dst = out / 'eval_100_targets.py'
    if eval_src.is_file():
        shutil.copyfile(eval_src, eval_dst)
        report['eval_script'] = {'path': str(eval_dst),
                                 'source': str(eval_src),
                                 'sha256': env.artifact_sha256(eval_dst),
                                 'warning': None}
    else:
        report['eval_script'] = {'path': None, 'source': str(eval_src),
                                 'warning': 'eval script not found; eval_100_targets.py not '
                                            'shipped (not part of SHA256SUMS.json)'}

    # --- 8. digests + report -------------------------------------------------------------
    artifacts = [onnx_name, 'parity.npz', 'verify.py', 'model-card.json']
    if eval_dst.is_file():
        artifacts.append('eval_100_targets.py')
    manifest = {name: env.artifact_sha256(out / name) for name in artifacts}
    _write_json(out / 'SHA256SUMS.json', manifest)
    report['artifacts'] = manifest
    report['artifact_order'] = artifacts
    report['passed'] = bool(report['onnx_contract']['passed']
                            and report['parity']['torch_vs_onnx_passed']
                            and report['parity']['golden_id4_exactly_zero']
                            and report['parity']['golden_active_within_pwm_limit']
                            and report['parity']['input_envelope_ok'])
    _write_json(out / 'export-report.json', report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report['passed'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
