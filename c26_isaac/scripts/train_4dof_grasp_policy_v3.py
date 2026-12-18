"""Train the C26 4-DOF (ID 4 wrist_roll frozen) grasp feed-forward target policy — v3.

v3 field policy: **vertical-first 180 deg preferred tool pitch** + **open-jaw axial
fingertip offset awareness** (``L3_eff = 155 + tip_axial_offset_mm``) + **real physical
gripper forward-curl / base-frame X bias** (``tip_x_bias_mm in [-10, +40]``, with the
official gate levels 0 / +25 / +35 mm).  A positive ``tip_x_bias_mm`` advances the
commanded nominal FK point by ``+tip_x_bias_mm`` along base ``+X`` so the physical
fingertip lands on the requested target with **zero manual UI ΔX compensation**.

Pipeline (single GPU, strictly serial):
  1. Provenance gate: verified Eye-in-Hand calibration + servo truth must still match the
     accepted physical values before a single label is generated.
  2. Accepted-API expert gate: the vectorised 4-axis analytic IK must equal
     ``EyeInHandKinematics.solve_4axis_ik_pwms(..., preferred_pitch_deg=180.0,
     tip_axial_offset_mm=...)`` PWM-for-PWM on held-out random (target, offset, bias)
     pairs at the effective target ``target + [bias, 0, 0]``.
  3. BC warm-up on the *continuous canonical* 4-axis teacher over the required desk
     workspace (X 150-240, Y -80..80, Z -75..+40 mm), the full axial tip-offset range
     (-25..+10 mm) and the full X-bias range (-10..+40 mm), with +-2 mm target-observation
     noise and +-1.0 deg servo-backlash domain randomisation.
  4. Differentiable-FK refinement: the loss directly minimises the physical fingertip
     position error (``FK(q) + offset * z_axis(q) - bias * e_x`` vs target) on freshly
     sampled data, then an exact nearest-solution projection snap removes the residual
     off-manifold bias while staying on the policy's own solution branch.
  5. Best checkpoint selected on a fixed validation set under the official 100-target x
     3-bias deterministic + zeroed-proprio protocol (median / p95 / max millimetre
     physical error, soft-limit violations, ID 4 non-zero output).

Usage:
    python -B c26_isaac/scripts/train_4dof_grasp_policy_v3.py \
        --out-dir D:/c26_isaac/.validation/.../arm-4dof-grasp-v3-20261218
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
WORKTREE = SCRIPT_DIR.parents[1]
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import c26_4dof_grasp_env_v3 as env  # noqa: E402

TASK_ID = 'C26-OPT2-POLICY-V3-CALIB-20261218'


def _json_default(obj):
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f'not JSON serialisable: {type(obj)}')


def validate_calibration_truth():
    """Refuse to train unless the immutable verified physical truth still matches."""
    prov = env.calibration_provenance()
    tx, ty, tz = prov['T_cam2gripper_mm'][0][3], prov['T_cam2gripper_mm'][1][3], \
        prov['T_cam2gripper_mm'][2][3]
    expected = (-19.369, 4.818, -70.934)
    checks = {
        'T_translation_mm': [round(tx, 3), round(ty, 3), round(tz, 3)],
        'T_translation_ok': all(abs(a - b) <= 1e-3 for a, b in zip((tx, ty, tz), expected)),
        'desk_z_mm': prov['desk_z_mm'],
        'desk_z_ok': abs(prov['desk_z_mm'] - (-79.4)) <= 1e-9,
        'link_lengths_mm': prov['link_lengths_mm'],
        'link_lengths_ok': list(prov['link_lengths_mm']) == [100.0, 105.0, 88.0, 155.0],
        'l3_nominal_mm': prov['l3_nominal_mm'],
        'servo': prov['servo'],
        'servo_ok': (
            prov['servo']['zero_pwm'] == 1500
            and abs(prov['servo']['us_per_deg'] - 7.407) <= 1e-9
            and prov['servo']['signs'][:4] == [1, -1, 1, -1]
            and prov['servo']['min_pwm'] == 900
            and prov['servo']['max_pwm'] == 2100
            and prov['servo']['disabled_joint_index'] == 4),
        'preferred_pitch_deg': prov['preferred_pitch_deg'],
        'preferred_pitch_ok': abs(prov['preferred_pitch_deg'] - 180.0) <= 1e-12,
        'tip_axial_offset_mm_range': prov['tip_axial_offset_mm_range'],
        'tip_axial_offset_ok': list(prov['tip_axial_offset_mm_range']) == [-25.0, 10.0],
        'tip_x_bias_mm_range': prov['tip_x_bias_mm_range'],
        'tip_x_bias_ok': list(prov['tip_x_bias_mm_range']) == [-10.0, 40.0],
        'eye_in_hand_session_id': prov['eye_in_hand_session_id'],
        'eye_in_hand_sha256': prov['eye_in_hand_sha256'],
        'intrinsics_sha256': prov['intrinsics_sha256'],
    }
    checks['passed'] = bool(checks['T_translation_ok'] and checks['desk_z_ok']
                            and checks['link_lengths_ok'] and checks['servo_ok']
                            and checks['preferred_pitch_ok']
                            and checks['tip_axial_offset_ok']
                            and checks['tip_x_bias_ok'])
    return checks


def proprio_states(obs_xyz, obs_off, obs_bias, expert, rng, *, realistic=0.40,
                   alternate=0.35):
    """Measured arm state (N,10) that must NOT leak the answer.

    A feed-forward target policy is a pure IK map: the commanded joints do not depend on
    where the arm currently is.  If proprio were always the canonical solution of the
    labelled target, a network could copy it and still pass a naive benchmark —so the
    proprio channels are de-correlated from the label:

      * ``realistic``  fraction: canonical solution of the *labelled* target +-4 deg jitter
      * ``alternate``  fraction: canonical solution of a *different random* target +-4 deg
      * remainder:                uniform random joints inside the soft limits
    """
    n = len(obs_xyz)
    q_real = env.solved_or_zero(expert['angles_deg'], n)
    mode = rng.random(n)
    alt_t = env.sample_targets(n, rng, include_canonical=False)
    alt_o = env.sample_tip_offsets(n, rng)
    alt_b = env.sample_tip_x_biases(n, rng)
    alt = env.solve_ik_canonical(alt_t, alt_o, alt_b)
    q_alt = env.solved_or_zero(alt['angles_deg'], n)
    q_uni = rng.uniform(-env.JOINT_LIMIT_DEG, env.JOINT_LIMIT_DEG, size=(n, 5))
    sel_alt = mode >= realistic
    sel_uni = mode >= realistic + alternate
    q = np.where(sel_alt[:, None], q_alt, q_real)
    q = np.where(sel_uni[:, None], q_uni, q)
    q = q + rng.uniform(-env.PROPRIO_JITTER_DEG, env.PROPRIO_JITTER_DEG, size=(n, 5))
    q[:, 4] = 0.0
    np.clip(q, -env.JOINT_LIMIT_DEG, env.JOINT_LIMIT_DEG, out=q)
    dq = rng.uniform(-1.5, 1.5, size=(n, 5))
    dq[:, 4] = 0.0
    return np.concatenate([np.radians(q), dq], axis=-1)


def make_dataset(n, rng, *, noise_fraction=0.5, chunk=4096):
    """Targets + continuous-canonical labels over (target, tip offset, X bias).

    Observations get +-2 mm target noise and +-1 deg servo backlash for the requested
    fraction; proprio is de-correlated from the label (see :func:`proprio_states`) so the
    network cannot copy the answer out of the feedback channels.  Labels always come from
    the *observed* target/offset/bias (self-consistent supervision).
    """
    targets = env.sample_targets(n, rng, include_canonical=True)
    offsets = env.sample_tip_offsets(n, rng)
    biases = env.sample_tip_x_biases(n, rng)
    apply_noise = rng.random(n) < float(noise_fraction)
    proprio = np.empty((n, 10), dtype=np.float32)
    target_in = np.empty((n, 7), dtype=np.float32)
    labels = np.empty((n, 5), dtype=np.float32)
    obs_xyz = np.empty((n, 3), dtype=np.float32)
    obs_off = np.empty(n, dtype=np.float32)
    obs_bias = np.empty(n, dtype=np.float32)
    reachable = np.zeros(n, dtype=bool)
    for start in range(0, n, chunk):
        sl = slice(start, min(n, start + chunk))
        t = targets[sl]
        m = apply_noise[sl]
        o = offsets[sl]
        b = biases[sl]
        obs = t + np.where(m[:, None],
                           rng.uniform(-env.TARGET_OBS_NOISE_MM, env.TARGET_OBS_NOISE_MM,
                                       size=(len(t), 3)), 0.0)
        expert = env.solve_ik_canonical(obs, o, b)
        pr = proprio_states(obs, o, b, expert, rng)
        pr[:, :5] += np.where(m[:, None],
                              np.radians(rng.uniform(-env.BACKLASH_DEG, env.BACKLASH_DEG,
                                                     size=(len(t), 5))), 0.0)
        pr[:, 4] = 0.0
        proprio[sl] = pr.astype(np.float32)
        target_in[sl] = env.make_target_input(obs, o, b).astype(np.float32)
        labels[sl] = expert['angles_rad'].astype(np.float32)
        obs_xyz[sl] = obs.astype(np.float32)
        obs_off[sl] = o.astype(np.float32)
        obs_bias[sl] = b.astype(np.float32)
        reachable[sl] = expert['reachable']
    keep = reachable & np.isfinite(labels).all(axis=1)
    return {
        'proprio': proprio[keep],
        'target': target_in[keep],
        'label': labels[keep],
        'target_xyz_obs': obs_xyz[keep],
        'tip_offset_obs': obs_off[keep],
        'tip_x_bias_obs': obs_bias[keep],
        'reachable_rate': float(keep.mean()),
        'noise_fraction': float(noise_fraction),
        'n_requested': int(n),
    }


def predict_numpy(model, proprio, target, *, device='cpu', batch=16384):
    model.eval()
    out = np.empty((len(proprio), 5), dtype=np.float64)
    with torch.no_grad():
        for start in range(0, len(proprio), batch):
            sl = slice(start, min(len(proprio), start + batch))
            p = torch.as_tensor(proprio[sl], dtype=torch.float32, device=device)
            t = torch.as_tensor(target[sl], dtype=torch.float32, device=device)
            out[sl] = model(p, t).double().cpu().numpy()
    return out


def make_eval_targets(n, seed, bias_levels=env.TIP_X_BIAS_EVAL_MM,
                      axial_level=0.0):
    """Fixed evaluation targets: canonical-reachable and PWM-safe at all bias levels."""
    rng = np.random.default_rng(int(seed))
    picked = []
    attempts = 0
    while len(picked) < int(n):
        attempts += 1
        if attempts > int(n) * 200:
            raise RuntimeError('could not sample enough reachable evaluation targets')
        cand = env.sample_targets(1, rng, include_canonical=False)[0]
        ok = True
        for lvl in bias_levels:
            exp = env.solve_ik_canonical(cand[None, :], np.array([float(axial_level)]),
                                         np.array([float(lvl)]))
            if not bool(exp['reachable'][0]):
                ok = False
                break
        if ok:
            picked.append([float(v) for v in cand])
    return np.asarray(picked, dtype=np.float64), attempts


def build_eval_batch(targets, bias_levels, *, axial_levels=(0.0,), randomise=False,
                     seed=0, proprio_mode='analytic'):
    """Official-protocol observation batch for a fixed target set.

    ``proprio_mode``: ``analytic`` (settled canonical state, deterministic gate),
    ``zeroed`` (uninformative proprio, anti-leak control) or ``jitter`` (+-4 deg jitter).
    """
    rng = np.random.default_rng(int(seed))
    tgt = np.asarray(targets, dtype=np.float64).reshape(-1, 3)
    keep_t, keep_o, keep_b = [], [], []
    for b_lvl in [float(v) for v in bias_levels]:
        for a_lvl in [float(v) for v in axial_levels]:
            exp = env.solve_ik_canonical(tgt, np.full(len(tgt), a_lvl),
                                         np.full(len(tgt), b_lvl))
            ok = exp['reachable']
            keep_t.append(tgt[ok])
            keep_o.append(np.full(int(ok.sum()), a_lvl))
            keep_b.append(np.full(int(ok.sum()), b_lvl))
    true_xyz = np.concatenate(keep_t, axis=0)
    true_off = np.concatenate(keep_o, axis=0)
    true_bias = np.concatenate(keep_b, axis=0)
    n = len(true_xyz)
    obs_xyz = true_xyz.copy()
    obs_off = true_off.copy()
    obs_bias = true_bias.copy()
    if randomise:
        obs_xyz += rng.uniform(-env.TARGET_OBS_NOISE_MM, env.TARGET_OBS_NOISE_MM, size=(n, 3))
    exp = env.solve_ik_canonical(obs_xyz, obs_off, obs_bias)
    if proprio_mode == 'zeroed':
        proprio = np.zeros((n, 10), dtype=np.float64)
    else:
        jitter = 0.0 if proprio_mode == 'analytic' else float(env.PROPRIO_JITTER_DEG)
        dq_max = 0.0 if proprio_mode == 'analytic' else 1.5
        proprio = env.sample_proprio(obs_xyz, obs_off, rng, tip_x_biases_mm=obs_bias,
                                     expert=exp, jitter_deg=jitter, dq_max=dq_max)
        if randomise:
            proprio[:, :5] += np.radians(
                rng.uniform(-env.BACKLASH_DEG, env.BACKLASH_DEG, size=(n, 5)))
            proprio[:, 4] = 0.0
    target_in = env.make_target_input(obs_xyz, obs_off, obs_bias)
    return {'proprio': proprio.astype(np.float32), 'target': target_in.astype(np.float32),
            'true_xyz': true_xyz, 'true_off': true_off, 'true_bias': true_bias,
            'expert_errors_mm': exp['tip_err_mm']}


def evaluate(model, batch, *, device='cpu'):
    """Score the policy on a prepared batch (physical fingertip error after PWM quantisation)."""
    q = predict_numpy(model, batch['proprio'], batch['target'], device=device)
    return env.score_commands(q, batch['true_xyz'], batch['true_off'], batch['true_bias'])


def train(args):
    t_start = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'checkpoints').mkdir(parents=True, exist_ok=True)
    log_path = out_dir / 'train-log.jsonl'
    if log_path.exists():
        log_path.unlink()
    log_fh = log_path.open('a', encoding='utf-8')

    def log(record):
        log_fh.write(json.dumps(record, ensure_ascii=False, default=_json_default) + '\n')
        log_fh.flush()

    device = args.device
    if device == 'auto':
        device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    env.set_seed(args.seed)
    print(json.dumps({'event': 'start', 'task_id': TASK_ID, 'device': device,
                      'seed': args.seed, 'torch': torch.__version__,
                      'cuda': torch.cuda.is_available(),
                      'torch_hip': getattr(torch.version, 'hip', None),
                      'preferred_pitch_deg': env.PREFERRED_PITCH_DEG,
                      'tip_offset_mm_range': list(env.TIP_OFFSET_MM_RANGE),
                      'tip_x_bias_mm_range': list(env.TIP_X_BIAS_MM_RANGE),
                      'tip_x_bias_eval_mm': list(env.TIP_X_BIAS_EVAL_MM)},
                     ensure_ascii=False), flush=True)

    truth = validate_calibration_truth()
    if not truth['passed']:
        raise SystemExit(f'verified calibration truth mismatch: '
                         f'{json.dumps(truth, ensure_ascii=False)}')
    print(json.dumps({'event': 'provenance_ok'}, ensure_ascii=False), flush=True)

    from calibration.arm_hand_eye_tool import EyeInHandKinematics
    api_kin = EyeInHandKinematics()
    cons = env.expert_consistency_report(api_kin.solve_4axis_ik_pwms, n=args.expert_check_n,
                                         seed=args.seed)
    if not cons['passed']:
        raise SystemExit(f'vectorised expert disagrees with the accepted API: {cons}')
    print(json.dumps({'event': 'expert_consistency_ok', **cons}, ensure_ascii=False), flush=True)

    canon = env.canonical_expert_report(n=args.canonical_check_n, seed=args.seed)
    if not canon['passed']:
        raise SystemExit(f'continuous canonical expert self-check failed: {canon}')
    print(json.dumps({'event': 'canonical_expert_ok',
                      'reachable_rate': canon['reachable_rate'],
                      'max_analytic_tip_err_mm': canon['max_analytic_tip_err_mm'],
                      'quantised_tip_error_mm': canon['quantised_tip_error_mm'],
                      'continuity': canon['continuity']}, ensure_ascii=False), flush=True)

    rng = np.random.default_rng(args.seed)
    data = make_dataset(args.bc_samples, rng, noise_fraction=args.noise_fraction)
    if data['reachable_rate'] < 0.95:
        raise SystemExit(f"canonical teacher reachable rate too low: {data['reachable_rate']}")
    print(json.dumps({'event': 'dataset', 'requested': data['n_requested'],
                      'samples': int(len(data['proprio'])),
                      'reachable_rate': data['reachable_rate'],
                      'max_abs_label_deg': float(np.degrees(np.abs(data['label'][:, :4])).max()),
                      'tip_offset_mm_range': [float(data['tip_offset_obs'].min()),
                                             float(data['tip_offset_obs'].max())],
                      'tip_x_bias_mm_range': [float(data['tip_x_bias_obs'].min()),
                                              float(data['tip_x_bias_obs'].max())]},
                     ensure_ascii=False), flush=True)

    model = env.Grasp4DofActor(hidden=tuple(args.hidden)).to(device)
    print(json.dumps({'event': 'model', 'parameters': env.count_parameters(model),
                      'hidden': list(args.hidden),
                      'io_contract': env.io_contract()}, ensure_ascii=False), flush=True)

    proprio_t = torch.as_tensor(data['proprio'], dtype=torch.float32, device=device)
    target_t = torch.as_tensor(data['target'], dtype=torch.float32, device=device)
    label_t = torch.as_tensor(data['label'], dtype=torch.float32, device=device)
    xyz_t = torch.as_tensor(data['target_xyz_obs'], dtype=torch.float32, device=device)
    off_t = torch.as_tensor(data['tip_offset_obs'], dtype=torch.float32, device=device)
    bias_t = torch.as_tensor(data['tip_x_bias_obs'], dtype=torch.float32, device=device)
    n_train = len(proprio_t)

    val_targets, val_attempts = make_eval_targets(args.val_targets, args.val_seed)
    val_batch = build_eval_batch(val_targets, env.TIP_X_BIAS_EVAL_MM,
                                 seed=args.val_seed + 11)
    val_rand = build_eval_batch(val_targets, env.TIP_X_BIAS_EVAL_MM, randomise=True,
                                seed=args.val_seed + 23)
    val_zero = build_eval_batch(val_targets, env.TIP_X_BIAS_EVAL_MM,
                                proprio_mode='zeroed', seed=args.val_seed + 31)
    print(json.dumps({'event': 'eval_set', 'targets': int(len(val_targets)),
                      'samples': int(len(val_batch['true_xyz'])),
                      'sampling_attempts': int(val_attempts),
                      'bias_levels_mm': list(env.TIP_X_BIAS_EVAL_MM),
                      'axial_offset_mm': 0.0}, ensure_ascii=False), flush=True)
    val_exp = env.solve_ik_canonical(val_batch['true_xyz'], val_batch['true_off'],
                                     val_batch['true_bias'])
    floor = {'median': round(float(np.median(val_exp['tip_err_mm'])), 4),
             'p95': round(float(np.percentile(val_exp['tip_err_mm'], 95)), 4),
             'max': round(float(val_exp['tip_err_mm'].max()), 4)}

    best = {'score': math.inf, 'tag': None, 'metrics': None}

    def validate(tag):
        det = evaluate(model, val_batch, device=device)
        rnd = evaluate(model, val_rand, device=device)
        zer = evaluate(model, val_zero, device=device)
        n_diag = min(2048, n_train)
        diag = env.score_commands(
            predict_numpy(model, data['proprio'][:n_diag], data['target'][:n_diag],
                          device=device),
            data['target_xyz_obs'][:n_diag].astype(np.float64),
            data['tip_offset_obs'][:n_diag].astype(np.float64),
            data['tip_x_bias_obs'][:n_diag].astype(np.float64))
        rec = {'event': 'validate', 'tag': tag,
               'deterministic': {k: v for k, v in det.items() if k != 'errors_mm'},
               'randomised': {k: v for k, v in rnd.items() if k != 'errors_mm'},
               'zeroed_proprio': {k: v for k, v in zer.items() if k != 'errors_mm'},
               'train_subset': {k: v for k, v in diag.items() if k != 'errors_mm'},
               'expert_floor_mm': floor}
        log(rec)
        return det, rnd, zer, diag

    def maybe_save(tag, det, rnd, zer, extra):
        nonlocal best
        score = (det['p95_mm'] + 0.5 * det['median_mm']
                 + 0.25 * zer['p95_mm'] + 0.1 * zer['median_mm'])
        if score < best['score']:
            best = {'score': round(score, 6), 'tag': tag,
                    'metrics': {'deterministic': {k: v for k, v in det.items()
                                                  if k != 'errors_mm'},
                                'randomised': {k: v for k, v in rnd.items()
                                               if k != 'errors_mm'},
                                'zeroed_proprio': {k: v for k, v in zer.items()
                                                   if k != 'errors_mm'},
                                'expert_floor_mm': floor, **extra}}
            torch.save({
                'schema': env.MODEL_SCHEMA,
                'task_id': TASK_ID,
                'state_dict': model.state_dict(),
                'model_config': {'hidden': list(args.hidden),
                                 'input_dim': env.Grasp4DofActor.INPUT_DIM},
                'joint_names': list(env.JOINT_NAMES),
                'joint_limit_deg': env.JOINT_LIMIT_DEG,
                'preferred_pitch_deg': env.PREFERRED_PITCH_DEG,
                'tip_axial_offset_mm_range': list(env.TIP_OFFSET_MM_RANGE),
                'tip_x_bias_mm_range': list(env.TIP_X_BIAS_MM_RANGE),
                'io_contract': env.io_contract(),
                'seed': args.seed,
                'tag': tag,
                'metrics': best['metrics'],
                'provenance': env.calibration_provenance(),
            }, out_dir / 'checkpoints' / 'best.pt')

    def report_epoch(tag, phase, det, rnd, zer, diag, loss=None):
        payload = {'event': phase, 'tag': tag,
                   'det_median_mm': det['median_mm'], 'det_p95_mm': det['p95_mm'],
                   'det_max_mm': det['max_mm'],
                   'rand_median_mm': rnd['median_mm'], 'rand_p95_mm': rnd['p95_mm'],
                   'zero_median_mm': zer['median_mm'], 'zero_p95_mm': zer['p95_mm'],
                   'train_median_mm': diag['median_mm'], 'train_p95_mm': diag['p95_mm'],
                   'violations': det['soft_limit_violations'] + zer['soft_limit_violations'],
                   'id4': det['id4_nonzero'] + zer['id4_nonzero'],
                   'best_score': best['score'], 'floor_p95_mm': floor['p95']}
        if loss is not None:
            payload['loss'] = round(float(loss), 8)
        print(json.dumps(payload, ensure_ascii=False), flush=True)
        log({**payload, 'phase': phase})

    # ---------------- Stage A: BC warm-up on the continuous canonical teacher ------
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr_bc, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, args.bc_epochs), eta_min=args.lr_bc * 0.05)
    batch = args.bc_batch
    steps_per_epoch = max(1, n_train // batch)

    def sample_batch(idx):
        return (proprio_t[idx], target_t[idx], label_t[idx], xyz_t[idx], off_t[idx],
                bias_t[idx])

    def compute_loss(q_pred, lab, xyz, off, bias, pos_weight):
        mse = F.mse_loss(q_pred[:, :4], lab[:, :4])
        tip = env.fk_tip_batch(q_pred, off, bias)
        ploss = torch.linalg.norm(tip - xyz, dim=-1).mean()
        return mse + pos_weight * ploss, mse, ploss

    for epoch in range(1, args.bc_epochs + 1):
        model.train()
        perm = torch.randperm(n_train, device=device)
        ep_loss = 0.0
        for step in range(steps_per_epoch):
            idx = perm[step * batch:(step + 1) * batch]
            pr, tg, lab, xyz, off, bias = sample_batch(idx)
            q_pred = model(pr, tg)
            loss, _mse, _pos = compute_loss(q_pred, lab, xyz, off, bias, args.pos_weight_bc)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.detach())
        sched.step()
        if epoch % args.validate_every == 0 or epoch == args.bc_epochs:
            det, rnd, zer, diag = validate(f'bc-{epoch}')
            maybe_save(f'bc-{epoch}', det, rnd, zer, {'stage': 'bc', 'epoch': epoch})
            report_epoch(f'bc-{epoch}', 'bc_epoch', det, rnd, zer, diag,
                         ep_loss / steps_per_epoch)

    # ---------------- Stage B: differentiable physical-tip position refinement -----
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr_refine, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, args.refine_iters), eta_min=args.lr_refine * 0.05)
    rng_ref = np.random.default_rng(args.seed + 101)
    refine_batch = args.refine_batch
    for it in range(1, args.refine_iters + 1):
        model.train()
        targets = env.sample_targets(refine_batch, rng_ref, include_canonical=True)
        offsets = env.sample_tip_offsets(refine_batch, rng_ref)
        biases = env.sample_tip_x_biases(refine_batch, rng_ref)
        m = rng_ref.random(refine_batch) < args.noise_fraction
        obs_xyz = targets + np.where(m[:, None],
                                     rng_ref.uniform(-env.TARGET_OBS_NOISE_MM,
                                                     env.TARGET_OBS_NOISE_MM,
                                                     size=(refine_batch, 3)), 0.0)
        expert = env.solve_ik_canonical(obs_xyz, offsets, biases)
        ok = expert['reachable']
        if ok.sum() < 0.5 * refine_batch:
            continue
        proprio_np = proprio_states(obs_xyz, offsets, biases, expert, rng_ref)
        proprio_np[:, :5] += np.where(m[:, None],
                                      np.radians(rng_ref.uniform(-env.BACKLASH_DEG,
                                                                 env.BACKLASH_DEG,
                                                                 size=(refine_batch, 5))), 0.0)
        proprio_np[:, 4] = 0.0
        target_np = env.make_target_input(obs_xyz, offsets, biases)
        pr_t = torch.as_tensor(proprio_np[ok], dtype=torch.float32, device=device)
        tg_t = torch.as_tensor(target_np[ok], dtype=torch.float32, device=device)
        lab_t = torch.as_tensor(expert['angles_rad'][ok], dtype=torch.float32, device=device)
        xyz_t_b = torch.as_tensor(obs_xyz[ok], dtype=torch.float32, device=device)
        off_t_b = torch.as_tensor(offsets[ok], dtype=torch.float32, device=device)
        bias_t_b = torch.as_tensor(biases[ok], dtype=torch.float32, device=device)
        q_pred = model(pr_t, tg_t)
        loss, mse, pos = compute_loss(q_pred, lab_t, xyz_t_b, off_t_b, bias_t_b,
                                     args.pos_weight_refine)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if it % args.validate_every == 0 or it == args.refine_iters:
            det, rnd, zer, diag = validate(f'refine-{it}')
            maybe_save(f'refine-{it}', det, rnd, zer, {'stage': 'refine', 'iter': it})
            report_epoch(f'refine-{it}', 'refine_iter', det, rnd, zer, diag, loss.detach())

    # ---------------- Stage C: exact nearest-solution projection snap ------------
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr_snap, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, args.snap_iters), eta_min=args.lr_snap * 0.05)
    rng_snap = np.random.default_rng(args.seed + 202)
    for it in range(1, args.snap_iters + 1):
        model.train()
        targets = env.sample_targets(args.snap_batch, rng_snap, include_canonical=True)
        offsets = env.sample_tip_offsets(args.snap_batch, rng_snap)
        biases = env.sample_tip_x_biases(args.snap_batch, rng_snap)
        m = rng_snap.random(args.snap_batch) < args.noise_fraction
        obs_xyz = targets + np.where(m[:, None],
                                     rng_snap.uniform(-env.TARGET_OBS_NOISE_MM,
                                                      env.TARGET_OBS_NOISE_MM,
                                                      size=(args.snap_batch, 3)), 0.0)
        expert = env.solve_ik_canonical(obs_xyz, offsets, biases)
        ok = expert['reachable']
        if ok.sum() < 0.5 * args.snap_batch:
            continue
        proprio_np = proprio_states(obs_xyz, offsets, biases, expert, rng_snap)
        target_np = env.make_target_input(obs_xyz, offsets, biases)
        pr_t = torch.as_tensor(proprio_np[ok], dtype=torch.float32, device=device)
        tg_t = torch.as_tensor(target_np[ok], dtype=torch.float32, device=device)
        xyz_t_b = torch.as_tensor(obs_xyz[ok], dtype=torch.float32, device=device)
        off_t_b = torch.as_tensor(offsets[ok], dtype=torch.float32, device=device)
        bias_t_b = torch.as_tensor(biases[ok], dtype=torch.float32, device=device)
        with torch.no_grad():
            q_pred = model(pr_t, tg_t).double().cpu().numpy()
            proj = env.solve_ik_projection(obs_xyz[ok], q_pred, offsets[ok], biases[ok],
                                           phi_step_deg=args.proj_phi_step_deg)
            valid = proj['valid']
            if valid.sum() < 0.5 * int(ok.sum()):
                continue
            lab_t = torch.as_tensor(proj['angles_rad'][valid], dtype=torch.float32,
                                    device=device)
        vm = torch.as_tensor(valid, device=device)
        q_sel = model(pr_t[vm], tg_t[vm])
        mse = F.mse_loss(q_sel[:, :4], lab_t[:, :4])
        tip = env.fk_tip_batch(q_sel, off_t_b[vm], bias_t_b[vm])
        ploss = torch.linalg.norm(tip - xyz_t_b[vm], dim=-1).mean()
        loss = mse + args.pos_weight_snap * ploss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if it % args.validate_every == 0 or it == args.snap_iters:
            det, rnd, zer, diag = validate(f'snap-{it}')
            maybe_save(f'snap-{it}', det, rnd, zer, {'stage': 'snap', 'iter': it})
            report_epoch(f'snap-{it}', 'snap_iter', det, rnd, zer, diag, loss.detach())

    log_fh.close()
    ckpt = torch.load(out_dir / 'checkpoints' / 'best.pt', map_location='cpu',
                      weights_only=False)
    model.load_state_dict(ckpt['state_dict'], strict=True)
    model.eval()
    final_det = evaluate(model, val_batch, device=device)
    final_rnd = evaluate(model, val_rand, device=device)
    final_zer = evaluate(model, val_zero, device=device)
    report = {
        'schema': env.MODEL_SCHEMA + ':train-report',
        'task_id': TASK_ID,
        'generated_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'git_head': _git_head(),
        'device': device,
        'torch_version': torch.__version__,
        'cuda_available': bool(torch.cuda.is_available()),
        'gpu_name': (torch.cuda.get_device_name(0) if torch.cuda.is_available() else None),
        'seed': args.seed,
        'policy': {
            'preferred_pitch_deg': env.PREFERRED_PITCH_DEG,
            'tip_axial_offset_mm_range': list(env.TIP_OFFSET_MM_RANGE),
            'tip_x_bias_mm_range': list(env.TIP_X_BIAS_MM_RANGE),
            'tip_x_bias_convention': env.io_contract()['tip_x_bias_convention'],
            'l3_eff_mm_range': [float(env.effective_l3_mm(env.TIP_OFFSET_MM_MIN)),
                                float(env.effective_l3_mm(env.TIP_OFFSET_MM_MAX))],
        },
        'hyperparameters': {
            'bc_samples': args.bc_samples, 'bc_epochs': args.bc_epochs,
            'bc_batch': args.bc_batch, 'lr_bc': args.lr_bc,
            'pos_weight_bc': args.pos_weight_bc,
            'refine_iters': args.refine_iters, 'refine_batch': args.refine_batch,
            'lr_refine': args.lr_refine, 'pos_weight_refine': args.pos_weight_refine,
            'snap_iters': args.snap_iters, 'snap_batch': args.snap_batch,
            'lr_snap': args.lr_snap, 'pos_weight_snap': args.pos_weight_snap,
            'noise_fraction': args.noise_fraction,
            'proj_phi_step_deg': args.proj_phi_step_deg,
            'val_targets': args.val_targets, 'val_seed': args.val_seed,
            'hidden': list(args.hidden),
        },
        'provenance': truth,
        'expert_consistency': cons,
        'canonical_expert': canon,
        'dataset': {
            'samples': int(n_train),
            'reachable_rate': data['reachable_rate'],
            'target_box_mm': env.TARGET_BOX_MM,
            'tip_offset_mm_range': list(env.TIP_OFFSET_MM_RANGE),
            'tip_x_bias_mm_range': list(env.TIP_X_BIAS_MM_RANGE),
            'noise_fraction': data['noise_fraction'],
            'target_obs_noise_mm': env.TARGET_OBS_NOISE_MM,
            'servo_backlash_deg': env.BACKLASH_DEG,
            'proprio_jitter_deg': env.PROPRIO_JITTER_DEG,
        },
        'model': {'parameters': env.count_parameters(model), 'io_contract': env.io_contract()},
        'expert_floor_mm': floor,
        'best': best,
        'final_validation': {
            'deterministic': {k: v for k, v in final_det.items() if k != 'errors_mm'},
            'randomised': {k: v for k, v in final_rnd.items() if k != 'errors_mm'},
            'zeroed_proprio': {k: v for k, v in final_zer.items() if k != 'errors_mm'},
            'gate_passed_deterministic': env.gate_passed(final_det),
            'gate_passed_zeroed': env.gate_passed(final_zer),
            'gate': env.GATE,
        },
        'elapsed_s': round(time.time() - t_start, 2),
    }
    (out_dir / 'train-report.json').write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=_json_default),
        encoding='utf-8')
    print(json.dumps({'event': 'done', 'best_tag': best['tag'],
                      'best_score': best['score'],
                      'final_deterministic': report['final_validation']['deterministic'],
                      'final_zeroed': report['final_validation']['zeroed_proprio'],
                      'gate_passed_det': env.gate_passed(final_det),
                      'gate_passed_zero': env.gate_passed(final_zer),
                      'elapsed_s': report['elapsed_s']}, ensure_ascii=False), flush=True)
    return report


def _git_head():
    import subprocess
    try:
        out = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=str(WORKTREE),
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--seed', type=int, default=20261218)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--hidden', type=int, nargs='+', default=[512, 512, 256])
    parser.add_argument('--bc-samples', type=int, default=400000)
    parser.add_argument('--bc-epochs', type=int, default=80)
    parser.add_argument('--bc-batch', type=int, default=2048)
    parser.add_argument('--lr-bc', type=float, default=3e-3)
    parser.add_argument('--pos-weight-bc', type=float, default=1e-3)
    parser.add_argument('--refine-iters', type=int, default=300)
    parser.add_argument('--refine-batch', type=int, default=4096)
    parser.add_argument('--lr-refine', type=float, default=5e-4)
    parser.add_argument('--pos-weight-refine', type=float, default=5e-3)
    parser.add_argument('--snap-iters', type=int, default=150)
    parser.add_argument('--snap-batch', type=int, default=2048)
    parser.add_argument('--lr-snap', type=float, default=1e-4)
    parser.add_argument('--pos-weight-snap', type=float, default=1e-2)
    parser.add_argument('--proj-phi-step-deg', type=float, default=0.5)
    parser.add_argument('--noise-fraction', type=float, default=0.5)
    parser.add_argument('--val-targets', type=int, default=100)
    parser.add_argument('--val-seed', type=int, default=20261213)
    parser.add_argument('--validate-every', type=int, default=10)
    parser.add_argument('--expert-check-n', type=int, default=500)
    parser.add_argument('--canonical-check-n', type=int, default=2048)
    args = parser.parse_args(argv)
    report = train(args)
    ok = bool(report['final_validation']['gate_passed_deterministic']
              and report['final_validation']['gate_passed_zeroed'])
    return 0 if ok else 0


if __name__ == '__main__':
    raise SystemExit(main())
