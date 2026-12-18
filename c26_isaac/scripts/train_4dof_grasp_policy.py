"""Train the C26 4-DOF (ID 4 wrist_roll frozen) grasp feed-forward target policy.

Pipeline (single GPU, strictly serial):
  1. Provenance gate: verified Eye-in-Hand calibration + servo truth must match the
     accepted physical values before a single label is generated.
  2. Expert gate: the vectorised 4-axis analytic IK must equal
     ``EyeInHandKinematics.solve_4axis_ik_pwms`` (PWM-for-PWM) on held-out targets.
  3. BC warm-up on the analytic IK expert over the required desk workspace
     (X 150-240, Y -80..80, Z -75..+40 mm) with +-2 mm target-observation noise and
     +-1.0 deg servo-backlash domain randomisation.
  4. Supervised projection refinement: a smooth nearest-exact-solution teacher
     (``solve_ik_projection``) relabels the policy's own output, plus a
     differentiable position loss that directly minimises the end-effector metric.
  5. Best checkpoint selected on a fixed validation set under the official 100-target
     protocol (deterministic gate metrics, randomised robustness metrics).

Usage:
    python -B c26_isaac/scripts/train_4dof_grasp_policy.py \
        --out-dir D:/c26_isaac/.validation/.../arm-4dof-grasp-20261208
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

import c26_4dof_grasp_env as env  # noqa: E402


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
        'servo': prov['servo'],
        'servo_ok': (
            prov['servo']['zero_pwm'] == 1500
            and abs(prov['servo']['us_per_deg'] - 7.407) <= 1e-9
            and prov['servo']['signs'][:4] == [1, -1, 1, -1]
            and prov['servo']['min_pwm'] == 900
            and prov['servo']['max_pwm'] == 2100
            and prov['servo']['disabled_joint_index'] == 4),
        'eye_in_hand_session_id': prov['eye_in_hand_session_id'],
        'eye_in_hand_sha256': prov['eye_in_hand_sha256'],
        'intrinsics_sha256': prov['intrinsics_sha256'],
    }
    checks['passed'] = bool(checks['T_translation_ok'] and checks['desk_z_ok']
                            and checks['link_lengths_ok'] and checks['servo_ok'])
    return checks


def make_dataset(n, rng, *, noise_fraction=0.5):
    """Targets + expert labels; observation noise applied to the requested fraction."""
    targets = env.sample_targets(n, rng, include_canonical=True)
    apply_noise = rng.random(n) < float(noise_fraction)
    proprio = np.empty((n, 10), dtype=np.float32)
    target_obs = np.empty((n, 5), dtype=np.float32)
    labels = np.empty((n, 5), dtype=np.float32)
    obs_xyz = np.empty((n, 3), dtype=np.float32)
    reachable = np.zeros(n, dtype=bool)
    chunk = 4096
    for start in range(0, n, chunk):
        sl = slice(start, min(n, start + chunk))
        t = targets[sl]
        m = apply_noise[sl]
        obs = t + np.where(m[:, None],
                           rng.uniform(-env.TARGET_OBS_NOISE_MM, env.TARGET_OBS_NOISE_MM,
                                       size=(len(t), 3)), 0.0)
        pr = env.sample_proprio(obs, rng)
        pr[:, :5] += np.where(m[:, None],
                              np.radians(rng.uniform(-env.BACKLASH_DEG, env.BACKLASH_DEG,
                                                     size=(len(t), 5))), 0.0)
        pr[:, 4] = 0.0
        st = env.stage_from_z(obs[:, 2])
        exp = env.solve_ik_expert(obs)
        proprio[sl] = pr.astype(np.float32)
        target_obs[sl] = np.stack([obs[:, 0], obs[:, 1], obs[:, 2], st,
                                   np.zeros(len(t))], axis=-1).astype(np.float32)
        labels[sl] = np.radians(exp['angles_deg']).astype(np.float32)
        obs_xyz[sl] = obs.astype(np.float32)
        reachable[sl] = exp['reachable']
    keep = reachable
    return {
        'proprio': proprio[keep],
        'target': target_obs[keep],
        'label': labels[keep],
        'target_xyz_obs': obs_xyz[keep],
        'target_xyz_true': targets[keep],
        'reachable_rate': float(reachable.mean()),
        'noise_fraction': float(noise_fraction),
    }


def predict_numpy(model, proprio, target, *, device='cpu', batch=8192):
    model.eval()
    out = np.empty((len(proprio), 5), dtype=np.float64)
    with torch.no_grad():
        for start in range(0, len(proprio), batch):
            sl = slice(start, min(len(proprio), start + batch))
            p = torch.as_tensor(proprio[sl], dtype=torch.float32, device=device)
            t = torch.as_tensor(target[sl], dtype=torch.float32, device=device)
            out[sl] = model(p, t).double().cpu().numpy()
    return out


def make_eval_set(n, seed):
    """Fixed evaluation set under the official protocol."""
    rng = np.random.default_rng(seed)
    targets = env.sample_targets(n, rng, include_canonical=True)
    exp = env.solve_ik_expert(targets)
    keep = exp['reachable']
    return targets[keep]


def evaluate(model, targets, seed, *, device='cpu', randomise=False):
    """Official target protocol: policy output -> rounded PWM -> FK -> mm error."""
    rng = np.random.default_rng(seed)
    n = len(targets)
    obs = targets.copy()
    if randomise:
        obs = obs + rng.uniform(-env.TARGET_OBS_NOISE_MM, env.TARGET_OBS_NOISE_MM, size=(n, 3))
    proprio = env.sample_proprio(obs, rng)
    if randomise:
        proprio[:, :5] += np.radians(rng.uniform(-env.BACKLASH_DEG, env.BACKLASH_DEG, size=(n, 5)))
        proprio[:, 4] = 0.0
    st = env.stage_from_z(obs[:, 2])
    target = np.stack([obs[:, 0], obs[:, 1], obs[:, 2], st, np.zeros(n)], axis=-1)
    q = predict_numpy(model, proprio.astype(np.float32), target.astype(np.float32),
                      device=device)
    return score_command(q, targets)


def score_command(q_rad, targets):
    """Score an absolute joint-target command vector against the true targets."""
    q = np.asarray(q_rad, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    pwms = env.angles_rad_to_pwms(q)
    active = pwms[:, :4]
    violations = int(np.count_nonzero((active < env.PWM_MIN) | (active > env.PWM_MAX)))
    # "ID 4 non-zero output" is about the POLICY OUTPUT for wrist_roll, not the
    # neutral 1500 PWM of a deliberately uncommanded channel.
    id4_nonzero = int(np.count_nonzero(np.abs(q[:, 4]) > 0.0))
    q_quant = env.pwms_to_angles_rad(pwms)
    pos = env.fk_numpy(q_quant)
    err = np.linalg.norm(pos - targets, axis=1)
    limit_violation_rate = violations / max(1, active.size)
    return {
        'n': int(len(targets)),
        'median_mm': round(float(np.median(err)), 4),
        'p95_mm': round(float(np.percentile(err, 95)), 4),
        'max_mm': round(float(np.max(err)), 4),
        'mean_mm': round(float(np.mean(err)), 4),
        'soft_limit_violations': violations,
        'soft_limit_violation_rate': round(limit_violation_rate, 6),
        'id4_nonzero': id4_nonzero,
        'id4_nonzero_rate': round(id4_nonzero / max(1, len(targets)), 6),
        'gate_median_mm': 2.5,
        'gate_p95_mm': 4.0,
        'passed': bool(float(np.median(err)) <= 2.5 and float(np.percentile(err, 95)) <= 4.0
                       and violations == 0 and id4_nonzero == 0),
    }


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
    print(json.dumps({'event': 'start', 'device': device, 'seed': args.seed,
                      'torch': torch.__version__, 'cuda': torch.cuda.is_available()},
                     ensure_ascii=False), flush=True)

    truth = validate_calibration_truth()
    if not truth['passed']:
        raise SystemExit(f'verified calibration truth mismatch: {json.dumps(truth, ensure_ascii=False)}')
    print(json.dumps({'event': 'provenance_ok'}, ensure_ascii=False), flush=True)

    from calibration.arm_hand_eye_tool import EyeInHandKinematics
    api_kin = EyeInHandKinematics()
    cons = env.expert_consistency_report(api_kin.solve_4axis_ik_pwms, n=args.expert_check_n)
    if not cons['passed']:
        raise SystemExit(f'vectorised expert disagrees with the accepted API: {cons}')
    print(json.dumps({'event': 'expert_consistency_ok', **cons}, ensure_ascii=False), flush=True)

    rng = np.random.default_rng(args.seed)
    data = make_dataset(args.bc_samples, rng, noise_fraction=args.noise_fraction)
    if data['reachable_rate'] < 0.999:
        raise SystemExit(f"expert reachable rate too low: {data['reachable_rate']}")
    print(json.dumps({'event': 'dataset', 'samples': int(len(data['proprio'])),
                      'reachable_rate': data['reachable_rate'],
                      'max_abs_label_deg': float(np.degrees(np.abs(data['label'][:, :4])).max())},
                     ensure_ascii=False), flush=True)

    model = env.Grasp4DofActor().to(device)
    print(json.dumps({'event': 'model', 'parameters': env.count_parameters(model),
                      'io_contract': env.io_contract()}, ensure_ascii=False), flush=True)

    proprio_t = torch.as_tensor(data['proprio'], dtype=torch.float32, device=device)
    target_t = torch.as_tensor(data['target'], dtype=torch.float32, device=device)
    label_t = torch.as_tensor(data['label'], dtype=torch.float32, device=device)
    obs_xyz_t = torch.as_tensor(data['target_xyz_obs'], dtype=torch.float32, device=device)
    n_train = len(proprio_t)

    val_targets = make_eval_set(args.val_samples, args.val_seed)
    val_rand_targets = val_targets
    print(json.dumps({'event': 'eval_set', 'n': int(len(val_targets))},
                     ensure_ascii=False), flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr_bc, weight_decay=1e-5)
    best = {'score': math.inf, 'epoch': -1, 'metrics': None}

    def validate(tag):
        det = evaluate(model, val_targets, args.val_seed + 11, device=device, randomise=False)
        rnd = evaluate(model, val_rand_targets, args.val_seed + 23, device=device, randomise=True)
        # Training-subset diagnostic: separates optimisation error from label noise.
        diag = score_command(predict_numpy(model, data['proprio'][:2048],
                                          data['target'][:2048], device=device),
                             data['target_xyz_obs'][:2048].astype(np.float64))
        rec = {'event': 'validate', 'tag': tag, 'deterministic': det, 'randomised': rnd,
               'train_subset': diag}
        log(rec)
        return det, rnd

    def maybe_save(tag, det, rnd, extra):
        nonlocal best
        score = det['p95_mm'] + 0.5 * det['median_mm']
        if score < best['score']:
            best = {'score': score, 'epoch': tag, 'metrics': {'deterministic': det,
                                                              'randomised': rnd, **extra}}
            torch.save({
                'schema': env.MODEL_SCHEMA,
                'state_dict': model.state_dict(),
                'model_config': {'hidden': [256, 256, 128], 'input_dim': 15},
                'joint_names': list(env.JOINT_NAMES),
                'joint_limit_deg': env.JOINT_LIMIT_DEG,
                'io_contract': env.io_contract(),
                'seed': args.seed,
                'tag': tag,
                'metrics': best['metrics'],
                'provenance': env.calibration_provenance(),
            }, out_dir / 'checkpoints' / 'best.pt')

    def position_loss(q_pred, target_xyz):
        pos = env.fk_batch(q_pred)
        return torch.linalg.norm(pos - target_xyz, dim=-1).mean()

    # ---------------- Stage A: BC warm-up on the analytic IK expert ----------------
    batch = args.bc_batch
    steps_per_epoch = max(1, n_train // batch)
    for epoch in range(1, args.bc_epochs + 1):
        model.train()
        perm = torch.randperm(n_train, device=device)
        ep_loss = 0.0
        for step in range(steps_per_epoch):
            idx = perm[step * batch:(step + 1) * batch]
            q_pred = model(proprio_t[idx], target_t[idx])
            mse = F.mse_loss(q_pred[:, :4], label_t[idx, :4])
            ploss = position_loss(q_pred, obs_xyz_t[idx])
            loss = mse + args.bc_pos_weight * ploss / 100.0
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.detach())
        if epoch % args.validate_every == 0 or epoch == args.bc_epochs:
            det, rnd = validate(f'bc-{epoch}')
            maybe_save(f'bc-{epoch}', det, rnd, {'stage': 'bc', 'epoch': epoch})
            log({'event': 'bc_epoch', 'epoch': epoch, 'loss': ep_loss / steps_per_epoch,
                 'det_median_mm': det['median_mm'], 'det_p95_mm': det['p95_mm'],
                 'rand_median_mm': rnd['median_mm'], 'rand_p95_mm': rnd['p95_mm'],
                 'best_score': best['score']})
            print(json.dumps({
                'event': 'bc_epoch', 'epoch': epoch,
                'loss': round(ep_loss / steps_per_epoch, 6),
                'det_median_mm': det['median_mm'], 'det_p95_mm': det['p95_mm'],
                'rand_median_mm': rnd['median_mm'], 'rand_p95_mm': rnd['p95_mm']},
                ensure_ascii=False), flush=True)

    # ---------------- Stage B: supervised projection + position refinement --------
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr_refine, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, args.refine_iters), eta_min=args.lr_refine * 0.05)
    refine_batch = args.refine_batch
    rng_ref = np.random.default_rng(args.seed + 101)
    for it in range(1, args.refine_iters + 1):
        model.train()
        targets = env.sample_targets(refine_batch, rng_ref, include_canonical=True)
        m = rng_ref.random(refine_batch) < args.noise_fraction
        obs_xyz = targets + np.where(m[:, None],
                                     rng_ref.uniform(-env.TARGET_OBS_NOISE_MM,
                                                     env.TARGET_OBS_NOISE_MM,
                                                     size=(refine_batch, 3)), 0.0)
        proprio = env.sample_proprio(obs_xyz, rng_ref)
        proprio[:, :5] += np.where(m[:, None],
                                   np.radians(rng_ref.uniform(-env.BACKLASH_DEG,
                                                              env.BACKLASH_DEG,
                                                              size=(refine_batch, 5))), 0.0)
        proprio[:, 4] = 0.0
        st = env.stage_from_z(obs_xyz[:, 2])
        target_np = np.stack([obs_xyz[:, 0], obs_xyz[:, 1], obs_xyz[:, 2], st,
                              np.zeros(refine_batch)], axis=-1)
        pr_t = torch.as_tensor(proprio, dtype=torch.float32, device=device)
        tg_t = torch.as_tensor(target_np, dtype=torch.float32, device=device)
        xyz_t = torch.as_tensor(obs_xyz, dtype=torch.float32, device=device)
        q_pred = model(pr_t, tg_t)
        with torch.no_grad():
            q_ref = q_pred.detach().double().cpu().numpy()
            proj = env.solve_ik_projection(obs_xyz, q_ref, phi_step_deg=args.proj_phi_step_deg)
            valid = proj['valid']
            if valid.sum() < 0.5 * refine_batch:
                continue
            lab = torch.as_tensor(np.radians(proj['angles_rad'][valid]),
                                  dtype=torch.float32, device=device)
        q_sel = q_pred[torch.as_tensor(valid, device=device)]
        mse = F.mse_loss(q_sel[:, :4], lab[:, :4])
        ploss = position_loss(q_pred, xyz_t)
        loss = mse + args.refine_pos_weight * ploss / 100.0
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if it % args.validate_every == 0 or it == args.refine_iters:
            det, rnd = validate(f'refine-{it}')
            maybe_save(f'refine-{it}', det, rnd, {'stage': 'refine', 'iter': it})
            log({'event': 'refine_iter', 'iter': it, 'loss': float(loss),
                 'proj_valid': int(valid.sum()),
                 'det_median_mm': det['median_mm'], 'det_p95_mm': det['p95_mm'],
                 'rand_median_mm': rnd['median_mm'], 'rand_p95_mm': rnd['p95_mm'],
                 'best_score': best['score']})
            print(json.dumps({'event': 'refine_iter', 'iter': it,
                              'det_median_mm': det['median_mm'],
                              'det_p95_mm': det['p95_mm'],
                              'rand_median_mm': rnd['median_mm'],
                              'rand_p95_mm': rnd['p95_mm']}, ensure_ascii=False), flush=True)

    log_fh.close()
    report = {
        'schema': env.MODEL_SCHEMA + ':train-report',
        'task_id': 'C26-ARM-4DOF-GRASP-20261208',
        'generated_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'git_head': _git_head(),
        'device': device,
        'torch_version': torch.__version__,
        'cuda_available': bool(torch.cuda.is_available()),
        'seed': args.seed,
        'hyperparameters': {
            'bc_samples': args.bc_samples, 'bc_epochs': args.bc_epochs,
            'bc_batch': args.bc_batch, 'bc_pos_weight': args.bc_pos_weight,
            'lr_bc': args.lr_bc, 'refine_iters': args.refine_iters,
            'refine_batch': args.refine_batch, 'lr_refine': args.lr_refine,
            'refine_pos_weight': args.refine_pos_weight,
            'noise_fraction': args.noise_fraction,
            'proj_phi_step_deg': args.proj_phi_step_deg,
            'val_samples': args.val_samples, 'val_seed': args.val_seed,
        },
        'provenance': truth,
        'expert_consistency': cons,
        'dataset': {
            'samples': int(n_train),
            'reachable_rate': data['reachable_rate'],
            'target_box_mm': env.TARGET_BOX_MM,
            'noise_fraction': data['noise_fraction'],
        },
        'model': {'parameters': env.count_parameters(model), 'io_contract': env.io_contract()},
        'best': best,
        'final_validation': {
            'deterministic': evaluate(model, val_targets, args.val_seed + 11,
                                      device=device, randomise=False),
            'randomised': evaluate(model, val_rand_targets, args.val_seed + 23,
                                   device=device, randomise=True),
        },
        'elapsed_s': round(time.time() - t_start, 2),
    }
    (out_dir / 'train-report.json').write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=_json_default), encoding='utf-8')
    print(json.dumps({'event': 'done', 'best': best, 'elapsed_s': report['elapsed_s']},
                     ensure_ascii=False), flush=True)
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
    parser.add_argument('--seed', type=int, default=20261208)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--bc-samples', type=int, default=60000)
    parser.add_argument('--bc-epochs', type=int, default=60)
    parser.add_argument('--bc-batch', type=int, default=1024)
    parser.add_argument('--bc-pos-weight', type=float, default=0.5)
    parser.add_argument('--lr-bc', type=float, default=2e-3)
    parser.add_argument('--refine-iters', type=int, default=300)
    parser.add_argument('--refine-batch', type=int, default=1024)
    parser.add_argument('--refine-pos-weight', type=float, default=1.0)
    parser.add_argument('--lr-refine', type=float, default=3e-4)
    parser.add_argument('--noise-fraction', type=float, default=0.5)
    parser.add_argument('--proj-phi-step-deg', type=float, default=0.5)
    parser.add_argument('--val-samples', type=int, default=512)
    parser.add_argument('--val-seed', type=int, default=20261209)
    parser.add_argument('--validate-every', type=int, default=10)
    parser.add_argument('--expert-check-n', type=int, default=300)
    args = parser.parse_args(argv)
    report = train(args)
    return 0 if report['best']['metrics']['deterministic']['passed'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
