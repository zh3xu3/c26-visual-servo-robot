#!/usr/bin/env python3
"""Resumable, state-based grasp robustness PRETRAINING (no contact physics).

The object attachment is a kinematic proxy, never evidence of physical grasp.
24D raw observations and 7D actions retain the deployed v6 interface.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn


OFFSETS = ((0, 0, 0), (0, 0, -.08), (0, 0, -.18),
           (0, 0, -.13), (0, 0, -.04), (0, 0, -.03))


def fk(q):
    """Existing deployment's six-joint FK; geometry still needs calibration."""
    n = q.shape[0]
    pos = q.new_zeros(n, 3)
    rot = torch.eye(3, device=q.device).expand(n, -1, -1).clone()
    for i in range(6):
        c, s = q[:, i].cos(), q[:, i].sin()
        r = q.new_zeros(n, 3, 3)
        if i in (0, 4):
            r[:, 0, 0], r[:, 0, 1] = c, -s
            r[:, 1, 0], r[:, 1, 1], r[:, 2, 2] = s, c, 1
        else:
            r[:, 0, 0], r[:, 0, 2] = c, s
            r[:, 1, 1], r[:, 2, 0], r[:, 2, 2] = 1, -s, c
        rot = torch.bmm(rot, r)
        pos += (rot @ q.new_tensor(OFFSETS[i]).view(1, 3, 1)).squeeze(-1)
    return pos


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(24, 512), nn.ReLU(),
                                 nn.Linear(512, 512), nn.ReLU(),
                                 nn.Linear(512, 256), nn.ReLU(),
                                 nn.Linear(256, 128), nn.ReLU(),
                                 nn.Linear(128, 7), nn.Tanh())

    def forward(self, x):
        return self.net(x)

    def distribution(self, obs, std):
        # tanh(latent mean) reproduces the existing deterministic actor exactly.
        return torch.distributions.Normal(torch.atanh(self(obs).clamp(-.99999, .99999)), std)


class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(24, 128), nn.Tanh(),
                                 nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class GraspEnv:
    """Vectorized CPU FK surrogate with episode-local randomized execution.

    Positive proxies: reach, stable close-range attachment, held transport,
    release held object near target for three frames. No gravity/contact/slip.
    Noise=1: <=0.03 rad observation bias, <=1 cm object localization error,
    0.65..1 servo response, and 30% episodes with one-step command delay.
    """
    def __init__(self, num_envs=64, seed=42, noise=1., max_steps=200):
        self.n = num_envs
        self.noise = float(noise)
        self.max_steps = max_steps
        self.rng = torch.Generator().manual_seed(seed)
        for key, width in [('q', 6), ('obj', 3), ('target', 3), ('attachment', 3),
                           ('prev', 7), ('pending', 7), ('bias', 6), ('obj_bias', 3)]:
            setattr(self, key, torch.zeros(num_envs, width))
        self.response = torch.ones(num_envs, 1)
        self.gripper = torch.full((num_envs,), -1.)
        for key in ('held', 'ever_gripped', 'ever_reached', 'ever_transported', 'delay'):
            setattr(self, key, torch.zeros(num_envs, dtype=torch.bool))
        for key in ('steps', 'close_frames', 'release_frames'):
            setattr(self, key, torch.zeros(num_envs, dtype=torch.long))
        self.reset(torch.ones(num_envs, dtype=torch.bool))

    def rand(self, *shape):
        return torch.rand(*shape, generator=self.rng)

    def reset(self, mask):
        n = int(mask.sum())
        if not n:
            return
        q = self.rand(n, 6)-.5
        q[self.rand(n) < .25] = 0  # include the deployed initial pose
        self.q[mask] = q
        theta = (self.rand(n)*2-1)*torch.pi
        for key, angle in [('obj', theta), ('target', theta+(self.rand(n)*2-1)*torch.pi/3)]:
            radius = .1 + .25*self.rand(n)
            z = -.1 + .25*self.rand(n)
            getattr(self, key)[mask] = torch.stack((radius*angle.cos(), radius*angle.sin(), z), 1)
        self.gripper[mask] = -1
        for key in ('prev', 'pending', 'attachment', 'steps', 'close_frames', 'release_frames',
                    'held', 'ever_gripped', 'ever_reached', 'ever_transported'):
            getattr(self, key)[mask] = 0
        self.bias[mask] = (self.rand(n, 6)*2-1)*.03*self.noise
        self.obj_bias[mask] = (self.rand(n, 3)*2-1)*.01*self.noise
        self.response[mask] = 1-self.rand(n, 1)*.35*self.noise
        self.delay[mask] = self.rand(n) < .3*self.noise

    def obs(self):
        measured_q = self.q+self.bias
        return torch.cat((measured_q, self.gripper[:, None], fk(measured_q),
                          self.obj+self.obj_bias, self.target,
                          self.held.float()[:, None], self.prev), 1)

    def step(self, actions):
        if actions.shape != (self.n, 7) or not torch.isfinite(actions).all():
            raise ValueError('Expected finite [num_envs,7] actions')
        action = actions.detach().clamp(-1, 1)
        applied = torch.where(self.delay[:, None], self.pending, action)
        was_held = self.held.clone()
        old_ee = fk(self.q)
        old_dist = torch.where(was_held, (self.obj-self.target).norm(dim=1),
                               (old_ee-self.obj).norm(dim=1))
        smooth = (action-self.prev).square().mean(1)
        self.q = (self.q+applied[:, :6]*.1*self.response).clamp(-2.356, 2.356)
        self.gripper = (self.gripper+applied[:, 6]*.2*self.response[:, 0]).clamp(-1, 1)
        ee = fk(self.q)
        # Move only the object held at the START of the transition. Release does
        # not replace measured object position with a fixed invented offset.
        self.obj[was_held] = (ee+self.attachment)[was_held]
        self.held &= self.gripper > 0
        dist = (ee-self.obj).norm(dim=1)
        near = (dist < .05) & (self.gripper > .5) & ~was_held
        self.close_frames = torch.where(near, self.close_frames+1, 0)
        captured = (self.close_frames >= 3) & ~self.held
        self.attachment[captured] = (self.obj-ee)[captured]
        new_grip = captured & ~self.ever_gripped
        self.held |= captured
        self.ever_gripped |= captured
        self.ever_reached |= dist < .05
        td = (self.obj-self.target).norm(dim=1)
        transported = self.held & (td < .05)
        first_transport = transported & ~self.ever_transported
        self.ever_transported |= transported
        released = ~self.held & self.ever_gripped & (self.gripper <= 0) & (td < .05)
        self.release_frames = torch.where(released, self.release_frames+1, 0)
        terminated = self.release_frames >= 3
        self.steps += 1
        truncated = (self.steps >= self.max_steps) & ~terminated
        new_dist = torch.where(was_held, td, dist)
        reward = 20*(old_dist-new_dist)-.1*new_dist-.01*smooth-.001
        reward += new_grip.float()*4+first_transport.float()*4
        # Dense gripper guidance is local and does not change state by itself.
        reward += ((~self.held & (dist < .05)).float()*self.gripper*.02)
        reward -= (transported.float()*self.gripper*.04)
        reward += (self.release_frames == 3).float()*8
        self.prev = action.clone()
        self.pending = action.clone()
        info = {'new_grip':new_grip, 'reach':self.ever_reached.clone(),
                'proxy_grip':self.ever_gripped.clone(),
                'held_transport':self.ever_transported.clone(),
                'released_delivery':terminated.clone()}
        return self.obs(), reward, terminated, truncated, info

    def state_dict(self):
        return {k:v.clone() for k,v in vars(self).items() if isinstance(v, torch.Tensor)} | {
            'rng':self.rng.get_state(), 'n':self.n, 'noise':self.noise, 'max_steps':self.max_steps}

    def load_state_dict(self, state):
        if (state['n'],state['noise'],state['max_steps']) != (self.n,self.noise,self.max_steps):
            raise ValueError('Resume environment configuration mismatch')
        for k,v in state.items():
            if k == 'rng':
                self.rng.set_state(v)
            elif isinstance(v, torch.Tensor):
                setattr(self, k, v.clone())


def gae(rewards, values, next_values, terminated, truncated, gamma=.99, lam=.95):
    advantages = torch.zeros_like(rewards)
    carry = torch.zeros_like(rewards[0])
    for t in reversed(range(len(rewards))):
        delta = rewards[t]+gamma*next_values[t]*(~terminated[t])-values[t]
        carry = delta+gamma*lam*(~(terminated[t]|truncated[t]))*carry
        advantages[t] = carry
    return advantages, advantages+values


def save_checkpoint(path, actor, critic, optimizer, env, update, best, config):
    path = Path(path)
    tmp = path.with_suffix('.tmp')
    torch.save({'format':1, 'actor':actor.state_dict(), 'critic':critic.state_dict(),
                'optimizer':optimizer.state_dict(), 'env':env.state_dict(),
                'rng':torch.get_rng_state(), 'update':update, 'best':best,
                'config':config}, tmp)
    os.replace(tmp, path)


def load_checkpoint(path, actor, critic, optimizer, env):
    state = torch.load(path, map_location='cpu', weights_only=True)
    actor.load_state_dict(state['actor'])
    critic.load_state_dict(state['critic'])
    optimizer.load_state_dict(state['optimizer'])
    env.load_state_dict(state['env'])
    torch.set_rng_state(state['rng'])
    return state['update'], state['best'], state['config']


def load_teacher(path):
    import onnx
    import onnxruntime as ort
    actor = Actor()
    model = onnx.load(path)
    actor.load_state_dict({t.name:torch.from_numpy(onnx.numpy_helper.to_array(t).copy())
                           for t in model.graph.initializer}, strict=True)
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), sess_options=opt, providers=['CPUExecutionProvider'])
    x = GraspEnv(128, seed=991, noise=0).obs()
    expected = session.run(None, {session.get_inputs()[0].name:x.numpy()})[0]
    with torch.no_grad():
        error = float(np.max(np.abs(actor(x).numpy()-expected)))
    if error > 1e-5:
        raise ValueError(f'Teacher reconstruction failed: {error}')
    print(json.dumps({'teacher_parity_max_abs':error}), flush=True)
    return actor


@torch.no_grad()
def evaluate(actor, seeds, episodes=64):
    result = {}
    for noise, name in [(0., 'clean'), (1., 'noisy')]:
        totals = {k:0 for k in ('reach','proxy_grip','held_transport','released_delivery')}
        for seed in seeds:
            env = GraspEnv(episodes, seed=seed, noise=noise)
            done = torch.zeros(episodes, dtype=torch.bool)
            for _ in range(env.max_steps):
                _, _, term, trunc, info = env.step(actor(env.obs()))
                ended = (term|trunc)&~done
                for k in totals:
                    totals[k] += int(info[k][ended].sum())
                done |= ended
                if done.all():
                    break
        result[name] = {k:v/(len(seeds)*episodes) for k,v in totals.items()}
    return result


def score(metrics):
    # Both components are explicitly proxy objectives, never real grasp success.
    return sum(m['released_delivery']+.25*m['held_transport'] for m in metrics.values())/2


def eligible_for_selection(metrics, baseline):
    return all(metrics[setting][k] >= baseline[setting][k]-.05
               for setting in ('clean','noisy') for k in ('reach','held_transport'))


def release_guidance_loss(obs, action):
    """Small behavior prior for open-at-target, not a success label/reward."""
    near_target = (obs[:,10:13]-obs[:,13:16]).norm(dim=1) < .05
    mask = (obs[:,16] > .5) & near_target
    return ((action[:,6]+1).square()*mask).sum()/mask.sum().clamp_min(1)


def atomic_json(path, value):
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)


def train(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    run = Path(args.run_dir).resolve()
    if not args.resume and run.exists() and any(run.iterdir()):
        raise ValueError('Refusing non-empty run directory; use --resume for this run')
    run.mkdir(parents=True, exist_ok=True)
    config = vars(args).copy()
    config['teacher_sha256'] = hashlib.sha256(Path(args.teacher).read_bytes()).hexdigest()
    config['source_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    config['task'] = 'kinematic_robustness_pretraining_not_contact_physics'
    actor = load_teacher(args.teacher)
    critic = Critic()
    optimizer = torch.optim.Adam(list(actor.parameters())+list(critic.parameters()), lr=args.lr)
    env = GraspEnv(args.num_envs, seed=args.seed, noise=args.noise)
    update, best = 0, -1.
    if args.resume:
        update, best, old = load_checkpoint(run/'last.pt', actor, critic, optimizer, env)
        for key in ('seed','noise','lr','rollout','num_envs','teacher_sha256','source_sha256'):
            if old[key] != config[key]:
                raise ValueError(f'Resume config mismatch: {key}')
    atomic_json(run/'config.json', config)
    validation_seeds = [107, 211, 307]
    if not args.resume:
        baseline = evaluate(actor, validation_seeds, args.eval_envs)
        best = score(baseline)
        atomic_json(run/'baseline.json', baseline)
        save_checkpoint(run/'best.pt', actor, critic, optimizer, env, update, best, config)
        print(json.dumps({'baseline':baseline, 'selection_score':best}), flush=True)
    else:
        baseline = json.loads((run/'baseline.json').read_text(encoding='utf-8'))
    start = time.monotonic()
    reason = 'completed'
    save_checkpoint(run/'last.pt', actor, critic, optimizer, env, update, best, config)
    try:
        while update < args.updates:
            if (run/'STOP').exists():
                reason = 'stop_file'
                break
            if time.monotonic()-start > args.max_minutes*60:
                reason = 'time_budget'
                break
            batch = {k:[] for k in ('obs','latent','lp','reward','value','next_value','term','trunc')}
            # Independent of the chosen run length, so extending a resumed run
            # does not change the exploration schedule at an identical update.
            std = max(.12, .25-.13*update/500)
            for _ in range(args.rollout):
                obs = env.obs()
                with torch.no_grad():
                    distribution = actor.distribution(obs, std)
                    latent = distribution.sample()
                    lp = distribution.log_prob(latent).sum(-1)
                    value = critic(obs)
                    nxt, reward, term, trunc, _ = env.step(latent.tanh())
                    next_value = critic(nxt)  # before reset: bootstrap truncations
                for k,v in zip(batch, (obs,latent,lp,reward,value,next_value,term,trunc)):
                    batch[k].append(v)
                env.reset(term|trunc)
            batch = {k:torch.stack(v) for k,v in batch.items()}
            adv, returns = gae(batch['reward'],batch['value'],batch['next_value'],batch['term'],batch['trunc'])
            adv = (adv-adv.mean())/(adv.std(unbiased=False)+1e-8)
            obs, latent = batch['obs'].flatten(0,1), batch['latent'].flatten(0,1)
            old_lp, adv, returns = batch['lp'].flatten(), adv.flatten(), returns.flatten()
            n = len(obs)
            loss_total, kl_total, count, stop_ppo = 0., 0., 0, False
            for _ in range(args.ppo_epochs):
                for idx in torch.randperm(n).split(args.batch_size):
                    lp = actor.distribution(obs[idx], std).log_prob(latent[idx]).sum(-1)
                    log_ratio = lp-old_lp[idx]
                    ratio = log_ratio.exp()
                    kl = ((ratio-1)-log_ratio).mean()
                    if kl.item() > .02:
                        stop_ppo = True
                        break
                    policy_loss = -torch.minimum(ratio*adv[idx],ratio.clamp(.8,1.2)*adv[idx]).mean()
                    loss = policy_loss+.5*(critic(obs[idx])-returns[idx]).square().mean()
                    loss += .05*release_guidance_loss(obs[idx],actor(obs[idx]))
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Nonfinite PPO loss')
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(list(actor.parameters())+list(critic.parameters()), .5, error_if_nonfinite=True)
                    optimizer.step()
                    loss_total += loss.item()
                    kl_total += kl.item()
                    count += 1
                if stop_ppo:
                    break
            update += 1
            record = {'update':update,'steps':update*args.rollout*args.num_envs,
                      'loss':loss_total/max(count,1),'kl':kl_total/max(count,1),
                      'minibatches':count,'std':std,'elapsed_s':round(time.monotonic()-start,2)}
            if update % args.eval_every == 0 or update == args.updates:
                metrics = evaluate(actor, validation_seeds, args.eval_envs)
                record['validation'] = metrics
                record['score'] = score(metrics)
                record['eligible'] = eligible_for_selection(metrics,baseline)
                if record['eligible'] and record['score'] > best:
                    best = record['score']
                    save_checkpoint(run/'best.pt',actor,critic,optimizer,env,update,best,config)
            record['best_score'] = best
            with (run/'metrics.jsonl').open('a',encoding='utf-8') as stream:
                stream.write(json.dumps(record,allow_nan=False)+'\n')
            print(json.dumps(record),flush=True)
            atomic_json(run/'status.json', {'status':'running',**record})
            if update % args.save_every == 0:
                save_checkpoint(run/'last.pt',actor,critic,optimizer,env,update,best,config)
    except KeyboardInterrupt:
        reason = 'interrupted'
    except Exception as exc:
        # Do not overwrite a known-good checkpoint with potentially invalid state.
        atomic_json(run/'status.json', {'status':'failed','update':update,'error':repr(exc)})
        raise
    save_checkpoint(run/'last.pt',actor,critic,optimizer,env,update,best,config)
    if reason == 'completed':
        selected = torch.load(run/'best.pt', map_location='cpu', weights_only=True)
        actor.load_state_dict(selected['actor'])
        try:
            if args.final_holdout:
                holdout = evaluate(actor,[20260906],args.eval_envs*2)
                baseline_actor = load_teacher(args.teacher)
                baseline_holdout = evaluate(baseline_actor,[20260906],args.eval_envs*2)
                atomic_json(run/'holdout.json',{'best':holdout,'baseline':baseline_holdout,
                                              'best_update':selected['update']})
            export_candidate(actor,run/'candidate.onnx')
        except Exception as exc:
            atomic_json(run/'status.json',{'status':'final_validation_failed',
                                          'update':update,'error':repr(exc)})
            raise
    atomic_json(run/'status.json',{'status':reason,'update':update,'best_score':best})
    print(json.dumps({'status':reason,'update':update,'best_score':best}),flush=True)


def export_candidate(actor, path):
    import onnx
    import onnxruntime as ort
    actor.eval()
    obs = GraspEnv(32,seed=918,noise=0).obs()
    torch.onnx.export(actor,obs[:1],str(path),input_names=['obs'],output_names=['action'],
                      dynamic_axes={'obs':{0:'batch'},'action':{0:'batch'}},opset_version=17,dynamo=False)
    onnx.checker.check_model(onnx.load(path))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path),sess_options=options,providers=['CPUExecutionProvider'])
    with torch.no_grad():
        error = np.abs(session.run(None,{'obs':obs.numpy()})[0]-actor(obs).numpy()).max()
    if error > 1e-5:
        raise ValueError(f'Export parity failed: {error}')
    atomic_json(path.with_suffix('.validation.json'),{'max_abs_error':float(error),
                'deployed':False,'task':'kinematic surrogate only'})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--teacher', required=True)
    p.add_argument('--run-dir', required=True)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--updates',type=int,default=500)
    p.add_argument('--num-envs',type=int,default=64)
    p.add_argument('--rollout',type=int,default=64)
    p.add_argument('--batch-size',type=int,default=512)
    p.add_argument('--ppo-epochs',type=int,default=4)
    p.add_argument('--lr',type=float,default=1e-5)
    p.add_argument('--noise',type=float,default=1.)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--eval-envs',type=int,default=64)
    p.add_argument('--eval-every',type=int,default=20)
    p.add_argument('--save-every',type=int,default=10)
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--max-minutes',type=float,default=120.)
    p.add_argument('--final-holdout',action='store_true',help='Evaluate untouched holdout only for final run')
    args = p.parse_args()
    for k in ('updates','num_envs','rollout','batch_size','ppo_epochs','eval_envs','eval_every','save_every','threads'):
        if getattr(args,k) < 1:
            p.error(k+' must be positive')
    if not 0 <= args.noise <= 1 or args.lr <= 0 or args.max_minutes <= 0:
        p.error('Invalid noise/lr/time budget')
    train(args)


if __name__ == '__main__':
    main()
