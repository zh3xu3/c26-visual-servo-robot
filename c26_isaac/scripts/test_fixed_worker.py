#!/usr/bin/env python3
"""Test fixed Worker at various distances."""
import os, sys, math, torch, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def test():
    from models.lidar_nav_models import LidarNavActor
    from env.parallel_nav_env import ParallelNavEnv
    from env.hierarchical_nav_env import WorkerWrapper
    from gymnasium import spaces

    num_envs = 8
    num_rays = 60
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}', flush=True)

    raw_env = ParallelNavEnv(
        num_envs=num_envs, num_rays=num_rays, max_range=10.0,
        dt=0.05, max_steps=100, goal_range=0.5,
        difficulty=0.0, env_spacing=15.0, headless=True,
    )

    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    worker_ckpt = os.path.join(base_dir, 'checkpoints_isaac', 'c26_ppo_curriculum.pt')

    obs_space = raw_env.single_observation_space
    act_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
    worker_model = LidarNavActor(obs_space, act_space, device=device,
                                 num_rays=num_rays, proprio_dim=10)
    ckpt = torch.load(worker_ckpt, map_location=device)
    if isinstance(ckpt, dict) and 'policy' in ckpt:
        worker_model.load_state_dict(ckpt['policy'])
    else:
        worker_model.load_state_dict(ckpt)
    worker_model.to(device)
    worker_model.eval()

    wrapper = WorkerWrapper(worker_model).to(device)
    wrapper.eval()
    jit_worker = torch.jit.trace(wrapper, torch.zeros(1, 70, device=device))
    jit_worker = torch.jit.optimize_for_inference(jit_worker)

    original_reset = raw_env._reset_env

    test_distances = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]
    arrival_threshold = 0.45

    print(f'\n{"="*60}', flush=True)
    print(f'Fixed Worker Test (threshold={arrival_threshold}m)', flush=True)
    print(f'{"="*60}', flush=True)

    for target_dist in test_distances:
        def make_reset(dist):
            def patched_reset(env_idx):
                original_reset(env_idx)
                ox, oy = raw_env.env_origins[env_idx]
                angle = raw_env._rng.uniform(0, 2 * math.pi)
                raw_env.goals[env_idx] = torch.tensor([
                    ox + dist * math.cos(angle),
                    oy + dist * math.sin(angle)
                ])
                goal_rel = raw_env.goals[env_idx] - raw_env._env_origins_t[env_idx]
                raw_env.prev_dists[env_idx] = torch.norm(torch.tensor([0.0, 0.0]) - goal_rel)
            return patched_reset

        raw_env._reset_env = make_reset(target_dist)
        obs, _ = raw_env.reset()

        success = 0
        total = 0
        final_dists = []

        for step in range(50):
            with torch.no_grad():
                action = jit_worker(obs.to(device))
            obs, reward, term, trunc, info = raw_env.step(action.cpu().numpy())

            done_mask = ((term + trunc).squeeze(1) > 0).numpy()
            if done_mask.any():
                for i in range(num_envs):
                    if done_mask[i]:
                        pos = obs[i, num_rays:num_rays+2].cpu().numpy()
                        ox, oy = raw_env.env_origins[i]
                        goal_rel = raw_env.goals[i].cpu().numpy() - np.array([ox, oy])
                        dist = np.linalg.norm(pos - goal_rel)
                        final_dists.append(dist)
                        if dist < arrival_threshold:
                            success += 1
                        total += 1

        sr = success / total if total > 0 else 0
        avg_err = np.mean(final_dists) if final_dists else 0
        print(f'{target_dist:.2f}m: {sr:.0%} ({success}/{total}), avg_err={avg_err:.3f}m', flush=True)

    raw_env.close()
    print('\nDone.', flush=True)

if __name__ == '__main__':
    test()
