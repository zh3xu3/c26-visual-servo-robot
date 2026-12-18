#!/usr/bin/env python3
"""Quick Worker capability test with debug output."""
import os
import sys
import math
import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test():
    from models.lidar_nav_models import LidarNavActor
    from env.parallel_nav_env import ParallelNavEnv
    from gymnasium import spaces

    num_envs = 4  # fewer for debug
    num_rays = 60
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}', flush=True)

    # Create environment
    raw_env = ParallelNavEnv(
        num_envs=num_envs, num_rays=num_rays, max_range=10.0,
        dt=0.05, max_steps=100, goal_range=0.5,
        difficulty=0.0, env_spacing=15.0, headless=True,
    )

    # Load Worker
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    worker_ckpt = os.path.join(base_dir, 'checkpoints_isaac', 'c26_ppo_curriculum.pt')
    obs_space = raw_env.single_observation_space
    act_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
    worker_model = LidarNavActor(obs_space, act_space, device=device,
                                 num_rays=num_rays, proprio_dim=9)
    ckpt = torch.load(worker_ckpt, map_location=device)
    if isinstance(ckpt, dict) and 'policy' in ckpt:
        worker_model.load_state_dict(ckpt['policy'])
    else:
        worker_model.load_state_dict(ckpt)
    worker_model.to(device)
    worker_model.eval()

    # Test single distance: 0.20m
    target_dist = 0.20
    original_reset = raw_env._reset_env

    def patched_reset(env_idx):
        original_reset(env_idx)
        ox, oy = raw_env.env_origins[env_idx]
        angle = raw_env._rng.uniform(0, 2 * math.pi)
        raw_env.goals[env_idx] = torch.tensor([
            ox + target_dist * math.cos(angle),
            oy + target_dist * math.sin(angle)
        ])
        goal_rel = raw_env.goals[env_idx] - raw_env._env_origins_t[env_idx]
        raw_env.prev_dists[env_idx] = torch.norm(torch.tensor([0.0, 0.0]) - goal_rel)

    raw_env._reset_env = patched_reset
    obs, _ = raw_env.reset()

    print(f'\n=== Debug: target={target_dist}m ===', flush=True)
    print(f'obs shape: {obs.shape}', flush=True)
    print(f'obs[0, :5] (lidar): {obs[0, :5].numpy()}', flush=True)
    print(f'obs[0, {num_rays}:{num_rays+9}] (proprio): {obs[0, num_rays:num_rays+9].numpy()}', flush=True)

    # Run 5 steps and print debug info
    for step in range(5):
        obs_tensor = obs.to(device)
        with torch.no_grad():
            raw_action, _ = worker_model({'observations': obs_tensor, 'states': obs_tensor})
            action = torch.tanh(raw_action)  # Apply tanh like WorkerWrapper

        print(f'\nStep {step}:', flush=True)
        print(f'  action[0]: {action[0].cpu().numpy()}', flush=True)

        obs, reward, term, trunc, info = raw_env.step(action.cpu().numpy())

        # Check position
        pos = obs[0, num_rays:num_rays+2].cpu().numpy()
        ox, oy = raw_env.env_origins[0]
        goal_rel = raw_env.goals[0].cpu().numpy() - np.array([ox, oy])
        dist = np.linalg.norm(pos - goal_rel)
        print(f'  pos: {pos}, goal_rel: {goal_rel}, dist: {dist:.3f}m', flush=True)

    raw_env.close()
    print('Done.', flush=True)


if __name__ == '__main__':
    test()
