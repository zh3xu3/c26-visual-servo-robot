#!/usr/bin/env python3
"""Test if velocity commands are applied correctly in Isaac Sim."""
import os
import sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test():
    from env.parallel_nav_env import ParallelNavEnv

    num_envs = 1
    num_rays = 60
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}', flush=True)

    raw_env = ParallelNavEnv(
        num_envs=num_envs, num_rays=num_rays, max_range=10.0,
        dt=0.05, max_steps=100, goal_range=0.5,
        difficulty=0.0, env_spacing=25.0, headless=True,
    )
    print(f'Env created', flush=True)

    obs, _ = raw_env.reset()

    # Test constant velocity command
    print(f'\nTesting constant velocity (1, 0, 0) for 20 steps...', flush=True)
    for step in range(20):
        # Constant action: move in +x direction
        actions = torch.tensor([[1.0, 0.0, 0.0]], device=device)
        next_obs, rewards, terminated, truncated, info = raw_env.step(actions)

        pos = next_obs[0, num_rays:num_rays+2].cpu().numpy()
        vel = next_obs[0, num_rays+3:num_rays+5].cpu().numpy()
        print(f'Step {step}: pos={pos}, vel={vel}', flush=True)

        obs = next_obs

    # Test constant velocity in +y direction
    print(f'\nTesting constant velocity (0, 1, 0) for 20 steps...', flush=True)
    for step in range(20):
        actions = torch.tensor([[0.0, 1.0, 0.0]], device=device)
        next_obs, rewards, terminated, truncated, info = raw_env.step(actions)

        pos = next_obs[0, num_rays:num_rays+2].cpu().numpy()
        vel = next_obs[0, num_rays+3:num_rays+5].cpu().numpy()
        print(f'Step {step}: pos={pos}, vel={vel}', flush=True)

        obs = next_obs

    raw_env.close()


if __name__ == '__main__':
    test()
