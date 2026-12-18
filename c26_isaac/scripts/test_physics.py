#!/usr/bin/env python3
"""Test physics: move robot directly toward goal."""
import os
import sys
import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test():
    from env.parallel_nav_env import ParallelNavEnv

    num_envs = 4
    num_rays = 60
    print('Testing physics...', flush=True)

    # Create env
    raw_env = ParallelNavEnv(
        num_envs=num_envs, num_rays=num_rays, max_range=10.0,
        dt=0.05, max_steps=100, goal_range=0.3,
        difficulty=0.0, env_spacing=25.0, headless=True,
    )
    print(f'Env created', flush=True)

    # Patch _reset_env to use fixed 0.3m goal
    original_reset_env = raw_env._reset_env
    def patched_reset_env(env_idx):
        original_reset_env(env_idx)
        ox, oy = raw_env.env_origins[env_idx]
        angle = raw_env._rng.uniform(0, 2 * np.pi)
        r = 0.3
        raw_env.goals[env_idx] = [ox + r * np.cos(angle), oy + r * np.sin(angle)]
        goal_rel = raw_env.goals[env_idx] - np.array([ox, oy])
        raw_env.prev_dists[env_idx] = np.linalg.norm(np.array([0.0, 0.0]) - goal_rel)
    raw_env._reset_env = patched_reset_env

    # Set initial goals
    for i in range(num_envs):
        ox, oy = raw_env.env_origins[i]
        angle = raw_env._rng.uniform(0, 2 * np.pi)
        raw_env.goals[i] = [ox + 0.3 * np.cos(angle), oy + 0.3 * np.sin(angle)]

    # Reset env
    obs, _ = raw_env.reset()
    print(f'Initial obs shape: {obs.shape}', flush=True)

    # Run 50 steps with actions pointing toward goal
    for step in range(50):
        # Get current positions and goals
        actions = np.zeros((num_envs, 3), dtype=np.float32)
        for i in range(num_envs):
            pos = obs[i, num_rays:num_rays+2].cpu().numpy()
            ox, oy = raw_env.env_origins[i]
            goal_rel = raw_env.goals[i] - np.array([ox, oy])
            goal_dir = goal_rel - pos
            goal_dir_norm = goal_dir / (np.linalg.norm(goal_dir) + 1e-6)

            # Set velocity toward goal
            actions[i, 0] = goal_dir_norm[0] * 0.5  # vx
            actions[i, 1] = goal_dir_norm[1] * 0.5  # vy
            actions[i, 2] = 0.0  # omega

            if step % 10 == 0:
                dist = np.linalg.norm(pos - goal_rel)
                print(f'Step {step} Env {i}: pos={pos}, goal={goal_rel}, dist={dist:.3f}, '
                      f'act={actions[i, :2]}', flush=True)

        # Step env
        next_obs, rewards, terminated, truncated, info = raw_env.step(torch.from_numpy(actions))
        dones = ((terminated + truncated) > 0).squeeze(1).cpu().numpy()

        # Check if any env reached goal
        for i in range(num_envs):
            if dones[i]:
                pos = next_obs[i, num_rays:num_rays+2].cpu().numpy()
                ox, oy = raw_env.env_origins[i]
                goal_rel = raw_env.goals[i] - np.array([ox, oy])
                dist = np.linalg.norm(pos - goal_rel)
                print(f'  Env {i} done: dist={dist:.3f}, success={dist < 0.3}', flush=True)

        obs = next_obs

    raw_env.close()
    print('Test complete!', flush=True)


if __name__ == '__main__':
    test()
