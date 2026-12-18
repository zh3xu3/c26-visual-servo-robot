#!/usr/bin/env python3
"""Test Worker capability using HierarchicalNavEnv (proper way)."""
import os
import sys
import math
import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test():
    from env.parallel_nav_env import ParallelNavEnv
    from env.hierarchical_nav_env import HierarchicalNavEnv

    num_envs = 8
    num_rays = 60
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}', flush=True)

    # Create base environment
    raw_env = ParallelNavEnv(
        num_envs=num_envs, num_rays=num_rays, max_range=10.0,
        dt=0.05, max_steps=200, goal_range=0.5,
        difficulty=0.0, env_spacing=15.0, headless=True,
    )

    # Worker checkpoint
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    worker_ckpt = os.path.join(base_dir, 'checkpoints_isaac', 'c26_ppo_curriculum.pt')

    # Create hierarchical env (this properly wraps the Worker)
    hier_env = HierarchicalNavEnv(
        base_env=raw_env,
        worker_ckpt_path=worker_ckpt,
        subgoal_interval=15,
        subgoal_scale=0.3,
        device=device,
    )

    # Monkey-patch reset for test distances
    original_reset = raw_env._reset_env

    def make_reset(target_dist):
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
        return patched_reset

    # Test: Manager outputs zero action (stay in place), Worker tries to reach goal
    test_distances = [0.10, 0.15, 0.20, 0.25, 0.30]
    arrival_threshold = 0.45

    print(f'\n=== Worker via HierarchicalEnv (threshold={arrival_threshold}m) ===', flush=True)
    print(f'Subgoal interval: {hier_env.K} steps', flush=True)

    for target_dist in test_distances:
        raw_env._reset_env = make_reset(target_dist)

        # Reset
        obs, _ = hier_env.reset()

        # Manager outputs zero action (subgoal at current position)
        # This means Worker should stay in place or move minimally
        zero_action = torch.zeros(num_envs, 2, device=device)

        # Run one Manager step (15 Worker steps)
        next_obs, rewards, terminated, truncated, info = hier_env.step(zero_action)

        # Check results
        dones = ((terminated + truncated) > 0).squeeze(1).cpu().numpy()
        success = 0
        total = 0
        errors = []

        for i in range(num_envs):
            pos = next_obs[i, num_rays:num_rays+2].cpu().numpy()
            ox, oy = raw_env.env_origins[i]
            goal_rel = raw_env.goals[i].cpu().numpy() - np.array([ox, oy])
            dist = np.linalg.norm(pos - goal_rel)
            errors.append(dist)
            if dist < arrival_threshold:
                success += 1
            total += 1

        sr = success / total if total > 0 else 0
        avg_err = np.mean(errors)
        print(f'{target_dist:.2f}m: {sr:.0%} ({success}/{total}), avg_err={avg_err:.3f}m', flush=True)

    # Now test with Manager outputting subgoal toward goal
    print(f'\n=== Manager outputs toward goal (single subgoal) ===', flush=True)

    for target_dist in test_distances:
        raw_env._reset_env = make_reset(target_dist)
        obs, _ = hier_env.reset()

        # Manager outputs subgoal toward goal (normalized)
        # Goal is at target_dist, subgoal_scale=0.3, so action = target_dist / 0.3
        action_val = min(target_dist / 0.3, 1.0)
        action = torch.zeros(num_envs, 2, device=device)
        action[:, 0] = action_val  # move in x direction

        next_obs, rewards, terminated, truncated, info = hier_env.step(action)

        success = 0
        total = 0
        errors = []

        for i in range(num_envs):
            pos = next_obs[i, num_rays:num_rays+2].cpu().numpy()
            ox, oy = raw_env.env_origins[i]
            goal_rel = raw_env.goals[i].cpu().numpy() - np.array([ox, oy])
            dist = np.linalg.norm(pos - goal_rel)
            errors.append(dist)
            if dist < arrival_threshold:
                success += 1
            total += 1

        sr = success / total if total > 0 else 0
        avg_err = np.mean(errors)
        print(f'{target_dist:.2f}m: {sr:.0%} ({success}/{total}), avg_err={avg_err:.3f}m', flush=True)

    hier_env.close()
    print('Done.', flush=True)


if __name__ == '__main__':
    test()
