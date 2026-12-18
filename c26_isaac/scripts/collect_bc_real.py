#!/usr/bin/env python3
"""Collect BC training data from real Isaac Sim environment using PID expert."""
import os
import sys
import math
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

NUM_RAYS = 60
PROPRIO_DIM = 9
OBS_DIM = NUM_RAYS + PROPRIO_DIM
ACTION_DIM = 3


def pid_expert(obs, num_rays=NUM_RAYS):
    """PID expert controller operating on real environment observations.

    Returns action in [-1, 1]^3 (world frame velocity commands).
    Environment scales by 1.5 for linear and 3.0 for angular velocity.
    """
    lidar = obs[:num_rays]
    yaw = obs[num_rays + 2]
    goal_dx = obs[num_rays + 6]
    goal_dy = obs[num_rays + 7]
    goal_dist = obs[num_rays + 8]

    # Goal direction in world frame
    goal_yaw = math.atan2(goal_dy, goal_dx)
    yaw_err = goal_yaw - yaw
    yaw_err = math.atan2(math.sin(yaw_err), math.cos(yaw_err))

    # Speed: proportional to distance, clamped
    speed = min(1.0, 0.3 + goal_dist * 1.5)

    # World frame velocity toward goal
    vx = math.cos(goal_yaw) * speed
    vy = math.sin(goal_yaw) * speed

    # Angular correction
    omega = max(-0.8, min(0.8, yaw_err * 3.0))

    # Obstacle avoidance: check front sector
    front_half = num_rays // 6
    center = num_rays // 2
    front = [lidar[(center + j) % num_rays] for j in range(-front_half, front_half + 1)]
    min_front = min(front)

    if min_front < 0.5:
        left_mean = np.mean(lidar[num_rays * 2 // 3:])
        right_mean = np.mean(lidar[:num_rays // 3])
        omega = 0.6 if left_mean > right_mean else -0.6
        vx *= 0.3
        vy *= 0.3

    return np.array([vx, vy, omega], dtype=np.float32)


def collect_data(num_episodes=500, max_steps=300):
    """Run PID expert in real Isaac Sim, collect (obs, action) pairs.

    Key: add action noise so the robot takes suboptimal paths,
    generating data at various distances from goal (not just near-goal).
    """
    from env.parallel_nav_env import ParallelNavEnv

    num_envs = 8
    rng = np.random.default_rng(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}, Num envs: {num_envs}', flush=True)

    # Wider goal range to get diverse distance distribution
    raw_env = ParallelNavEnv(
        num_envs=num_envs, num_rays=NUM_RAYS, max_range=10.0,
        dt=0.05, max_steps=max_steps, goal_range=2.0,
        difficulty=0.0, env_spacing=15.0, headless=True,
    )

    # Monkey-patch goal range: wider spread (0.3-0.8m) for diverse data
    original_reset = raw_env._reset_env

    def collect_reset(env_idx):
        original_reset(env_idx)
        ox, oy = raw_env.env_origins[env_idx]
        angle = raw_env._rng.uniform(0, 2 * math.pi)
        r = raw_env._rng.uniform(0.3, 0.8)
        raw_env.goals[env_idx] = torch.tensor([ox + r * math.cos(angle), oy + r * math.sin(angle)])
        goal_rel = raw_env.goals[env_idx] - raw_env._env_origins_t[env_idx]
        raw_env.prev_dists[env_idx] = torch.norm(torch.tensor([0.0, 0.0]) - goal_rel)

    raw_env._reset_env = collect_reset

    # Collect data with action noise for diversity
    all_obs = []
    all_actions = []
    total_samples = 0
    episodes_done = 0
    noise_scale = 0.3  # add 30% noise to expert actions

    print(f'Collecting {num_episodes} episodes (noise={noise_scale})...', flush=True)
    obs, _ = raw_env.reset()

    while episodes_done < num_episodes:
        obs_np = obs.cpu().numpy()

        # Expert actions with noise for suboptimal trajectories
        actions = np.array([pid_expert(obs_np[i]) for i in range(num_envs)])
        noise = rng.normal(0, noise_scale, actions.shape).astype(np.float32)
        actions = np.clip(actions + noise, -1.0, 1.0)

        # Store
        all_obs.append(obs_np.copy())
        all_actions.append(actions.copy())
        total_samples += num_envs

        # Step
        next_obs, rewards, terminated, truncated, info = raw_env.step(
            torch.from_numpy(actions)
        )
        dones = ((terminated + truncated) > 0).squeeze(1).cpu().numpy()

        for i in range(num_envs):
            if dones[i]:
                episodes_done += 1

        obs = next_obs

        if episodes_done > 0 and episodes_done % 100 == 0:
            # Check distance distribution
            goal_dists = obs_np[:, 68]
            print(f'  Ep: {episodes_done}/{num_episodes}, Samples: {total_samples}, '
                  f'goal_dist: [{goal_dists.min():.2f}, {goal_dists.max():.2f}, '
                  f'mean={goal_dists.mean():.2f}]', flush=True)

    raw_env.close()

    # Flatten
    all_obs = np.concatenate(all_obs, axis=0).astype(np.float32)
    all_actions = np.concatenate(all_actions, axis=0).astype(np.float32)

    # Subsample if too many
    max_samples = 50000
    if len(all_obs) > max_samples:
        idx = rng.choice(len(all_obs), max_samples, replace=False)
        all_obs = all_obs[idx]
        all_actions = all_actions[idx]

    save_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             'checkpoints_isaac', 'bc_real_data.npz')
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    np.savez(save_path, observations=all_obs, actions=all_actions)
    print(f'\nSaved {len(all_obs)} samples to {save_path}', flush=True)
    print(f'Action stats: mean={all_actions.mean(0)}, std={all_actions.std(0)}', flush=True)
    print(f'Obs range: [{all_obs.min():.2f}, {all_obs.max():.2f}]', flush=True)

    return save_path


if __name__ == '__main__':
    collect_data()
