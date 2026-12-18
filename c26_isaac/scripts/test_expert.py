#!/usr/bin/env python3
"""Test rule-based expert controller in Isaac Sim."""
import os
import sys
import math
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

NUM_RAYS = 60


def expert_controller(obs, num_rays=NUM_RAYS):
    """Rule-based expert: go to goal, avoid obstacles."""
    lidar = obs[:num_rays]
    yaw = obs[num_rays + 2]
    goal_dx = obs[num_rays + 6]
    goal_dy = obs[num_rays + 7]
    goal_dist = obs[num_rays + 8]

    # Goal direction in world frame
    goal_yaw = math.atan2(goal_dy, goal_dx)
    yaw_err = goal_yaw - yaw
    yaw_err = math.atan2(math.sin(yaw_err), math.cos(yaw_err))

    # Speed: scale for the 1.5x velocity factor
    speed = min(0.8, goal_dist / 0.5)

    # Velocity in WORLD frame (not local frame!)
    vx = math.cos(goal_yaw) * speed
    vy = math.sin(goal_yaw) * speed
    omega = max(-0.5, min(0.5, yaw_err * 1.5))

    # Obstacle avoidance
    front_half = num_rays // 6
    center = num_rays // 2
    front = []
    for j in range(-front_half, front_half + 1):
        front.append(lidar[(center + j) % num_rays])
    min_front = min(front)

    if min_front < 0.6:
        left_sector = lidar[num_rays * 2 // 3:]
        right_sector = lidar[:num_rays // 3]
        left_mean = np.mean(left_sector)
        right_mean = np.mean(right_sector)
        if left_mean > right_mean:
            omega = 0.4
        else:
            omega = -0.4
        vx *= 0.3
        vy *= 0.3

    return np.array([vx, vy, omega], dtype=np.float32)


def test():
    from env.parallel_nav_env import ParallelNavEnv

    num_envs = 4
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}', flush=True)

    raw_env = ParallelNavEnv(
        num_envs=num_envs, num_rays=NUM_RAYS, max_range=10.0,
        dt=0.05, max_steps=100, goal_range=0.5,
        difficulty=0.0, env_spacing=25.0, headless=True,
    )
    print(f'Env created: obs_dim={raw_env.obs_dim}', flush=True)

    # Patch for fixed goals at 0.4m
    original_reset_env = raw_env._reset_env
    directions = [0, np.pi/2, np.pi, 3*np.pi/2]

    def patched_reset_env(env_idx):
        original_reset_env(env_idx)
        ox, oy = raw_env.env_origins[env_idx]
        r = 0.4
        raw_env.goals[env_idx] = [ox + r * np.cos(directions[env_idx]),
                                   oy + r * np.sin(directions[env_idx])]
        goal_rel = raw_env.goals[env_idx] - np.array([ox, oy])
        raw_env.prev_dists[env_idx] = np.linalg.norm(np.array([0.0, 0.0]) - goal_rel)
    raw_env._reset_env = patched_reset_env

    for i in range(num_envs):
        ox, oy = raw_env.env_origins[i]
        raw_env.goals[i] = [ox + 0.4 * np.cos(directions[i]),
                             oy + 0.4 * np.sin(directions[i])]

    print(f'Goals at 0.4m in 4 directions', flush=True)

    obs, _ = raw_env.reset()
    print(f'\nRunning 50 steps with expert controller...', flush=True)

    for step in range(50):
        # Use expert controller for each env
        actions = np.zeros((num_envs, 3), dtype=np.float32)
        for i in range(num_envs):
            obs_np = obs[i].cpu().numpy()
            actions[i] = expert_controller(obs_np)

        actions_tensor = torch.from_numpy(actions).to(device)
        next_obs, rewards, terminated, truncated, info = raw_env.step(actions_tensor)

        if step % 5 == 0:
            for i in range(num_envs):
                pos = next_obs[i, NUM_RAYS:NUM_RAYS+2].cpu().numpy()
                ox, oy = raw_env.env_origins[i]
                goal_rel = raw_env.goals[i] - np.array([ox, oy])
                dist = np.linalg.norm(pos - goal_rel)
                vel = next_obs[i, NUM_RAYS+3:NUM_RAYS+5].cpu().numpy()
                print(f'Step {step} Env {i}: pos={pos}, dist={dist:.3f}, vel={vel}', flush=True)

        obs = next_obs

    raw_env.close()


if __name__ == '__main__':
    test()
