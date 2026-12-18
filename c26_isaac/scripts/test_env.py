#!/usr/bin/env python3
"""Test script to verify IsaacNavEnv works."""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_env():
    from env.isaac_nav_env import IsaacNavEnv

    print("Creating environment...")
    env = IsaacNavEnv(headless=True, num_lidar_rays=180)

    print(f"Observation space: {env.observation_space}")
    print(f"Action space: {env.action_space}")

    print("Resetting environment...")
    obs, info = env.reset()
    print(f"Observation shape: {obs.shape}")
    print(f"LiDAR range: [{obs[:180].min():.3f}, {obs[:180].max():.3f}]")
    print(f"Proprioception: {obs[180:]}")

    print("Running 10 random steps...")
    total_reward = 0.0
    for i in range(10):
        action = env.action_space.sample()
        obs, reward, done, truncated, info = env.step(action)
        total_reward += reward
        print(f"  Step {i+1}: reward={reward:.3f}, done={done}")
        if done:
            obs, _ = env.reset()

    print(f"Total reward (10 steps): {total_reward:.3f}")

    # Test models
    import torch
    from models.lidar_nav_models import LidarNavActor, LidarNavCritic

    actor = LidarNavActor(env.observation_space, env.action_space)
    critic = LidarNavCritic(env.observation_space, env.action_space)

    test_obs = torch.randn(1, env.observation_space.shape[0])
    test_action = torch.randn(1, env.action_space.shape[0])

    mean, info = actor({"observations": test_obs})
    print(f"Actor output - mean: {mean.shape}, log_std: {info['log_std'].shape}")

    q, _ = critic({"observations": test_obs, "taken_actions": test_action})
    print(f"Critic output - Q: {q.shape}, value: {q.item():.3f}")

    env.close()
    print("All tests passed!")


if __name__ == "__main__":
    test_env()
