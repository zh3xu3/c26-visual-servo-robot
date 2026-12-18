#!/usr/bin/env python3
"""Test model capability across different distances and obstacle settings."""
import os
import sys
import math
import numpy as np
import torch
from torch.distributions import Normal

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_capability(model_path=None):
    from env.parallel_nav_env import ParallelNavEnv
    from models.lidar_nav_models import LidarNavActor

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    num_rays = 60

    if model_path is None:
        model_path = './checkpoints_isaac/c26_ppo_curriculum.pt'

    # Create single environment with max settings
    env = ParallelNavEnv(
        num_envs=1, num_rays=num_rays, max_range=10.0,
        dt=0.05, max_steps=300, goal_range=1.0,
        difficulty=1.0, env_spacing=20.0, headless=True,
    )

    obs_space = env.single_observation_space
    act_space = env.single_action_space
    actor = LidarNavActor(obs_space, act_space, device=device,
                          num_rays=num_rays, proprio_dim=9)

    ckpt = torch.load(model_path, map_location=device)
    if 'policy' in ckpt:
        actor.load_state_dict(ckpt['policy'], strict=False)
    actor.to(device)
    actor.eval()

    # Load preprocessor stats
    preproc = ckpt.get('observation_preprocessor', {})
    obs_mean = preproc.get('running_mean', None)
    obs_var = preproc.get('running_variance', None)
    if obs_mean is not None:
        obs_mean = obs_mean.to(device).float()
        obs_var = obs_var.to(device).float()

    def preprocess_obs(obs):
        if obs_mean is not None and obs_var is not None:
            return ((obs.to(device) - obs_mean) / torch.sqrt(obs_var + 1e-8)).float()
        return obs.float()

    def get_action(obs):
        obs_norm = preprocess_obs(obs)
        with torch.no_grad():
            mean, outputs = actor.compute({"observations": obs_norm}, role="policy")
            log_std = outputs["log_std"]
            log_std = torch.clamp(log_std, min=-5.0, max=2.0)
            dist = Normal(mean, log_std.exp())
            actions = dist.rsample()
            actions = torch.clamp(actions, -1.0, 1.0)
        return actions

    # Test configurations: (distance, difficulty_label, num_tests)
    test_configs = [
        (0.3, "No obstacles", 0.0, 10),
        (0.3, "1-2 obstacles", 0.3, 10),
        (0.5, "No obstacles", 0.0, 10),
        (0.5, "1-2 obstacles", 0.3, 10),
        (0.5, "2 obstacles", 0.5, 10),
        (0.7, "2 obstacles", 0.5, 10),
        (0.7, "3 obstacles", 0.75, 10),
        (1.0, "3 obstacles", 0.75, 10),
        (1.0, "4 obstacles", 1.0, 10),
    ]

    results = []

    for dist, label, difficulty, num_tests in test_configs:
        print(f'Testing: {dist}m, {label} (difficulty={difficulty})', flush=True)

        # Update environment settings
        env.base_goal_range = dist
        env.difficulty = difficulty

        success_count = 0
        for trial in range(num_tests):
            obs, _ = env.reset()

            for step in range(300):
                obs_norm = env._normalize_obs(env._get_obs_batch())
                actions = get_action(obs_norm)
                next_obs, reward, term, trunc, info = env.step(actions)
                obs = next_obs

                if term.item() or trunc.item():
                    break

            # Check if arrived
            pos = env.robots[0].get_world_pose()[0]
            goal = env.goals[0].cpu().numpy()
            final_dist = math.sqrt((goal[0] - pos[0])**2 + (goal[1] - pos[1])**2)
            if final_dist < 0.45:
                success_count += 1

        sr = success_count / num_tests * 100
        results.append({
            'dist': dist,
            'label': label,
            'difficulty': difficulty,
            'success_rate': sr,
            'success': success_count,
            'total': num_tests
        })
        print(f'  Result: {success_count}/{num_tests} = {sr:.0f}%', flush=True)

    env.close()

    # Print summary
    print('\n' + '='*60)
    print('MODEL CAPABILITY SUMMARY')
    print('='*60)
    print(f'{"Distance":>8} {"Obstacles":>15} {"Success":>10} {"Rate":>8}')
    print('-'*60)
    for r in results:
        print(f'{r["dist"]:>7.1f}m {r["label"]:>15} {r["success"]:>5}/{r["total"]:<4} {r["success_rate"]:>7.0f}%')
    print('='*60)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default=None)
    args = parser.parse_args()
    test_capability(args.model)
