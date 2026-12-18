#!/usr/bin/env python3
"""Test hybrid controller: RL for decision, PID for execution."""
import os
import sys
import math
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_hybrid():
    from controllers.pid_controller import NavigationController
    from models.lidar_nav_models import LidarNavActor, LidarNavCritic
    from env.parallel_nav_env import ParallelNavEnv
    from skrl.agents.torch.sac import SAC, SAC_CFG
    from skrl.memories.torch import RandomMemory
    from skrl.resources.preprocessors.torch import RunningStandardScaler

    num_envs = 1
    num_rays = 60
    proprio_dim = 9
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Testing hybrid controller', flush=True)

    # Create env
    raw_env = ParallelNavEnv(
        num_envs=num_envs, num_rays=num_rays, max_range=10.0,
        dt=0.05, max_steps=200, goal_range=0.5,
        difficulty=0.0, env_spacing=25.0, headless=True,
    )
    print(f'Env created: obs_dim={raw_env.obs_dim}', flush=True)

    # Create PID controller
    pid_controller = NavigationController()

    # Create RL policy (optional - for comparison)
    rl_policy = None
    checkpoint_path = './checkpoints_isaac/c26_bc_sac_stage4.pt'

    if os.path.exists(checkpoint_path):
        try:
            obs_space = raw_env.single_observation_space
            act_space = raw_env.single_action_space

            actor = LidarNavActor(obs_space, act_space, device=device,
                                  num_rays=num_rays, proprio_dim=proprio_dim)

            # Load checkpoint
            state_dict = torch.load(checkpoint_path, map_location=device)
            actor.load_state_dict(state_dict, strict=False)
            rl_policy = actor
            print(f'Loaded RL policy: {checkpoint_path}', flush=True)
        except Exception as e:
            print(f'RL policy load failed: {e}', flush=True)

    # Test different goal distances
    test_distances = [0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]
    num_trials = 5

    results = {}

    for goal_dist in test_distances:
        print(f'\n{"="*60}', flush=True)
        print(f'Testing goal distance: {goal_dist}m', flush=True)
        print(f'{"="*60}', flush=True)

        pid_successes = 0
        rl_successes = 0
        hybrid_successes = 0

        for trial in range(num_trials):
            # Set goal at specific distance
            angle = np.random.uniform(0, 2 * np.pi)
            ox, oy = raw_env.env_origins[0]

            # Reset robot
            raw_env._reset_env(0)

            # Set goal
            raw_env.goals[0] = [ox + goal_dist * np.cos(angle), oy + goal_dist * np.sin(angle)]
            goal_rel = raw_env.goals[0] - np.array([ox, oy])
            raw_env.prev_dists[0] = np.linalg.norm(np.array([0.0, 0.0]) - goal_rel)

            # Test PID controller
            obs, _ = raw_env.reset()
            pid_controller.reset()
            pid_min_dist = goal_dist

            for step in range(200):
                obs_tensor = obs[0]
                pos = obs_tensor[num_rays:num_rays+2].numpy()
                yaw = obs_tensor[num_rays+2].numpy()
                goal_dx = obs_tensor[num_rays+6].numpy()
                goal_dy = obs_tensor[num_rays+7].numpy()
                goal_pos = (pos[0] + goal_dx, pos[1] + goal_dy)

                action = pid_controller.compute_action(pos, yaw, goal_pos, dt=0.05)
                action_tensor = np.expand_dims(action, axis=0)
                next_obs, rewards, terminated, truncated, info = raw_env.step(
                    torch.from_numpy(action_tensor).float()
                )

                new_pos = next_obs[0, num_rays:num_rays+2].numpy()
                new_goal_dx = next_obs[0, num_rays+6].numpy()
                new_goal_dy = next_obs[0, num_rays+7].numpy()
                new_goal_pos = (new_pos[0] + new_goal_dx, new_pos[1] + new_goal_dy)
                dist = np.linalg.norm(new_pos - new_goal_pos)
                pid_min_dist = min(pid_min_dist, dist)

                done = (terminated + truncated).item()
                if done:
                    break
                obs = next_obs

            if pid_min_dist < 0.35:
                pid_successes += 1

            # Test RL policy (if available)
            if rl_policy is not None:
                obs, _ = raw_env.reset()
                rl_min_dist = goal_dist

                for step in range(200):
                    obs_tensor = obs.to(device)
                    with torch.no_grad():
                        action = rl_policy(obs_tensor)[0].cpu().numpy()

                    next_obs, rewards, terminated, truncated, info = raw_env.step(
                        torch.from_numpy(action).unsqueeze(0)
                    )

                    new_pos = next_obs[0, num_rays:num_rays+2].numpy()
                    new_goal_dx = next_obs[0, num_rays+6].numpy()
                    new_goal_dy = next_obs[0, num_rays+7].numpy()
                    new_goal_pos = (new_pos[0] + new_goal_dx, new_pos[1] + new_goal_dy)
                    dist = np.linalg.norm(new_pos - new_goal_pos)
                    rl_min_dist = min(rl_min_dist, dist)

                    done = (terminated + truncated).item()
                    if done:
                        break
                    obs = next_obs

                if rl_min_dist < 0.35:
                    rl_successes += 1

            # Test hybrid controller (PID for navigation, RL for obstacle avoidance)
            obs, _ = raw_env.reset()
            hybrid_min_dist = goal_dist

            for step in range(200):
                obs_tensor = obs[0]
                pos = obs_tensor[num_rays:num_rays+2].numpy()
                yaw = obs_tensor[num_rays+2].numpy()
                lidar = obs_tensor[:num_rays].numpy()
                goal_dx = obs_tensor[num_rays+6].numpy()
                goal_dy = obs_tensor[num_rays+7].numpy()
                goal_pos = (pos[0] + goal_dx, pos[1] + goal_dy)

                # Check for obstacles
                min_lidar = np.min(lidar)
                if min_lidar < 0.3:  # obstacle close, use RL if available
                    if rl_policy is not None:
                        obs_tensor_device = obs.to(device)
                        with torch.no_grad():
                            action = rl_policy(obs_tensor_device)[0].cpu().numpy()
                    else:
                        # Use PID with obstacle avoidance
                        action = pid_controller.compute_action(pos, yaw, goal_pos, dt=0.05)
                else:
                    # Use PID for normal navigation
                    action = pid_controller.compute_action(pos, yaw, goal_pos, dt=0.05)

                action_tensor = np.expand_dims(action, axis=0)
                next_obs, rewards, terminated, truncated, info = raw_env.step(
                    torch.from_numpy(action_tensor).float()
                )

                new_pos = next_obs[0, num_rays:num_rays+2].numpy()
                new_goal_dx = next_obs[0, num_rays+6].numpy()
                new_goal_dy = next_obs[0, num_rays+7].numpy()
                new_goal_pos = (new_pos[0] + new_goal_dx, new_pos[1] + new_goal_dy)
                dist = np.linalg.norm(new_pos - new_goal_pos)
                hybrid_min_dist = min(hybrid_min_dist, dist)

                done = (terminated + truncated).item()
                if done:
                    break
                obs = next_obs

            if hybrid_min_dist < 0.35:
                hybrid_successes += 1

            if trial < 2:
                print(f'  Trial {trial}: PID={pid_min_dist:.3f}m', flush=True)

        # Store results
        results[goal_dist] = {
            'pid': pid_successes / num_trials,
            'rl': rl_successes / num_trials if rl_policy else None,
            'hybrid': hybrid_successes / num_trials,
        }

        print(f'  PID success: {results[goal_dist]["pid"]:.1%}', flush=True)
        if rl_policy:
            print(f'  RL success: {results[goal_dist]["rl"]:.1%}', flush=True)
        print(f'  Hybrid success: {results[goal_dist]["hybrid"]:.1%}', flush=True)

    # Summary
    print(f'\n{"="*60}', flush=True)
    print(f'SUMMARY', flush=True)
    print(f'{"="*60}', flush=True)

    print(f'{"Distance":<10} {"PID":<10} {"RL":<10} {"Hybrid":<10}', flush=True)
    print(f'{"-"*40}', flush=True)
    for goal_dist, result in results.items():
        rl_str = f'{result["rl"]:.1%}' if result['rl'] is not None else 'N/A'
        print(f'{goal_dist:<10.2f} {result["pid"]:.1%}     {rl_str}     {result["hybrid"]:.1%}', flush=True)

    raw_env.close()


if __name__ == '__main__':
    test_hybrid()
