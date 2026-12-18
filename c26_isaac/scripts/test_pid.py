#!/usr/bin/env python3
"""Test PID controller for robot navigation."""
import os
import sys
import math
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_pid():
    from controllers.pid_controller import NavigationController, compute_path
    from env.parallel_nav_env import ParallelNavEnv

    num_envs = 1
    num_rays = 60
    device = 'cpu'
    print(f'Testing PID controller', flush=True)

    # Create env
    raw_env = ParallelNavEnv(
        num_envs=num_envs, num_rays=num_rays, max_range=10.0,
        dt=0.05, max_steps=200, goal_range=0.5,
        difficulty=0.0, env_spacing=25.0, headless=True,
    )
    print(f'Env created: obs_dim={raw_env.obs_dim}', flush=True)

    # Create PID controller
    controller = NavigationController()

    # Test different goal distances
    test_distances = [0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]
    num_trials = 5

    results = {}

    for goal_dist in test_distances:
        print(f'\n{"="*60}', flush=True)
        print(f'Testing goal distance: {goal_dist}m', flush=True)
        print(f'{"="*60}', flush=True)

        successes = 0
        distances_reached = []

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

            # Reset environment
            obs, _ = raw_env.reset()

            # Run PID controller
            controller.reset()
            min_dist = goal_dist

            for step in range(200):
                obs_tensor = obs[0]

                # Parse observation
                pos = obs_tensor[num_rays:num_rays+2].numpy()
                yaw = obs_tensor[num_rays+2].numpy()
                goal_dx = obs_tensor[num_rays+6].numpy()
                goal_dy = obs_tensor[num_rays+7].numpy()

                goal_pos = (pos[0] + goal_dx, pos[1] + goal_dy)

                # Compute action using PID
                action = controller.compute_action(pos, yaw, goal_pos, dt=0.05)

                # Step environment
                action_tensor = np.expand_dims(action, axis=0)
                next_obs, rewards, terminated, truncated, info = raw_env.step(
                    __import__('torch').from_numpy(action_tensor).float()
                )

                # Check distance
                new_pos = next_obs[0, num_rays:num_rays+2].numpy()
                new_goal_dx = next_obs[0, num_rays+6].numpy()
                new_goal_dy = next_obs[0, num_rays+7].numpy()
                new_goal_pos = (new_pos[0] + new_goal_dx, new_pos[1] + new_goal_dy)

                dist = np.linalg.norm(new_pos - new_goal_pos)
                min_dist = min(min_dist, dist)

                # Check if done
                done = (terminated + truncated).item()
                if done:
                    break

                obs = next_obs

            # Check success
            success = min_dist < 0.35
            if success:
                successes += 1
            distances_reached.append(min_dist)

            if trial < 2:
                print(f'  Trial {trial}: {"SUCCESS" if success else "FAIL"} '
                      f'min_dist={min_dist:.3f}m', flush=True)

        success_rate = successes / num_trials
        avg_dist = np.mean(distances_reached)
        results[goal_dist] = {
            'success_rate': success_rate,
            'avg_min_dist': avg_dist,
        }
        print(f'  Success rate: {success_rate:.1%} ({successes}/{num_trials})', flush=True)
        print(f'  Avg min distance: {avg_dist:.3f}m', flush=True)

    # Summary
    print(f'\n{"="*60}', flush=True)
    print(f'SUMMARY', flush=True)
    print(f'{"="*60}', flush=True)

    for goal_dist, result in results.items():
        print(f'  {goal_dist:.2f}m: {result["success_rate"]:.1%} success, '
              f'avg_min_dist={result["avg_min_dist"]:.3f}m', flush=True)

    raw_env.close()


if __name__ == '__main__':
    test_pid()
