#!/usr/bin/env python3
"""Test long-range navigation with waypoint following in Isaac Sim.

Tests the trained model on goals up to 5m away by splitting into waypoints.
Uses stochastic sampling (same as training) since the policy relies on exploration noise.
"""
import os
import sys
import math
import numpy as np
import torch
from torch.distributions import Normal

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_long_range(model_path=None, num_tests=20):
    from env.parallel_nav_env import ParallelNavEnv
    from models.lidar_nav_models import LidarNavActor

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    num_rays = 60

    env = ParallelNavEnv(
        num_envs=1, num_rays=num_rays, max_range=10.0,
        dt=0.05, max_steps=600, goal_range=5.0,
        difficulty=0.5, env_spacing=20.0, headless=False,
    )

    # Load model
    if model_path is None:
        model_path = './checkpoints_isaac/c26_ppo_curriculum.pt'

    obs_space = env.single_observation_space
    act_space = env.single_action_space
    actor = LidarNavActor(obs_space, act_space, device=device,
                          num_rays=num_rays, proprio_dim=9)

    ckpt = torch.load(model_path, map_location=device)
    if 'policy' in ckpt:
        actor.load_state_dict(ckpt['policy'], strict=False)
    actor.to(device)
    actor.eval()

    # Load observation preprocessor stats if available
    preproc = ckpt.get('observation_preprocessor', {})
    obs_mean = None
    obs_var = None
    if 'running_mean' in preproc:
        obs_mean = preproc['running_mean'].to(device).float()
        obs_var = preproc['running_variance'].to(device).float()
        print(f'Loaded preprocessor: mean shape={obs_mean.shape}', flush=True)

    def preprocess_obs(obs):
        """Apply running standard scaler normalization."""
        if obs_mean is not None and obs_var is not None:
            return ((obs.to(device) - obs_mean) / torch.sqrt(obs_var + 1e-8)).float()
        return obs.float()

    def get_action(obs):
        """Get action using stochastic sampling (same as training)."""
        obs_norm = preprocess_obs(obs.to(device))
        with torch.no_grad():
            mean, outputs = actor.compute({"observations": obs_norm}, role="policy")
            log_std = outputs["log_std"]
            log_std = torch.clamp(log_std, min=-5.0, max=2.0)
            dist = Normal(mean, log_std.exp())
            actions = dist.rsample()  # reparameterization trick
            actions = torch.clamp(actions, -1.0, 1.0)
        return actions

    # Initialize environment
    print('Initializing environment...', flush=True)
    obs, _ = env.reset()
    print('Environment ready.', flush=True)

    # Test distances
    distances = [1.0, 2.0, 3.0, 4.0, 5.0]
    results = {d: {'success': 0, 'total': 0, 'final_dist': []} for d in distances}
    waypoint_spacing = 0.6  # meters

    for dist in distances:
        for trial in range(num_tests // len(distances)):
            # Use env's built-in reset to get proper initialization
            obs, _ = env.reset()

            # Set goal at specific distance
            angle = np.random.uniform(0, 2 * math.pi)
            ox, oy = env.env_origins[0]
            goal_x = ox + dist * math.cos(angle)
            goal_y = oy + dist * math.sin(angle)
            env.goals[0] = torch.tensor([goal_x, goal_y])

            # Reset robot to origin
            env.robots[0].set_world_pose(position=np.array([ox, oy, 0.06]))
            env.robots[0].set_linear_velocity(np.zeros(3))
            env.robots[0].set_angular_velocity(np.zeros(3))
            env.world.step(render=False)

            # Generate waypoints
            n_wp = max(2, int(dist / waypoint_spacing) + 1)
            waypoints = []
            for i in range(1, n_wp + 1):
                t = i / n_wp
                wx = ox + (goal_x - ox) * t
                wy = oy + (goal_y - oy) * t
                waypoints.append((wx, wy))

            # Follow waypoints
            arrived = False
            wp_idx = 0

            for step in range(600):
                # Get current waypoint
                if wp_idx >= len(waypoints):
                    wp_idx = len(waypoints) - 1
                wp_x, wp_y = waypoints[wp_idx]

                # Check waypoint arrival
                pos = env.robots[0].get_world_pose()[0]
                wp_dist = math.sqrt((wp_x - pos[0])**2 + (wp_y - pos[1])**2)
                if wp_dist < 0.35 and wp_idx < len(waypoints) - 1:
                    wp_idx += 1
                    wp_x, wp_y = waypoints[wp_idx]

                # Set temporary goal to current waypoint
                env.goals[0] = torch.tensor([wp_x, wp_y])
                goal_rel = env.goals[0] - env._env_origins_t[0]
                env.prev_dists[0] = torch.norm(
                    torch.tensor([pos[0] - ox, pos[1] - oy]) - goal_rel
                )

                # Get obs and run model
                raw_obs = env._get_obs_batch()
                obs_norm = env._normalize_obs(raw_obs)
                actions = get_action(obs_norm)
                act = actions.cpu().numpy().flatten()

                # Debug
                if step % 100 == 0:
                    print(f'  [{dist:.0f}m t{trial}] s={step} pos=({pos[0]:.2f},{pos[1]:.2f}) act=({act[0]:.3f},{act[1]:.3f},{act[2]:.3f})', flush=True)

                # Step env
                next_obs, reward, term, trunc, info = env.step(actions)

                # Check final arrival
                pos = env.robots[0].get_world_pose()[0]
                final_dist = math.sqrt((goal_x - pos[0])**2 + (goal_y - pos[1])**2)
                if final_dist < 0.3:
                    arrived = True
                    break

                if term.item() or trunc.item():
                    break

            pos = env.robots[0].get_world_pose()[0]
            final_dist = math.sqrt((goal_x - pos[0])**2 + (goal_y - pos[1])**2)
            results[dist]['total'] += 1
            results[dist]['final_dist'].append(final_dist)
            if arrived:
                results[dist]['success'] += 1
            print(f'  [{dist:.0f}m t{trial}] final={final_dist:.3f}m {"OK" if arrived else "FAIL"}', flush=True)

    # Print results
    print('\n' + '='*60)
    print('LONG-RANGE NAVIGATION TEST RESULTS')
    print('='*60)
    print(f'{"Distance":>10} {"Success":>10} {"Rate":>8} {"Avg Final Dist":>15}')
    print('-'*60)
    for d in distances:
        r = results[d]
        sr = r['success'] / r['total'] * 100 if r['total'] > 0 else 0
        avg_fd = np.mean(r['final_dist']) if r['final_dist'] else 0
        print(f'{d:>9.1f}m {r["success"]:>5}/{r["total"]:<4} {sr:>7.1f}% {avg_fd:>14.3f}m')
    print('='*60)

    env.close()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default=None)
    parser.add_argument('--tests', type=int, default=20)
    args = parser.parse_args()
    test_long_range(args.model, args.tests)
