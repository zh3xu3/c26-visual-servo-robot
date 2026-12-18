#!/usr/bin/env python3
"""100㎡ (10m×10m) navigation test using ParallelNavEnv.

Tests waypoint-based long-distance navigation with the trained model.

Usage:
    python scripts/test_100sqm.py
    python scripts/test_100sqm.py --goal 8 8
    python scripts/test_100sqm.py --all
"""
import os
import sys
import math
import time
import argparse
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def generate_waypoints(start_x, start_y, goal_x, goal_y, spacing=0.6):
    """Generate evenly-spaced waypoints from start to goal."""
    dx = goal_x - start_x
    dy = goal_y - start_y
    dist = math.sqrt(dx**2 + dy**2)
    if dist < spacing:
        return [(goal_x, goal_y)]
    n_wp = max(2, int(dist / spacing) + 1)
    wps = []
    for i in range(1, n_wp + 1):
        t = min(1.0, i / n_wp)
        wps.append((start_x + dx * t, start_y + dy * t))
    wps[-1] = (goal_x, goal_y)
    return wps


def run_test(goal_x=5.0, goal_y=5.0, model_path=None, max_steps=2000):
    """Run a single 100㎡ navigation test."""
    from env.parallel_nav_env import ParallelNavEnv
    from models.lidar_nav_models import LidarNavActor
    from gymnasium import spaces

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    num_rays = 60
    proprio_dim = 9

    # Create single env with large spacing
    env = ParallelNavEnv(
        num_envs=1, num_rays=num_rays, max_range=10.0,
        dt=0.05, max_steps=max_steps, goal_range=10.0,
        difficulty=0.0, env_spacing=25.0, headless=True,
    )

    # Load model
    obs_dim = num_rays + proprio_dim
    obs_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)
    act_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)

    actor = LidarNavActor(obs_space, act_space, device=device,
                          num_rays=num_rays, proprio_dim=proprio_dim)
    if model_path is None:
        model_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                  'checkpoints_isaac', 'c26_ppo_curriculum.pt')
    ckpt = torch.load(model_path, map_location='cpu')
    actor.load_state_dict(ckpt['policy'], strict=False)
    actor.to(device)
    actor.eval()
    print(f'Model loaded: {model_path}')

    # Set goal at target position
    ox, oy = env.env_origins[0]
    goal_world_x = ox + goal_x
    goal_world_y = oy + goal_y
    env.goals[0] = torch.tensor([goal_world_x, goal_world_y])

    # Reset robot to origin
    env.robots[0].set_world_pose(position=np.array([ox, oy, 0.06]))
    env.robots[0].set_linear_velocity(np.zeros(3))
    env.robots[0].set_angular_velocity(np.zeros(3))
    env.world.step(render=False)

    # Generate waypoints
    waypoints = generate_waypoints(0.0, 0.0, goal_x, goal_y, spacing=0.6)
    total_dist = math.sqrt(goal_x**2 + goal_y**2)

    print(f'\n{"="*60}')
    print(f'100㎡ Navigation Test')
    print(f'Goal: ({goal_x:.1f}, {goal_y:.1f}), Distance: {total_dist:.1f}m')
    print(f'Waypoints: {len(waypoints)}')
    print(f'{"="*60}\n')

    # Navigation loop
    wp_idx = 0
    arrived = False
    trajectory = []
    t_start = time.time()

    # Reset env
    obs, _ = env.reset()
    # Override goal and re-obs
    env.goals[0] = torch.tensor([goal_world_x, goal_world_y])
    env.prev_dists[0] = torch.norm(
        torch.tensor([0.0, 0.0]) - torch.tensor([goal_x, goal_y]))
    obs = env._normalize_obs(env._get_obs_batch())

    for step in range(max_steps):
        # Get current waypoint
        if wp_idx >= len(waypoints):
            wp_idx = len(waypoints) - 1
        wp_x, wp_y = waypoints[wp_idx]
        wp_world_x = ox + wp_x
        wp_world_y = oy + wp_y

        # Temporarily set goal to current waypoint
        env.goals[0] = torch.tensor([wp_world_x, wp_world_y])

        # Check waypoint advancement
        pos = env.robots[0].get_world_pose()[0]
        wp_dist = math.sqrt((wp_world_x - pos[0])**2 + (wp_world_y - pos[1])**2)
        if wp_dist < 0.35 and wp_idx < len(waypoints) - 1:
            wp_idx += 1
            wp_x, wp_y = waypoints[wp_idx]
            wp_world_x = ox + wp_x
            wp_world_y = oy + wp_y
            print(f'  Waypoint {wp_idx}/{len(waypoints)-1}: '
                  f'({wp_x:.2f}, {wp_y:.2f}), dist={wp_dist:.2f}m')

        # Check final arrival
        final_dist = math.sqrt((goal_world_x - pos[0])**2 + (goal_world_y - pos[1])**2)
        if final_dist < 0.3 and not arrived:
            arrived = True
            elapsed = time.time() - t_start
            print(f'\n  ARRIVED! dist={final_dist:.2f}m, steps={step}, time={elapsed:.1f}s')
            break

        # Run model
        obs_tensor = obs.to(device)
        with torch.no_grad():
            output = actor({"observations": obs_tensor})
            if isinstance(output, tuple):
                action = output[0]
            else:
                action = output.mean
        act = action.cpu().numpy().flatten()

        # Step environment
        next_obs, rewards, terminated, truncated, info = env.step(
            torch.tensor([act]))
        obs = next_obs

        # Record trajectory
        trajectory.append((float(pos[0]) - ox, float(pos[1]) - oy))

        # Print progress
        if step % 100 == 0:
            speed = math.sqrt(act[0]**2 + act[1]**2) * 1.5
            print(f'Step {step:4d} | pos=({pos[0]-ox:.2f},{pos[1]-oy:.2f}) | '
                  f'wp={wp_idx}/{len(waypoints)-1} | wp_dist={wp_dist:.2f}m | '
                  f'final={final_dist:.2f}m | speed={speed:.2f}m/s')

        # Check if episode ended
        if terminated.item() or truncated.item():
            if not arrived:
                print(f'  Episode ended at step {step}, final_dist={final_dist:.2f}m')
            break

    if not arrived:
        elapsed = time.time() - t_start
        pos = env.robots[0].get_world_pose()[0]
        final_dist = math.sqrt((goal_world_x - pos[0])**2 + (goal_world_y - pos[1])**2)
        print(f'\n  TIMEOUT after {max_steps} steps, {elapsed:.1f}s')
        print(f'  Final distance: {final_dist:.2f}m')

    env.close()
    return arrived, final_dist


def main():
    parser = argparse.ArgumentParser(description='100㎡ navigation test')
    parser.add_argument('--goal', type=float, nargs=2, default=[5.0, 5.0],
                        help='Goal position (x, y)')
    parser.add_argument('--model', type=str, default=None,
                        help='Path to model checkpoint')
    parser.add_argument('--max-steps', type=int, default=2000,
                        help='Maximum steps per test')
    parser.add_argument('--all', action='store_true',
                        help='Run all 4 test scenarios')
    args = parser.parse_args()

    if args.all:
        test_goals = [
            (3.0, 3.0, 'Near (3,3)'),
            (7.0, 2.0, 'Mid (7,2)'),
            (2.0, 8.0, 'Far (2,8)'),
            (8.0, 8.0, 'Diagonal (8,8)'),
        ]
        print('Running all test scenarios...\n')
        results = []
        for gx, gy, name in test_goals:
            print(f'\n--- {name} ---')
            arrived, dist = run_test(gx, gy, args.model, args.max_steps)
            results.append((name, arrived, dist))

        print(f'\n{"="*60}')
        print('SUMMARY')
        print(f'{"="*60}')
        for name, arrived, dist in results:
            status = 'PASS' if arrived else 'FAIL'
            print(f'  {name}: {status} (final dist: {dist:.2f}m)')
        print(f'{"="*60}')
    else:
        run_test(args.goal[0], args.goal[1], args.model, args.max_steps)


if __name__ == '__main__':
    main()
