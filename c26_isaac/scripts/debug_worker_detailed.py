#!/usr/bin/env python3
"""Detailed Worker debugging: action statistics at various distances."""
import os
import sys
import math
import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def debug():
    from models.lidar_nav_models import LidarNavActor
    from env.parallel_nav_env import ParallelNavEnv
    from gymnasium import spaces

    num_envs = 8
    num_rays = 60
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}', flush=True)

    # Create environment
    raw_env = ParallelNavEnv(
        num_envs=num_envs, num_rays=num_rays, max_range=10.0,
        dt=0.05, max_steps=100, goal_range=0.5,
        difficulty=0.0, env_spacing=15.0, headless=True,
    )

    # Load Worker
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    worker_ckpt = os.path.join(base_dir, 'checkpoints_isaac', 'c26_ppo_curriculum.pt')
    obs_space = raw_env.single_observation_space
    act_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
    worker_model = LidarNavActor(obs_space, act_space, device=device,
                                 num_rays=num_rays, proprio_dim=9)
    ckpt = torch.load(worker_ckpt, map_location=device)
    if isinstance(ckpt, dict) and 'policy' in ckpt:
        worker_model.load_state_dict(ckpt['policy'])
    else:
        worker_model.load_state_dict(ckpt)
    worker_model.to(device)
    worker_model.eval()

    # Test distances
    test_distances = [0.10, 0.15, 0.20, 0.25, 0.30]
    original_reset = raw_env._reset_env

    print(f'\n{"="*80}', flush=True)
    print(f'Worker Debug: Action Statistics at Various Distances', flush=True)
    print(f'{"="*80}', flush=True)

    results = []

    for target_dist in test_distances:
        # Set up reset for this distance
        def make_reset(dist):
            def patched_reset(env_idx):
                original_reset(env_idx)
                ox, oy = raw_env.env_origins[env_idx]
                angle = raw_env._rng.uniform(0, 2 * math.pi)
                raw_env.goals[env_idx] = torch.tensor([
                    ox + dist * math.cos(angle),
                    oy + dist * math.sin(angle)
                ])
                goal_rel = raw_env.goals[env_idx] - raw_env._env_origins_t[env_idx]
                raw_env.prev_dists[env_idx] = torch.norm(torch.tensor([0.0, 0.0]) - goal_rel)
            return patched_reset

        raw_env._reset_env = make_reset(target_dist)
        obs, _ = raw_env.reset()

        # Collect statistics over 50 steps
        action_means = []
        action_stds = []
        distances = []
        velocities = []
        goal_signals = []

        for step in range(50):
            obs_tensor = obs.to(device)

            # Get raw action (before tanh)
            with torch.no_grad():
                # Forward through the model to get raw output
                lidar = obs_tensor[:, :num_rays]
                proprio = obs_tensor[:, num_rays:]
                l = worker_model.lidar_enc(lidar)
                p = worker_model.proprio_enc(proprio)
                x = torch.cat([l, p], dim=-1)
                x = worker_model.shared(x)
                raw_mean = worker_model.mean_layer(x)
                raw_action = torch.tanh(raw_mean)

            # Record statistics
            action_means.append(raw_action.mean(dim=0).cpu().numpy())
            action_stds.append(raw_action.std(dim=0).cpu().numpy())

            # Get current distance to goal
            pos = obs[:, num_rays:num_rays+2].numpy()
            goal_rel = raw_env.goals.numpy() - raw_env._env_origins_t.numpy()
            dists = np.linalg.norm(pos - goal_rel, axis=1)
            distances.append(dists.mean())

            # Get velocity
            vel = obs[:, num_rays+3:num_rays+5].numpy()
            velocities.append(np.linalg.norm(vel, axis=1).mean())

            # Get goal signal strength (normalized)
            goal_dx = obs[:, num_rays+6].numpy()
            goal_dy = obs[:, num_rays+7].numpy()
            goal_dist = obs[:, num_rays+8].numpy()
            goal_signals.append(np.sqrt(goal_dx**2 + goal_dy**2).mean())

            # Step environment
            action_np = raw_action.cpu().numpy()
            obs, reward, term, trunc, info = raw_env.step(action_np)

        # Compute summary statistics
        action_means = np.array(action_means)
        action_stds = np.array(action_stds)
        distances = np.array(distances)
        velocities = np.array(velocities)
        goal_signals = np.array(goal_signals)

        results.append({
            'target_dist': target_dist,
            'action_mean': action_means.mean(axis=0),
            'action_std': action_stds.mean(axis=0),
            'final_dist': distances[-1],
            'avg_dist': distances.mean(),
            'avg_velocity': velocities.mean(),
            'avg_goal_signal': goal_signals.mean(),
            'dist_trajectory': distances,
        })

        print(f'\n--- Target Distance: {target_dist:.2f}m ---', flush=True)
        print(f'  Action mean (x,y,rot): [{action_means.mean(axis=0)[0]:.3f}, {action_means.mean(axis=0)[1]:.3f}, {action_means.mean(axis=0)[2]:.3f}]', flush=True)
        print(f'  Action std  (x,y,rot): [{action_stds.mean(axis=0)[0]:.3f}, {action_stds.mean(axis=0)[1]:.3f}, {action_stds.mean(axis=0)[2]:.3f}]', flush=True)
        print(f'  Initial distance: {distances[0]:.3f}m', flush=True)
        print(f'  Final distance:   {distances[-1]:.3f}m', flush=True)
        print(f'  Avg velocity:     {velocities.mean():.3f} m/s', flush=True)
        print(f'  Goal signal:      {goal_signals.mean():.4f} (normalized)', flush=True)
        print(f'  Goal signal raw:  {goal_signals.mean() * 10.0:.4f}m (actual)', flush=True)

    # Summary table
    print(f'\n{"="*80}', flush=True)
    print(f'Summary Table', flush=True)
    print(f'{"="*80}', flush=True)
    print(f'{"Target":>8} | {"Init Dist":>10} | {"Final Dist":>11} | {"Avg Vel":>8} | {"Goal Signal":>12} | {"Action X":>9} | {"Action Y":>9}', flush=True)
    print(f'{"-"*8}-+-{"-"*10}-+-{"-"*11}-+-{"-"*8}-+-{"-"*12}-+-{"-"*9}-+-{"-"*9}', flush=True)

    for r in results:
        print(f'{r["target_dist"]:>7.2f}m | {r["dist_trajectory"][0]:>9.3f}m | {r["final_dist"]:>10.3f}m | {r["avg_velocity"]:>7.3f} | {r["avg_goal_signal"]:>11.4f} | {r["action_mean"][0]:>8.3f} | {r["action_mean"][1]:>8.3f}', flush=True)

    # Analysis
    print(f'\n{"="*80}', flush=True)
    print(f'Root Cause Analysis', flush=True)
    print(f'{"="*80}', flush=True)

    print(f'\n1. Goal Signal Strength:', flush=True)
    for r in results:
        print(f'   {r["target_dist"]:.2f}m: {r["avg_goal_signal"]:.4f} (normalized), {r["avg_goal_signal"]*10:.4f}m (raw)', flush=True)

    print(f'\n2. Action Magnitude vs Goal Distance:', flush=True)
    for r in results:
        action_mag = np.linalg.norm(r["action_mean"][:2])
        print(f'   {r["target_dist"]:.2f}m: action_mag={action_mag:.3f}, final_dist={r["final_dist"]:.3f}m', flush=True)

    print(f'\n3. Distance Convergence:', flush=True)
    for r in results:
        convergence = r["dist_trajectory"][0] - r["final_dist"]
        print(f'   {r["target_dist"]:.2f}m: converged {convergence:.3f}m ({convergence/r["target_dist"]*100:.1f}%)', flush=True)

    raw_env.close()
    print('\nDone.', flush=True)


if __name__ == '__main__':
    debug()
