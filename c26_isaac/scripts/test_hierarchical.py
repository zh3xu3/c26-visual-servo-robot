#!/usr/bin/env python3
"""Test hierarchical policy: Manager + frozen Worker end-to-end evaluation."""
import os
import sys
import math
import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test():
    from models.lidar_nav_models import LidarNavActor
    from env.parallel_nav_env import ParallelNavEnv
    from env.hierarchical_nav_env import HierarchicalNavEnv

    num_envs = 8
    num_rays = 60
    proprio_dim = 10  # +1 for heading_error
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}', flush=True)

    # --- Base environment ---
    raw_env = ParallelNavEnv(
        num_envs=num_envs, num_rays=num_rays, max_range=10.0,
        dt=0.05, max_steps=300, goal_range=2.0,
        difficulty=0.3, env_spacing=15.0, headless=True,
    )

    # --- Worker model ---
    worker_ckpt = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                               'checkpoints_isaac', 'c26_ppo_final.onnx')
    if not os.path.exists(worker_ckpt):
        print(f'ERROR: Worker not found: {worker_ckpt}', flush=True)
        return

    # --- Manager model ---
    manager_ckpt = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                'checkpoints_isaac', 'manager_ppo_final.onnx')
    if not os.path.exists(manager_ckpt):
        print(f'ERROR: Manager not found: {manager_ckpt}', flush=True)
        return

    # --- Hierarchical env ---
    hier_env = HierarchicalNavEnv(
        base_env=raw_env,
        worker_ckpt_path=worker_ckpt,
        subgoal_interval=20,
        subgoal_scale=0.5,
        device=device,
    )

    # --- Load Manager (ONNX) ---
    import onnxruntime as ort
    manager_session = ort.InferenceSession(
        manager_ckpt, providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
    manager_input_name = manager_session.get_inputs()[0].name

    # --- Test at various distances ---
    test_distances = [
        (0.3, 0.5),
        (0.5, 0.7),
        (0.7, 0.9),
        (0.8, 1.0),
        (1.0, 1.2),
        (1.2, 1.5),
    ]

    arrival_threshold = raw_env.reward_coeff.get('arrival_threshold', 0.45)
    num_episodes = 100
    max_steps = 300

    print(f'\n=== Hierarchical Policy Evaluation ===', flush=True)
    print(f'Arrival threshold: {arrival_threshold}m', flush=True)
    print(f'Episodes per distance: {num_episodes}', flush=True)
    print(f'Subgoal interval: {hier_env.K} steps', flush=True)
    print(f'Subgoal scale: {hier_env.subgoal_scale}m', flush=True)

    for min_dist, max_dist in test_distances:
        # Set goal range
        raw_env.set_goal_range(min_dist, max_dist)
        raw_env.difficulty = 0.3

        # Monkey-patch reset for this distance
        def make_reset_env(d_min, d_max):
            def patched_reset_env(env_idx):
                raw_env._original_reset_env(env_idx)
                ox, oy = raw_env.env_origins[env_idx]
                angle = raw_env._rng.uniform(0, 2 * math.pi)
                r = raw_env._rng.uniform(d_min, d_max)
                raw_env.goals[env_idx] = torch.tensor([ox + r * math.cos(angle),
                                                         oy + r * math.sin(angle)])
                goal_rel = raw_env.goals[env_idx] - raw_env._env_origins_t[env_idx]
                raw_env.prev_dists[env_idx] = torch.norm(torch.tensor([0.0, 0.0]) - goal_rel)
            return patched_reset_env

        if not hasattr(raw_env, '_original_reset_env'):
            raw_env._original_reset_env = raw_env._reset_env
        raw_env._reset_env = make_reset_env(min_dist, max_dist)

        # Run episodes
        success_count = 0
        total_count = 0
        collision_count = 0
        timeout_count = 0
        steps_list = []

        obs, _ = hier_env.reset()
        ep_count = 0

        while ep_count < num_episodes:
            obs_tensor = obs.to(device)

            # Manager inference (ONNX)
            obs_np = obs_tensor.cpu().numpy().astype(np.float32)
            subgoal_action = manager_session.run(None, {manager_input_name: obs_np})[0]
            actions = torch.from_numpy(subgoal_action).to(device)

            # Step hierarchical env
            next_obs, rewards, terminated, truncated, info = hier_env.step(actions)
            dones = ((terminated + truncated) > 0).squeeze(1).cpu().numpy()

            for i in range(num_envs):
                if dones[i]:
                    pos = next_obs[i, num_rays:num_rays+2].cpu().numpy()
                    ox, oy = raw_env.env_origins[i]
                    goal_rel = raw_env.goals[i].cpu().numpy() - np.array([ox, oy])
                    dist = np.linalg.norm(pos - goal_rel)
                    arrived = dist < arrival_threshold

                    if arrived:
                        success_count += 1
                    else:
                        # Check if collision or timeout
                        lidar = next_obs[i, :num_rays].cpu().numpy()
                        if lidar.min() < 0.1:
                            collision_count += 1
                        else:
                            timeout_count += 1

                    total_count += 1
                    ep_count += 1

                    if ep_count >= num_episodes:
                        break

            obs = next_obs

        sr = success_count / total_count if total_count > 0 else 0
        print(f'Distance {min_dist}-{max_dist}m: {sr:.0%} ({success_count}/{total_count}), '
              f'collision={collision_count}, timeout={timeout_count}', flush=True)

    hier_env.close()
    print('\nDone.', flush=True)


if __name__ == '__main__':
    test()
