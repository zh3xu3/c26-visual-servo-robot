#!/usr/bin/env python3
"""Deploy end-to-end navigation policy in Isaac Sim with visualization.

Usage:
    python deploy_e2e.py                          # Use latest checkpoint
    python deploy_e2e.py --checkpoint path/to.pt  # Use specific checkpoint
    python deploy_e2e.py --goal 3.0 2.0           # Set specific goal (x, y) relative to robot
    python deploy_e2e.py --num-envs 4             # Show 4 robots simultaneously
"""
import os
import sys
import math
import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def deploy(checkpoint_path=None, goal_x=3.0, goal_y=2.0, num_envs=1):
    from models.lidar_nav_models import LidarNavActor
    from env.parallel_nav_env import ParallelNavEnv

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    # Create env with visualization (headless=False)
    raw_env = ParallelNavEnv(
        num_envs=num_envs, num_rays=60, max_range=10.0,
        dt=0.05, max_steps=1000, goal_range=5.0,
        difficulty=0.75, env_spacing=20.0, headless=False,  # Show GUI
    )

    # Load policy
    obs_space = raw_env.single_observation_space
    act_space = raw_env.single_action_space
    actor = LidarNavActor(obs_space, act_space, device=device,
                          num_rays=60, proprio_dim=10)

    # Find checkpoint
    if checkpoint_path is None:
        checkpoint_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            'checkpoints_isaac', 'e2e_curriculum.pt'
        )

    if not os.path.exists(checkpoint_path):
        print(f'Checkpoint not found: {checkpoint_path}')
        return

    ckpt = torch.load(checkpoint_path, map_location=device)
    actor.load_state_dict(ckpt['policy'], strict=False)
    actor.eval()
    print(f'Loaded checkpoint: {checkpoint_path}')

    # Set goal
    goal_dist = math.sqrt(goal_x**2 + goal_y**2)
    print(f'Target goal: ({goal_x}, {goal_y}) = {goal_dist:.1f}m from robot')

    for i in range(num_envs):
        ox, oy = raw_env.env_origins[i]
        raw_env.goals[i] = torch.tensor([ox + goal_x, oy + goal_y])

    # Run episodes
    num_episodes = 10
    success_count = 0

    for ep in range(num_episodes):
        obs, _ = raw_env.reset()
        # Override goal after reset
        for i in range(num_envs):
            ox, oy = raw_env.env_origins[i]
            raw_env.goals[i] = torch.tensor([ox + goal_x, oy + goal_y])

        total_reward = 0
        steps = 0

        for step in range(1000):
            obs_tensor = obs.to(device)
            with torch.no_grad():
                mean, _ = actor.compute({"observations": obs_tensor})
                actions = torch.tanh(mean)  # Deterministic for deployment

            obs, rewards, terminated, truncated, info = raw_env.step(actions)
            total_reward += rewards.sum().item()
            steps += 1

            # Check if done
            dones = ((terminated + truncated) > 0).squeeze(1)
            if dones.any():
                arrived = info.get('arrived', None)
                if arrived is not None and arrived.sum() > 0:
                    success_count += 1
                    print(f'Episode {ep+1}: SUCCESS in {steps} steps, reward={total_reward:.1f}')
                else:
                    print(f'Episode {ep+1}: FAILED after {steps} steps, reward={total_reward:.1f}')
                break

    print(f'\n=== Results ===')
    print(f'Success rate: {success_count}/{num_episodes} = {success_count/num_episodes:.0%}')
    raw_env.close()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Deploy e2e navigation policy')
    parser.add_argument('--checkpoint', type=str, default=None, help='Path to checkpoint')
    parser.add_argument('--goal-x', type=float, default=3.0, help='Goal X relative to robot (m)')
    parser.add_argument('--goal-y', type=float, default=2.0, help='Goal Y relative to robot (m)')
    parser.add_argument('--num-envs', type=int, default=1, help='Number of environments')
    args = parser.parse_args()
    deploy(args.checkpoint, args.goal_x, args.goal_y, args.num_envs)
