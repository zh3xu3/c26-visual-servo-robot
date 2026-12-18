#!/usr/bin/env python3
"""Analyze failed episodes: understand why robot fails at longer distances."""
import os
import sys
import math
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def analyze_failures():
    from models.lidar_nav_models import LidarNavActor, LidarNavCritic
    from env.parallel_nav_env import ParallelNavEnv
    from skrl.agents.torch.sac import SAC, SAC_CFG
    from skrl.memories.torch import RandomMemory
    from skrl.resources.preprocessors.torch import RunningStandardScaler

    num_envs = 1  # analyze one env at a time
    num_rays = 60
    proprio_dim = 9
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}', flush=True)

    # Create env
    raw_env = ParallelNavEnv(
        num_envs=num_envs, num_rays=num_rays, max_range=10.0,
        dt=0.05, max_steps=200, goal_range=0.5,
        difficulty=0.0, env_spacing=25.0, headless=True,
    )
    print(f'Env created: obs_dim={raw_env.obs_dim}', flush=True)

    # Test different goal distances
    test_distances = [0.35, 0.38, 0.40, 0.42, 0.45]
    num_trials = 10  # trials per distance

    # Load checkpoint
    checkpoint_path = './checkpoints_isaac/c26_bc_sac_stage5.pt'
    if not os.path.exists(checkpoint_path):
        checkpoint_path = './checkpoints_isaac/c26_bc_sac_stage4.pt'

    # Create agent
    obs_space = raw_env.single_observation_space
    act_space = raw_env.single_action_space

    actor = LidarNavActor(obs_space, act_space, device=device,
                          num_rays=num_rays, proprio_dim=proprio_dim)
    critic_1 = LidarNavCritic(obs_space, act_space, device=device,
                              num_rays=num_rays, proprio_dim=proprio_dim)
    critic_2 = LidarNavCritic(obs_space, act_space, device=device,
                              num_rays=num_rays, proprio_dim=proprio_dim)
    target_critic_1 = LidarNavCritic(obs_space, act_space, device=device,
                                     num_rays=num_rays, proprio_dim=proprio_dim)
    target_critic_2 = LidarNavCritic(obs_space, act_space, device=device,
                                     num_rays=num_rays, proprio_dim=proprio_dim)

    cfg = SAC_CFG(
        gradient_steps=1,
        batch_size=256,
        discount_factor=0.99,
        polyak=0.005,
        learning_rate=(3e-4, 3e-4, 1e-3),
        random_timesteps=0,
        learning_starts=0,
        observation_preprocessor=RunningStandardScaler,
        observation_preprocessor_kwargs={'size': num_rays + proprio_dim, 'device': device},
        experiment={'directory': './logs_debug', 'experiment_name': 'sac_debug'},
    )

    memory = RandomMemory(memory_size=10000, num_envs=num_envs, device=device)

    agent = SAC(
        models={'policy': actor, 'critic_1': critic_1, 'critic_2': critic_2,
                'target_critic_1': target_critic_1, 'target_critic_2': target_critic_2},
        memory=memory, cfg=cfg,
        observation_space=obs_space, action_space=act_space, device=device,
    )
    agent.init()

    if os.path.exists(checkpoint_path):
        try:
            agent.load(checkpoint_path)
            print(f'Loaded checkpoint: {checkpoint_path}', flush=True)
        except Exception as e:
            print(f'Checkpoint load failed: {e}', flush=True)
            return

    # Analyze failures for each distance
    results = {}

    for goal_dist in test_distances:
        print(f'\n{"="*60}', flush=True)
        print(f'Testing goal distance: {goal_dist}m', flush=True)
        print(f'{"="*60}', flush=True)

        successes = 0
        failures = []
        trajectories = []

        for trial in range(num_trials):
            # Set goal at specific distance
            angle = np.random.uniform(0, 2 * np.pi)
            ox, oy = raw_env.env_origins[0]

            # Use monkey-patched reset to set specific goal
            original_reset = raw_env._reset_env
            def make_reset(goal_d, goal_a):
                def patched_reset(env_idx):
                    original_reset(env_idx)
                    ox, oy = raw_env.env_origins[env_idx]
                    raw_env.goals[env_idx] = [ox + goal_d * np.cos(goal_a), oy + goal_d * np.sin(goal_a)]
                    goal_rel = raw_env.goals[env_idx] - np.array([ox, oy])
                    raw_env.prev_dists[env_idx] = np.linalg.norm(np.array([0.0, 0.0]) - goal_rel)
                return patched_reset

            raw_env._reset_env = make_reset(goal_dist, angle)

            # Reset environment
            obs, _ = raw_env.reset()
            obs = obs.to(device)

            # Restore original reset
            raw_env._reset_env = original_reset

            trajectory = []
            final_dist = goal_dist
            steps_to_goal = 0

            for step in range(200):
                obs_tensor = obs.to(device)
                with torch.no_grad():
                    actions = agent.act(obs_tensor, states=obs_tensor,
                                        timestep=step, timesteps=200)[0]

                next_obs, rewards, terminated, truncated, info = raw_env.step(actions)
                done = (terminated + truncated).item()

                # Record trajectory
                pos = next_obs[0, num_rays:num_rays+2].cpu().numpy()
                vel = next_obs[0, num_rays+3:num_rays+5].cpu().numpy()
                goal_rel = raw_env.goals[0] - np.array([ox, oy])
                dist = np.linalg.norm(pos - goal_rel)
                action = actions[0].cpu().numpy()

                trajectory.append({
                    'step': step,
                    'pos': pos.copy(),
                    'vel': vel.copy(),
                    'dist': dist,
                    'action': action.copy(),
                    'reward': rewards.item(),
                })

                final_dist = dist
                steps_to_goal = step + 1

                if done:
                    break

                obs = next_obs

            success = final_dist < 0.35
            if success:
                successes += 1
            else:
                failures.append({
                    'trial': trial,
                    'goal_dist': goal_dist,
                    'final_dist': final_dist,
                    'steps': steps_to_goal,
                    'trajectory': trajectory,
                })

            trajectories.append(trajectory)

            if trial < 3:  # print first 3 trials
                print(f'  Trial {trial}: {"SUCCESS" if success else "FAIL"} '
                      f'final_dist={final_dist:.3f}m steps={steps_to_goal}', flush=True)
                # Debug: print initial observation
                if trial == 0:
                    init_obs = obs[0].cpu().numpy()
                    print(f'    Init pos: ({init_obs[num_rays]:.3f}, {init_obs[num_rays+1]:.3f})', flush=True)
                    print(f'    Goal dx,dy,dist: ({init_obs[num_rays+6]:.3f}, {init_obs[num_rays+7]:.3f}, {init_obs[num_rays+8]:.3f})', flush=True)
                    print(f'    Goal rel: ({goal_rel[0]:.3f}, {goal_rel[1]:.3f})', flush=True)
                    # Check why episode ended
                    if len(trajectory) > 0:
                        first_step = trajectory[0]
                        print(f'    First action: vx={first_step["action"][0]:.3f} vy={first_step["action"][1]:.3f} omega={first_step["action"][2]:.3f}', flush=True)
                        print(f'    First dist: {first_step["dist"]:.3f}m', flush=True)
                        print(f'    First reward: {first_step["reward"]:.3f}', flush=True)

        success_rate = successes / num_trials
        results[goal_dist] = {
            'success_rate': success_rate,
            'failures': failures,
        }
        print(f'\n  Success rate: {success_rate:.1%} ({successes}/{num_trials})', flush=True)

    # Detailed failure analysis
    print(f'\n{"="*60}', flush=True)
    print(f'DETAILED FAILURE ANALYSIS', flush=True)
    print(f'{"="*60}', flush=True)

    for goal_dist, result in results.items():
        if result['success_rate'] < 1.0:
            print(f'\nGoal distance: {goal_dist}m (success: {result["success_rate"]:.1%})', flush=True)

            for failure in result['failures'][:2]:  # analyze first 2 failures
                traj = failure['trajectory']
                if len(traj) == 0:
                    continue

                print(f'\n  Trial {failure["trial"]}:', flush=True)
                print(f'    Final distance: {failure["final_dist"]:.3f}m', flush=True)
                print(f'    Steps: {failure["steps"]}', flush=True)

                # Analyze trajectory
                positions = np.array([t['pos'] for t in traj])
                distances = np.array([t['dist'] for t in traj])
                actions = np.array([t['action'] for t in traj])
                velocities = np.array([t['vel'] for t in traj])

                # Find where robot got stuck
                min_dist_idx = np.argmin(distances)
                min_dist = distances[min_dist_idx]

                print(f'    Min distance reached: {min_dist:.3f}m at step {min_dist_idx}', flush=True)

                # Check if robot moved toward goal
                initial_dist = distances[0]
                final_dist = distances[-1]
                progress = initial_dist - final_dist

                print(f'    Progress: {progress:.3f}m ({initial_dist:.3f} -> {final_dist:.3f})', flush=True)

                # Analyze action patterns
                avg_action = np.mean(actions, axis=0)
                action_std = np.std(actions, axis=0)

                print(f'    Avg action: vx={avg_action[0]:.3f} vy={avg_action[1]:.3f} omega={avg_action[2]:.3f}', flush=True)
                print(f'    Action std: vx={action_std[0]:.3f} vy={action_std[1]:.3f} omega={action_std[2]:.3f}', flush=True)

                # Check velocity alignment with goal
                goal_dir = positions[-1] - positions[0]
                if np.linalg.norm(goal_dir) > 0:
                    goal_dir_norm = goal_dir / np.linalg.norm(goal_dir)
                    vel_alignment = np.array([np.dot(velocities[i], goal_dir_norm) for i in range(len(velocities))])
                    avg_alignment = np.mean(vel_alignment)

                    print(f'    Avg velocity alignment: {avg_alignment:.3f}', flush=True)

                    if avg_alignment < 0:
                        print(f'    WARNING: Robot moving AWAY from goal on average!', flush=True)

                # Check if robot got stuck
                last_10_positions = positions[-10:]
                if len(last_10_positions) > 1:
                    movement = np.linalg.norm(last_10_positions[-1] - last_10_positions[0])
                    if movement < 0.05:
                        print(f'    WARNING: Robot stuck in last 10 steps (movement={movement:.3f}m)', flush=True)

    # Summary
    print(f'\n{"="*60}', flush=True)
    print(f'SUMMARY', flush=True)
    print(f'{"="*60}', flush=True)

    for goal_dist, result in results.items():
        print(f'  {goal_dist:.2f}m: {result["success_rate"]:.1%} success', flush=True)

    raw_env.close()


if __name__ == '__main__':
    analyze_failures()
