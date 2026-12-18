#!/usr/bin/env python3
"""End-to-end PPO training with curriculum for LiDAR navigation.

Replaces the Manager-Worker hierarchy with a single Worker policy
that directly navigates to global goals up to 4m+.

Key differences from train_ppo.py:
- Goal normalization: /5.0 (supports up to 5m goals)
- max_steps: 500 (longer episodes for distant goals)
- Curriculum: 28 stages, 0.2m → 4.0m with obstacles
- Checkpoint: loads v7 Worker weights for fine-tuning
"""
import os
import sys
import math
import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def train(start_stage=0, from_scratch=False, resume_path=None):
    from models.lidar_nav_models import LidarNavActor, LidarNavVCritic
    from env.parallel_nav_env import ParallelNavEnv
    from skrl.agents.torch.ppo import PPO, PPO_CFG
    from skrl.memories.torch import RandomMemory

    num_envs = 8
    num_rays = 60
    proprio_dim = 10  # pos_x, pos_y, yaw, vel_x, vel_y, ang_vel_z, goal_dx, goal_dy, goal_dist, heading_err
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}, Num envs: {num_envs}', flush=True)

    # Create env with e2e settings
    raw_env = ParallelNavEnv(
        num_envs=num_envs, num_rays=num_rays, max_range=10.0,
        dt=0.05, max_steps=500, goal_range=5.0,
        difficulty=0.0, env_spacing=20.0, headless=True,
    )
    print(f'Env created: obs_dim={raw_env.obs_dim}', flush=True)
    print(f'Goal normalization: {raw_env._obs_norm["goal"]}', flush=True)
    print(f'Reward coefficients: {raw_env.reward_coeff}', flush=True)

    # 28-stage curriculum: (min_dist, max_dist, success_threshold, min_training_steps, difficulty)
    curriculum = [
        # Phase 1: Warm-up (v7 weights adapt to new normalization), no obstacles
        (0.20, 0.30, 0.50, 4000,  0.0),   # Stage 1
        (0.20, 0.40, 0.45, 4000,  0.0),   # Stage 2
        (0.25, 0.50, 0.40, 5000,  0.0),   # Stage 3
        (0.30, 0.60, 0.35, 5000,  0.0),   # Stage 4
        (0.35, 0.80, 0.30, 6000,  0.0),   # Stage 5
        (0.35, 1.00, 0.25, 6000,  0.0),   # Stage 6
        # Phase 2: Extend range (no obstacles)
        (0.35, 1.20, 0.25, 8000,  0.0),   # Stage 7
        (0.35, 1.50, 0.22, 8000,  0.0),   # Stage 8
        (0.40, 1.80, 0.20, 10000, 0.0),   # Stage 9
        (0.40, 2.00, 0.20, 10000, 0.0),   # Stage 10
        (0.40, 2.50, 0.18, 12000, 0.0),   # Stage 11
        (0.40, 3.00, 0.15, 14000, 0.0),   # Stage 12
        # Phase 3: Introduce obstacles at medium range
        (0.35, 0.80, 0.25, 10000, 0.1),   # Stage 13: 0-1 obstacles
        (0.35, 1.00, 0.22, 12000, 0.3),   # Stage 14: 1-2 obstacles
        (0.35, 1.20, 0.22, 12000, 0.3),   # Stage 15
        (0.35, 1.50, 0.20, 14000, 0.5),   # Stage 16: 2 obstacles
        (0.40, 2.00, 0.18, 14000, 0.5),   # Stage 17
        (0.40, 2.50, 0.15, 16000, 0.5),   # Stage 18
        # Phase 4: Long range + obstacles
        (0.40, 1.50, 0.20, 14000, 0.75),  # Stage 19: 3 obstacles
        (0.40, 2.00, 0.18, 16000, 0.75),  # Stage 20
        (0.40, 2.50, 0.15, 18000, 0.75),  # Stage 21
        (0.40, 3.00, 0.12, 20000, 0.75),  # Stage 22
        # Phase 5: Max difficulty at full range
        (0.40, 1.50, 0.18, 16000, 1.0),   # Stage 23: 4 obstacles
        (0.40, 2.00, 0.15, 18000, 1.0),   # Stage 24
        (0.40, 2.50, 0.12, 20000, 1.0),   # Stage 25
        (0.40, 3.00, 0.10, 22000, 1.0),   # Stage 26
        (0.40, 3.50, 0.10, 24000, 1.0),   # Stage 27
        (0.40, 4.00, 0.08, 26000, 1.0),   # Stage 28
    ]
    current_stage = start_stage
    stage_min, stage_max, stage_threshold, stage_min_steps, stage_difficulty = curriculum[start_stage]
    stage_start_step = 0
    raw_env.difficulty = stage_difficulty
    print(f'Starting from Stage {start_stage + 1}: goal {stage_min}-{stage_max}m, difficulty={stage_difficulty}', flush=True)

    # Monkey-patch _reset_env for curriculum
    def make_reset_env(min_dist, max_dist):
        def patched_reset_env(env_idx):
            raw_env._original_reset_env(env_idx)
            ox, oy = raw_env.env_origins[env_idx]
            angle = raw_env._rng.uniform(0, 2 * np.pi)
            r = raw_env._rng.uniform(min_dist, max_dist)
            raw_env.goals[env_idx] = torch.tensor([ox + r * np.cos(angle),
                                                     oy + r * np.sin(angle)])
            goal_rel = raw_env.goals[env_idx] - raw_env._env_origins_t[env_idx]
            raw_env.prev_dists[env_idx] = torch.norm(torch.tensor([0.0, 0.0]) - goal_rel)
        return patched_reset_env

    raw_env._original_reset_env = raw_env._reset_env
    raw_env._reset_env = make_reset_env(stage_min, stage_max)

    # Set initial goals
    raw_env.set_goal_range(stage_min, stage_max)
    for i in range(num_envs):
        ox, oy = raw_env.env_origins[i]
        angle = raw_env._rng.uniform(0, 2 * np.pi)
        r = raw_env._rng.uniform(stage_min, stage_max)
        raw_env.goals[i] = torch.tensor([ox + r * np.cos(angle),
                                         oy + r * np.sin(angle)])

    obs_space = raw_env.single_observation_space
    act_space = raw_env.single_action_space

    # Create Worker policy (same architecture as v7)
    actor = LidarNavActor(obs_space, act_space, device=device,
                          num_rays=num_rays, proprio_dim=proprio_dim)
    critic = LidarNavVCritic(obs_space, act_space, device=device,
                             num_rays=num_rays, proprio_dim=proprio_dim)

    # PPO config
    cfg = PPO_CFG(
        rollouts=2048,
        learning_epochs=5,
        mini_batches=4,
        learning_rate=3e-4,
        discount_factor=0.99,
        gae_lambda=0.95,
        ratio_clip=0.2,
        value_loss_scale=0.5,
        entropy_loss_scale=0.05,
        value_clip=True,
        grad_norm_clip=0.5,
        experiment={'directory': './logs_e2e', 'experiment_name': 'e2e_curriculum'},
    )

    memory = RandomMemory(memory_size=cfg.rollouts, num_envs=num_envs, device=device)

    agent = PPO(
        models={'policy': actor, 'value': critic},
        memory=memory, cfg=cfg,
        observation_space=obs_space, action_space=act_space, device=device,
    )
    agent.init()
    agent.enable_training_mode(True)  # CRITICAL: skrl defaults to eval mode

    # Load v7 checkpoint for fine-tuning
    v7_checkpoint = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        'checkpoints_isaac', 'c26_ppo_curriculum.pt'
    )
    checkpoint_path = './checkpoints_isaac/e2e_curriculum.pt'

    if from_scratch:
        print('Training from scratch (skipping v7 checkpoint)', flush=True)
    elif resume_path and os.path.exists(resume_path):
        try:
            ckpt = torch.load(resume_path, map_location=device)
            ckpt.pop('optimizer', None)  # reset optimizer for new normalization
            ckpt.pop('observation_preprocessor', None)
            tmp_path = os.path.join(os.path.dirname(resume_path), '_tmp_resume.pt')
            torch.save(ckpt, tmp_path)
            agent.load(tmp_path)
            os.unlink(tmp_path)
            print(f'Resumed from: {resume_path} (optimizer reset)', flush=True)
        except Exception as e:
            print(f'Resume load failed: {e}', flush=True)
    elif os.path.exists(v7_checkpoint):
        try:
            ckpt = torch.load(v7_checkpoint, map_location=device)
            # Load both actor and critic from v7
            actor.load_state_dict(ckpt['policy'], strict=False)
            critic.load_state_dict(ckpt['value'], strict=False)
            print(f'Loaded v7 checkpoint: {v7_checkpoint}', flush=True)
            print('  Note: goal normalization changed from /2.0 to /5.0', flush=True)
            print('  ProprioEncoder will adapt during curriculum warm-up', flush=True)
        except Exception as e:
            print(f'v7 checkpoint load failed (will train from scratch): {e}', flush=True)
    else:
        print(f'No v7 checkpoint found at {v7_checkpoint}, training from scratch', flush=True)

    # Load stage-specific checkpoint if starting from a specific stage
    if start_stage > 0:
        stage_ckpt = f'./checkpoints_isaac/e2e_stage{start_stage}.pt'
        if os.path.exists(stage_ckpt):
            try:
                agent.load(stage_ckpt)
                print(f'Loaded stage checkpoint: {stage_ckpt}', flush=True)
            except Exception as e:
                print(f'Stage checkpoint load failed: {e}', flush=True)

    actor.train()
    critic.train()
    print(f'Agent initialized, starting e2e PPO training', flush=True)
    print(f'Stage 1: goal {stage_min}-{stage_max}m, threshold {stage_threshold:.0%}', flush=True)

    # Training loop
    import time
    total_steps = 800000
    print('Resetting env...', flush=True)
    t0 = time.time()
    obs, _ = raw_env.reset()
    print(f'Reset done in {time.time()-t0:.1f}s', flush=True)

    episode_count = 0
    success_count = 0
    recent_episodes = []
    window_size = 200
    arrival_threshold = raw_env.reward_coeff.get('arrival_threshold', 0.20)

    for step in range(total_steps):
        obs_tensor = obs.to(device)
        with torch.no_grad():
            actions = agent.act(obs_tensor, states=obs_tensor,
                                timestep=step, timesteps=total_steps)[0]

        next_obs, rewards, terminated, truncated, info = raw_env.step(actions)
        dones = ((terminated + truncated) > 0).squeeze(1).cpu().numpy()

        agent.record_transition(
            observations=obs_tensor, states=obs_tensor,
            actions=actions, rewards=rewards.to(device),
            next_observations=next_obs.to(device),
            next_states=next_obs.to(device),
            terminated=terminated.to(device),
            truncated=truncated.to(device),
            infos=info, timestep=step, timesteps=total_steps,
        )

        agent.pre_interaction(timestep=step, timesteps=total_steps)
        agent.post_interaction(timestep=step, timesteps=total_steps)

        # Diagnostic: log policy log_std periodically
        if step > 0 and step % 5000 == 0:
            log_std = actor.log_std_parameter.detach().cpu().numpy()
            print(f'  [DIAG] step={step}, policy_log_std={log_std}', flush=True)

        # Track episodes
        arrived = info.get('arrived', None)
        for i in range(num_envs):
            if dones[i]:
                success = arrived[i].item() > 0 if arrived is not None else False
                episode_count += 1
                success_count += success
                recent_episodes.append(success)
                if len(recent_episodes) > window_size:
                    recent_episodes.pop(0)

        obs = next_obs

        # Logging
        if step > 0 and step % 500 == 0:
            sr = sum(recent_episodes) / len(recent_episodes) if recent_episodes else 0
            avg_reward = rewards.mean().item()
            print(f'Step {step}, Ep {episode_count}, Success {sr:.1%}, '
                  f'Stage {current_stage+1}, Goal {stage_min}-{stage_max}m, '
                  f'AvgR {avg_reward:.2f}', flush=True)

        # Save checkpoint
        if step > 0 and step % 5000 == 0:
            try:
                agent.save(checkpoint_path)
            except Exception as e:
                print(f'Checkpoint save failed: {e}', flush=True)

        # Curriculum advancement
        if len(recent_episodes) >= window_size and (step - stage_start_step) >= stage_min_steps:
            sr = sum(recent_episodes) / len(recent_episodes)
            if sr >= stage_threshold:
                print(f'\n=== CURRICULUM ADVANCE: Stage {current_stage+1} -> {current_stage+2} ===', flush=True)
                print(f'Success rate: {sr:.0%} >= {stage_threshold:.0%}', flush=True)
                print(f'Training steps in stage: {step - stage_start_step}', flush=True)

                current_stage += 1
                if current_stage >= len(curriculum):
                    print(f'\n=== ALL STAGES COMPLETE! ===', flush=True)
                    break

                stage_min, stage_max, stage_threshold, stage_min_steps, stage_difficulty = curriculum[current_stage]
                stage_start_step = step
                raw_env.difficulty = stage_difficulty

                print(f'New goal: {stage_min}-{stage_max}m, threshold {stage_threshold:.0%}, '
                      f'difficulty={stage_difficulty}', flush=True)

                raw_env._reset_env = make_reset_env(stage_min, stage_max)
                raw_env.set_goal_range(stage_min, stage_max)
                recent_episodes.clear()

                # Save stage checkpoint
                stage_path = f'./checkpoints_isaac/e2e_stage{current_stage}.pt'
                try:
                    agent.save(stage_path)
                    print(f'Saved stage checkpoint: {stage_path}', flush=True)
                except Exception as e:
                    print(f'Stage checkpoint save failed: {e}', flush=True)

    # Final save
    agent.save(checkpoint_path)
    print('Training complete!', flush=True)
    raw_env.close()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='End-to-end Worker training')
    parser.add_argument('--start-stage', type=int, default=0, help='Start from this stage (0-indexed)')
    parser.add_argument('--scratch', action='store_true', help='Train from scratch (no v7 checkpoint)')
    parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint to resume from')
    args = parser.parse_args()
    train(start_stage=args.start_stage, from_scratch=args.scratch, resume_path=args.resume)
