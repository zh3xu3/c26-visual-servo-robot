#!/usr/bin/env python3
"""SAC training with curriculum: gradually increase goal distance."""
import os
import sys
import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def train():
    from models.lidar_nav_models import LidarNavActor, LidarNavCritic
    from env.parallel_nav_env import ParallelNavEnv
    from skrl.agents.torch.sac import SAC, SAC_CFG
    from skrl.memories.torch import RandomMemory
    from skrl.resources.preprocessors.torch import RunningStandardScaler

    num_envs = 8
    num_rays = 60
    proprio_dim = 9
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}, Num envs: {num_envs}', flush=True)

    # Create env
    raw_env = ParallelNavEnv(
        num_envs=num_envs, num_rays=num_rays, max_range=10.0,
        dt=0.05, max_steps=300, goal_range=2.0,
        difficulty=0.0, env_spacing=25.0, headless=True,
    )
    print(f'Env created: obs_dim={raw_env.obs_dim}', flush=True)

    # Curriculum stages: (min_dist, max_dist, success_threshold, min_training_steps)
    # Lower thresholds to allow faster progression
    curriculum = [
        (0.15, 0.25, 0.85, 5000),    # Stage 1: very close
        (0.2, 0.3, 0.75, 6000),      # Stage 2: close
        (0.25, 0.35, 0.65, 8000),    # Stage 3: medium-close
        (0.3, 0.4, 0.60, 10000),     # Stage 4: medium
        (0.35, 0.45, 0.55, 12000),   # Stage 5: medium-far
        (0.4, 0.5, 0.50, 15000),     # Stage 6: far
        (0.5, 0.7, 0.45, 18000),     # Stage 7: very far
        (0.7, 1.0, 0.40, 22000),     # Stage 8: extreme
        (1.0, 1.5, 0.35, 28000),     # Stage 9: ultra
    ]
    current_stage = 0
    stage_min, stage_max, stage_threshold, stage_min_steps = curriculum[0]
    stage_start_step = 0

    # Monkey-patch _reset_env for curriculum
    def make_reset_env(min_dist, max_dist):
        def patched_reset_env(env_idx):
            raw_env._original_reset_env(env_idx)
            ox, oy = raw_env.env_origins[env_idx]
            angle = raw_env._rng.uniform(0, 2 * np.pi)
            r = raw_env._rng.uniform(min_dist, max_dist)
            raw_env.goals[env_idx] = [ox + r * np.cos(angle), oy + r * np.sin(angle)]
            goal_rel = raw_env.goals[env_idx] - np.array([ox, oy])
            raw_env.prev_dists[env_idx] = np.linalg.norm(np.array([0.0, 0.0]) - goal_rel)
        return patched_reset_env

    raw_env._original_reset_env = raw_env._reset_env
    raw_env._reset_env = make_reset_env(stage_min, stage_max)

    # Set initial goals
    for i in range(num_envs):
        ox, oy = raw_env.env_origins[i]
        angle = raw_env._rng.uniform(0, 2 * np.pi)
        r = raw_env._rng.uniform(stage_min, stage_max)
        raw_env.goals[i] = [ox + r * np.cos(angle), oy + r * np.sin(angle)]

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
        batch_size=1024,
        discount_factor=0.99,
        polyak=0.005,
        learning_rate=(1e-4, 1e-4, 3e-4),  # lower learning rate for stability
        random_timesteps=2000,  # more exploration
        learning_starts=2000,
        observation_preprocessor=RunningStandardScaler,
        observation_preprocessor_kwargs={'size': num_rays + proprio_dim, 'device': device},
        experiment={'directory': './logs_curriculum', 'experiment_name': 'sac_curriculum'},
    )

    memory = RandomMemory(memory_size=100000, num_envs=num_envs, device=device)

    agent = SAC(
        models={'policy': actor, 'critic_1': critic_1, 'critic_2': critic_2,
                'target_critic_1': target_critic_1, 'target_critic_2': target_critic_2},
        memory=memory, cfg=cfg,
        observation_space=obs_space, action_space=act_space, device=device,
    )
    agent.init()

    # Load checkpoint if exists
    checkpoint_path = './checkpoints_isaac/c26_curriculum_sac.pt'
    if os.path.exists(checkpoint_path):
        try:
            agent.load(checkpoint_path)
            print(f'Loaded checkpoint: {checkpoint_path}', flush=True)
        except Exception as e:
            print(f'Checkpoint load failed: {e}', flush=True)

    print(f'Agent initialized, starting curriculum training', flush=True)
    print(f'Stage 1: goal distance {stage_min}-{stage_max}m, threshold {stage_threshold:.0%}', flush=True)

    # Training loop
    total_steps = 500000
    obs, _ = raw_env.reset()
    episode_count = 0
    success_count = 0
    recent_episodes = []  # (success, length)
    window_size = 200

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

        if step >= cfg.learning_starts:
            agent.pre_interaction(timestep=step, timesteps=total_steps)
            agent.post_interaction(timestep=step, timesteps=total_steps)

        # Check episodes
        for i in range(num_envs):
            if dones[i]:
                pos = next_obs[i, num_rays:num_rays+2].cpu().numpy()
                ox, oy = raw_env.env_origins[i]
                goal_rel = raw_env.goals[i] - np.array([ox, oy])
                dist = np.linalg.norm(pos - goal_rel)
                success = dist < 0.35
                if success:
                    success_count += 1
                episode_count += 1
                recent_episodes.append(success)
                if len(recent_episodes) > window_size:
                    recent_episodes.pop(0)

        obs = next_obs

        # Logging
        if step > 0 and step % 1000 == 0:
            sr = sum(recent_episodes) / len(recent_episodes) if recent_episodes else 0
            print(f'Step {step}, Ep {episode_count}, Success {sr:.0%}, '
                  f'Stage {current_stage+1}, Goal {stage_min}-{stage_max}m', flush=True)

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

                stage_min, stage_max, stage_threshold, stage_min_steps = curriculum[current_stage]
                stage_start_step = step
                print(f'New goal distance: {stage_min}-{stage_max}m, threshold {stage_threshold:.0%}', flush=True)

                # Update reset function
                raw_env._reset_env = make_reset_env(stage_min, stage_max)
                recent_episodes.clear()

                # Save stage checkpoint
                stage_path = f'./checkpoints_isaac/c26_curriculum_stage{current_stage}.pt'
                try:
                    agent.save(stage_path)
                    print(f'Saved stage checkpoint: {stage_path}', flush=True)
                except Exception as e:
                    print(f'Stage checkpoint save failed: {e}', flush=True)

    agent.save(checkpoint_path)
    print('Training complete!', flush=True)
    raw_env.close()


if __name__ == '__main__':
    train()
