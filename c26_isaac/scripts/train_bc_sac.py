#!/usr/bin/env python3
"""SAC training with BC pretrain: load BC checkpoint, then curriculum SAC."""
import os
import sys
import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def train(start_stage=0, from_scratch=False):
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

    # Curriculum stages: (min_dist, max_dist, success_threshold, min_training_steps, difficulty)
    # difficulty: 0.0=no obstacles, 0.3=1-2, 0.5=2, 0.75=3, 1.0=4 obstacles
    # Curriculum: focus on navigation with obstacles
    # (min_dist, max_dist, success_threshold, min_training_steps, difficulty)
    curriculum = [
        (0.3,  0.5,  0.80, 5000,  0.0),   # Stage 1: close, no obstacles
        (0.4,  0.6,  0.75, 6000,  0.0),   # Stage 2: medium, no obstacles
        (0.5,  0.7,  0.65, 8000,  0.0),   # Stage 3: medium-far, no obstacles
        (0.5,  0.8,  0.60, 10000, 0.3),   # Stage 4: far, 1-2 obstacles
        (0.6,  0.9,  0.55, 10000, 0.3),   # Stage 5: far+, 1-2 obstacles
        (0.7,  1.0,  0.50, 10000, 0.5),   # Stage 6: very far, 2 obstacles
        (0.8,  1.1,  0.45, 12000, 0.5),   # Stage 7: very far+, 2 obstacles
        (0.9,  1.2,  0.42, 12000, 0.75),  # Stage 8: extreme, 3 obstacles
        (1.0,  1.3,  0.38, 14000, 0.75),  # Stage 9: extreme+, 3 obstacles
        (1.0,  1.4,  0.35, 16000, 1.0),   # Stage 10: ultra, 4 obstacles
        (1.1,  1.5,  0.30, 18000, 1.0),   # Stage 11: ultra+, 4 obstacles
        (1.2,  1.5,  0.25, 20000, 1.0),   # Stage 12: max, 4 obstacles
    ]
    current_stage = start_stage
    stage_min, stage_max, stage_threshold, stage_min_steps, stage_difficulty = curriculum[start_stage]
    stage_start_step = 0
    raw_env.difficulty = stage_difficulty
    print(f'Starting from Stage {start_stage + 1}: goal {stage_min}-{stage_max}m, difficulty={stage_difficulty}', flush=True)

    # Monkey-patch _reset_env for curriculum (tensor-compatible)
    import math as _math

    def make_reset_env(min_dist, max_dist):
        def patched_reset_env(env_idx):
            raw_env._original_reset_env(env_idx)
            ox, oy = raw_env.env_origins[env_idx]
            angle = raw_env._rng.uniform(0, 2 * _math.pi)
            r = raw_env._rng.uniform(min_dist, max_dist)
            raw_env.goals[env_idx] = torch.tensor([ox + r * _math.cos(angle), oy + r * _math.sin(angle)])
            goal_rel = raw_env.goals[env_idx] - raw_env._env_origins_t[env_idx]
            raw_env.prev_dists[env_idx] = torch.norm(torch.tensor([0.0, 0.0]) - goal_rel)
        return patched_reset_env

    raw_env._original_reset_env = raw_env._reset_env
    raw_env._reset_env = make_reset_env(stage_min, stage_max)

    # Set initial goals and goal range for dynamic rewards
    raw_env.set_goal_range(stage_min, stage_max)
    for i in range(num_envs):
        ox, oy = raw_env.env_origins[i]
        angle = raw_env._rng.uniform(0, 2 * np.pi)
        r = raw_env._rng.uniform(stage_min, stage_max)
        raw_env.goals[i] = torch.tensor([ox + r * np.cos(angle), oy + r * np.sin(angle)])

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

    # Load BC pretrained actor weights (or Stage 4 checkpoint if available)
    bc_checkpoint = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                 'checkpoints_isaac', 'c26_bc_pretrain.pt')
    stage4_checkpoint = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                     'checkpoints_isaac', 'c26_bc_sac_stage4.pt')

    if from_scratch:
        print('Training from scratch (skipping BC checkpoint)', flush=True)
    # Prefer Stage 4 checkpoint if it exists (has RL fine-tuning)
    elif os.path.exists(stage4_checkpoint):
        try:
            state_dict = torch.load(stage4_checkpoint, map_location=device)
            actor.load_state_dict(state_dict, strict=False)
            print(f'Loaded Stage 4 checkpoint: {stage4_checkpoint}', flush=True)
        except Exception as e:
            print(f'Stage 4 checkpoint load failed: {e}', flush=True)
            # Fall back to BC pretrain
            if os.path.exists(bc_checkpoint):
                try:
                    state_dict = torch.load(bc_checkpoint, map_location=device)
                    actor.load_state_dict(state_dict, strict=False)
                    print(f'Loaded BC checkpoint: {bc_checkpoint}', flush=True)
                except Exception as e2:
                    print(f'BC checkpoint load failed (will train from scratch): {e2}', flush=True)
    elif os.path.exists(bc_checkpoint):
        try:
            state_dict = torch.load(bc_checkpoint, map_location=device)
            actor.load_state_dict(state_dict, strict=False)
            print(f'Loaded BC checkpoint: {bc_checkpoint}', flush=True)
        except Exception as e:
            print(f'BC checkpoint load failed (will train from scratch): {e}', flush=True)
    else:
        print(f'No checkpoint found, training from scratch', flush=True)

    # SAC config: more exploration to escape local optima
    cfg = SAC_CFG(
        gradient_steps=1,
        batch_size=1024,
        discount_factor=0.99,
        polyak=0.005,
        learning_rate=(1e-4, 3e-4, 3e-4),  # (actor_lr, critic_lr, entropy_lr) - higher actor lr
        random_timesteps=3000,   # more random exploration to fill replay buffer
        learning_starts=1000,
        observation_preprocessor=RunningStandardScaler,
        observation_preprocessor_kwargs={'size': num_rays + proprio_dim, 'device': device},
        experiment={'directory': './logs_bc_sac', 'experiment_name': 'sac_bc_curriculum'},
    )

    memory = RandomMemory(memory_size=100000, num_envs=num_envs, device=device)

    # Action noise for exploration (decays over time)
    action_noise_std = 0.3  # initial noise std
    action_noise_decay = 0.9999  # decay rate per step
    action_noise_min = 0.05  # minimum noise

    agent = SAC(
        models={'policy': actor, 'critic_1': critic_1, 'critic_2': critic_2,
                'target_critic_1': target_critic_1, 'target_critic_2': target_critic_2},
        memory=memory, cfg=cfg,
        observation_space=obs_space, action_space=act_space, device=device,
    )
    agent.init()

    # Load full agent checkpoint if exists (resume training)
    checkpoint_path = './checkpoints_isaac/c26_bc_sac.pt'
    if from_scratch:
        print('Skipping agent checkpoint (training from scratch)', flush=True)
    elif os.path.exists(checkpoint_path):
        try:
            agent.load(checkpoint_path)
            print(f'Loaded agent checkpoint: {checkpoint_path}', flush=True)
        except Exception as e:
            print(f'Agent checkpoint load failed: {e}', flush=True)

    # Load stage-specific checkpoint if starting from a specific stage
    # Try current stage first, then fall back to previous stage
    if start_stage > 0:
        current_stage_ckpt = f'./checkpoints_isaac/c26_bc_sac_stage{start_stage + 1}.pt'
        prev_stage_ckpt = f'./checkpoints_isaac/c26_bc_sac_stage{start_stage}.pt'
        stage_checkpoint = current_stage_ckpt if os.path.exists(current_stage_ckpt) else prev_stage_ckpt
        if os.path.exists(stage_checkpoint):
            try:
                agent.load(stage_checkpoint)
                print(f'Loaded stage checkpoint: {stage_checkpoint}', flush=True)
            except Exception as e:
                print(f'Stage checkpoint load failed: {e}', flush=True)

    print(f'Agent initialized, starting BC→SAC curriculum training', flush=True)
    print(f'Stage 1: goal distance {stage_min}-{stage_max}m, threshold {stage_threshold:.0%}', flush=True)
    print(f'Exploration: noise_std={action_noise_std}, decay={action_noise_decay}', flush=True)
    print(f'HER: enabled (k=4, strategy=future)', flush=True)

    # Training loop
    total_steps = 500000
    obs, _ = raw_env.reset()
    episode_count = 0
    success_count = 0
    recent_episodes = []  # (success, length)
    window_size = 200

    # Curiosity: track visited positions (grid-based)
    visit_grid = {}  # (gx, gy) -> visit count
    visit_grid_res = 0.1  # 10cm grid resolution

    # HER: episode buffer for each env
    episode_buffers = [[] for _ in range(num_envs)]  # list of (obs, action, reward, next_obs, done) per env
    her_k = 4  # number of HER relabeling per transition
    her_strategy = 'future'  # 'final' or 'future'

    for step in range(total_steps):
        obs_tensor = obs.to(device)
        with torch.no_grad():
            actions = agent.act(obs_tensor, states=obs_tensor,
                                timestep=step, timesteps=total_steps)[0]

        # Add exploration noise (decays over time)
        current_noise = max(action_noise_min, action_noise_std * (action_noise_decay ** step))
        noise = torch.randn_like(actions) * current_noise
        actions_noisy = torch.clamp(actions + noise, -1.0, 1.0)

        next_obs, rewards, terminated, truncated, info = raw_env.step(actions_noisy)
        dones = ((terminated + truncated) > 0).squeeze(1).cpu().numpy()

        # Curiosity bonus: reward visiting new positions
        for i in range(num_envs):
            pos = next_obs[i, num_rays:num_rays+2].cpu().numpy()
            gx, gy = int(pos[0] / visit_grid_res), int(pos[1] / visit_grid_res)
            key = (gx, gy)
            if key not in visit_grid:
                visit_grid[key] = 0
                curiosity_bonus = 0.5  # bonus for new position
            else:
                curiosity_bonus = max(0, 0.1 / (1 + visit_grid[key]))  # diminishing bonus
            visit_grid[key] += 1
            rewards[i] += curiosity_bonus

        # Store transitions in episode buffers for HER
        for i in range(num_envs):
            episode_buffers[i].append((
                obs_tensor[i].cpu(),
                actions[i].cpu(),
                rewards[i].cpu(),
                next_obs[i].cpu(),
                dones[i]
            ))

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

        # Check episodes and apply HER
        for i in range(num_envs):
            if dones[i]:
                pos = next_obs[i, num_rays:num_rays+2].cpu().numpy()
                ox, oy = raw_env.env_origins[i]
                goal_rel = raw_env.goals[i].cpu().numpy() - np.array([ox, oy])
                dist = np.linalg.norm(pos - goal_rel)
                success = dist < 0.45  # within 45cm of goal
                if success:
                    success_count += 1
                episode_count += 1
                recent_episodes.append(success)
                if len(recent_episodes) > window_size:
                    recent_episodes.pop(0)

                # HER: relabel failed episodes
                if not success and len(episode_buffers[i]) > 0:
                    # Use achieved goal (final position) as new goal
                    achieved_pos = pos.copy()
                    achieved_goal_dx = float(achieved_pos[0])
                    achieved_goal_dy = float(achieved_pos[1])
                    achieved_goal_dist = 0.0  # at the goal

                    # Relabel k transitions from the episode
                    ep_len = len(episode_buffers[i])
                    for _ in range(min(her_k, ep_len)):
                        if her_strategy == 'future':
                            # Sample a random transition from the episode
                            idx = np.random.randint(ep_len)
                        else:
                            # Use the last transition
                            idx = ep_len - 1

                        ep_obs, ep_action, ep_reward, ep_next_obs, ep_done = episode_buffers[i][idx]

                        # Create relabeled observations
                        relabeled_obs = ep_obs.clone()
                        relabeled_next_obs = ep_next_obs.clone()

                        # Update goal in observation (goal_dx, goal_dy, goal_dist)
                        relabeled_obs[num_rays+6] = achieved_goal_dx
                        relabeled_obs[num_rays+7] = achieved_goal_dy
                        relabeled_obs[num_rays+8] = achieved_goal_dist
                        relabeled_next_obs[num_rays+6] = achieved_goal_dx
                        relabeled_next_obs[num_rays+7] = achieved_goal_dy
                        relabeled_next_obs[num_rays+8] = achieved_goal_dist

                        # Compute new reward for relabeled transition
                        # Simple: positive reward if close to achieved goal
                        relabeled_pos = ep_next_obs[num_rays:num_rays+2].numpy()
                        relabeled_dist = np.linalg.norm(relabeled_pos - achieved_pos)
                        if relabeled_dist < 0.45:
                            relabeled_reward = 50.0  # arrival bonus
                            relabeled_done = True
                        else:
                            relabeled_reward = -0.1  # small penalty
                            relabeled_done = False

                        # Add relabeled transition to replay buffer
                        relabeled_reward_tensor = torch.tensor([relabeled_reward], dtype=torch.float32)
                        relabeled_terminated = torch.tensor([[1.0 if relabeled_done else 0.0]], dtype=torch.float32)
                        relabeled_truncated = torch.tensor([[0.0]], dtype=torch.float32)

                        agent.record_transition(
                            observations=relabeled_obs.unsqueeze(0).to(device),
                            states=relabeled_obs.unsqueeze(0).to(device),
                            actions=ep_action.unsqueeze(0).to(device),
                            rewards=relabeled_reward_tensor.unsqueeze(0).to(device),
                            next_observations=relabeled_next_obs.unsqueeze(0).to(device),
                            next_states=relabeled_next_obs.unsqueeze(0).to(device),
                            terminated=relabeled_terminated.to(device),
                            truncated=relabeled_truncated.to(device),
                            infos={}, timestep=step, timesteps=total_steps,
                        )

                # Clear episode buffer
                episode_buffers[i] = []

        obs = next_obs

        # Logging (every 500 steps for more visibility)
        if step > 0 and step % 500 == 0:
            sr = sum(recent_episodes) / len(recent_episodes) if recent_episodes else 0
            avg_reward = np.mean(rewards.cpu().numpy()) if 'rewards' in dir() else 0
            print(f'Step {step}, Ep {episode_count}, Success {sr:.1%}, '
                  f'Stage {current_stage+1}, Goal {stage_min}-{stage_max}m, '
                  f'AvgR {avg_reward:.2f}, Noise {current_noise:.3f}', flush=True)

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
                print(f'New goal distance: {stage_min}-{stage_max}m, threshold {stage_threshold:.0%}, difficulty={stage_difficulty}', flush=True)

                # Update reset function and goal range for dynamic rewards
                raw_env._reset_env = make_reset_env(stage_min, stage_max)
                raw_env.set_goal_range(stage_min, stage_max)
                recent_episodes.clear()

                # Save stage checkpoint
                stage_path = f'./checkpoints_isaac/c26_bc_sac_stage{current_stage}.pt'
                try:
                    agent.save(stage_path)
                    print(f'Saved stage checkpoint: {stage_path}', flush=True)
                except Exception as e:
                    print(f'Stage checkpoint save failed: {e}', flush=True)

    agent.save(checkpoint_path)
    print('Training complete!', flush=True)
    raw_env.close()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--start-stage', type=int, default=0, help='Start from this stage (0-indexed)')
    parser.add_argument('--scratch', action='store_true', help='Train from scratch (no BC checkpoint)')
    args = parser.parse_args()
    train(start_stage=args.start_stage, from_scratch=args.scratch)
