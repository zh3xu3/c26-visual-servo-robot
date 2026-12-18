#!/usr/bin/env python3
"""Train Manager policy for hierarchical navigation (Manager + frozen Worker)."""
import os
import sys
import math
import torch
import numpy as np

# Optimize CPU utilization
torch.set_num_threads(16)  # Use all logical processors
torch.set_num_interop_threads(4)  # Inter-op parallelism

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def train(start_stage=0, resume_path=None):
    from models.lidar_nav_models import ManagerActorGRU, ManagerCriticGRU
    from env.parallel_nav_env import ParallelNavEnv
    from env.hierarchical_nav_env import HierarchicalNavEnv
    from skrl.agents.torch.ppo import PPO, PPO_CFG
    from skrl.memories.torch import RandomMemory
    from skrl.resources.preprocessors.torch import RunningStandardScaler

    num_envs = 12  # v12: 16→12, Isaac Sim world.reset() deadlocks at 16 envs
    num_rays = 60
    # proprio_dim = 6 (in ManagerActorGRU/ManagerCriticGRU)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}, Num envs: {num_envs}', flush=True)

    # --- Base environment ---
    raw_env = ParallelNavEnv(
        num_envs=num_envs, num_rays=num_rays, max_range=10.0,
        dt=0.1, max_steps=400, goal_range=0.5,  # v12: 600→400, Stage1 goals ~1m don't need 600
        difficulty=0.0, env_spacing=10.0, headless=True,
    )

    # --- Curriculum for Manager (v12: fixed action, lower thresholds) ---
    # Start from Worker comfort zone, scale up to 4m
    curriculum = [
        # Phase 1: Worker upper range (single-hop achievable)
        (0.80, 1.20, 0.15, 3000,  0.0),   # Stage 1: ~1m, no obstacles (v12: 25%→15%)
        (1.20, 1.80, 0.15, 4000,  0.0),   # Stage 2: ~1.5m, 2 hops
        (1.80, 2.50, 0.12, 5000,  0.0),   # Stage 3: ~2m, 3 hops
        (2.50, 3.20, 0.10, 6000,  0.0),   # Stage 4: ~3m, 4 hops
        # Phase 2: introduce obstacles at 3m range
        (2.00, 3.00, 0.10, 6000,  0.2),   # Stage 5: 3m + 1-2 obstacles
        (2.50, 3.50, 0.08, 8000,  0.3),   # Stage 6: 3m+ obstacles
        (3.00, 4.00, 0.08, 8000,  0.4),   # Stage 7: full 4m range
    ]
    MAX_STAGE_TIME_MULT = 4  # force degrade after 4x min_steps
    current_stage = start_stage
    stage_min, stage_max, stage_threshold, stage_min_steps, stage_difficulty = curriculum[start_stage]
    stage_start_step = 0
    raw_env.difficulty = stage_difficulty

    # Monkey-patch _reset_env for curriculum
    def make_reset_env(min_dist, max_dist):
        def patched_reset_env(env_idx):
            raw_env._original_reset_env(env_idx)
            ox, oy = raw_env.env_origins[env_idx]
            angle = raw_env._rng.uniform(0, 2 * math.pi)
            r = raw_env._rng.uniform(min_dist, max_dist)
            raw_env.goals[env_idx] = torch.tensor([ox + r * math.cos(angle),
                                                     oy + r * math.sin(angle)], device=raw_env.device)
            goal_rel = raw_env.goals[env_idx] - raw_env._env_origins_t[env_idx]
            raw_env.prev_dists[env_idx] = torch.norm(torch.tensor([0.0, 0.0], device=raw_env.device) - goal_rel)
        return patched_reset_env

    raw_env._original_reset_env = raw_env._reset_env
    raw_env._reset_env = make_reset_env(stage_min, stage_max)

    # --- Worker model path (use .pt for Torch JIT, faster than ONNX) ---
    worker_ckpt = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                               'checkpoints_isaac', 'c26_ppo_curriculum.pt')
    if not os.path.exists(worker_ckpt):
        print(f'ERROR: Worker checkpoint not found: {worker_ckpt}', flush=True)
        return

    # --- Hierarchical env ---
    hier_env = HierarchicalNavEnv(
        base_env=raw_env,
        worker_ckpt_path=worker_ckpt,
        subgoal_interval=35,  # v8c: 25→35, Worker needs more steps for 0.3m goals
        subgoal_scale=0.4,    # v8c: 0.6→0.4, shorter subgoal distance per hop
        device=device,
    )
    print(f'Hierarchical env created: obs_dim={hier_env.observation_space.shape[0]}, act_dim=2, '
          f'K={hier_env.K_base}, scale={hier_env.scale_base}, '
          f'astar={hier_env.enable_astar}, curiosity={hier_env.enable_curiosity}, '
          f'adaptive_K={hier_env.enable_adaptive_K}', flush=True)
    print(f'Manager architecture: GRU-based with separated goal encoder (gru_hidden=128)', flush=True)

    # --- Manager policy (GRU-based for multi-step planning) ---
    obs_space = hier_env.observation_space  # v11: +3 for subgoal info
    act_space = hier_env.action_space  # 2-dim
    # v11: Added subgoal_dist (1) + subgoal_direction (2) = 3 more dims
    goal_dim = 12 if hier_env.enable_astar else 10  # v11: +3 for subgoal info

    # New architecture: separated goal encoder + GRU
    manager_actor = ManagerActorGRU(obs_space, act_space, device=device,
                                     num_rays=num_rays, proprio_dim=6, goal_dim=goal_dim,
                                     gru_hidden=128)
    manager_critic = ManagerCriticGRU(obs_space, act_space, device=device,
                                       num_rays=num_rays, proprio_dim=6, goal_dim=goal_dim,
                                       gru_hidden=128)

    # --- PPO config (v12.1: speed optimized) ---
    cfg = PPO_CFG(
        rollouts=1024,            # v12.1: 2048→1024, faster updates
        learning_epochs=4,        # v12.1: 8→4, faster updates
        mini_batches=4,           # v12.1: 8→4, faster updates
        learning_rate=1e-4,       # keep
        discount_factor=0.99,     # keep
        gae_lambda=0.95,          # keep
        ratio_clip=0.2,           # keep
        value_loss_scale=0.5,
        entropy_loss_scale=0.05,  # keep
        value_clip=True,
        grad_norm_clip=0.5,       # keep
        observation_preprocessor=RunningStandardScaler,
        observation_preprocessor_kwargs={'size': hier_env.observation_space.shape[0], 'device': device},
        experiment={'directory': './logs_manager', 'experiment_name': 'manager_ppo'},
    )

    memory = RandomMemory(memory_size=4096, num_envs=num_envs, device=device)  # increased to match rollouts

    agent = PPO(
        models={'policy': manager_actor, 'value': manager_critic},
        memory=memory, cfg=cfg,
        observation_space=obs_space, action_space=act_space, device=device,
    )
    agent.init()

    # Resume if specified
    if resume_path and os.path.exists(resume_path):
        try:
            agent.load(resume_path)
            print(f'Resumed from: {resume_path}', flush=True)
        except Exception as e:
            print(f'Resume failed: {e}', flush=True)

    manager_actor.train()
    manager_critic.train()
    print('Manager PPO agent initialized, starting training...', flush=True)
    print(f'Stage {current_stage+1}: goal {stage_min}-{stage_max}m, difficulty={stage_difficulty}', flush=True)
    print(f'[CONFIG] num_envs={num_envs}, K_max={hier_env.K_max}, rollouts={cfg.rollouts}, '
          f'learning_epochs={cfg.learning_epochs}, lr={cfg.learning_rate}', flush=True)

    # Debug: print first obs to verify goal vector is present
    obs_debug, _ = hier_env.reset()
    print(f'[DEBUG] obs shape: {obs_debug.shape}', flush=True)
    print(f'[DEBUG] obs[0] first 10: {obs_debug[0].cpu().numpy()[:10]}', flush=True)
    print(f'[DEBUG] obs[0] goal fields [66:69]: {obs_debug[0, 66:69].cpu().numpy()}', flush=True)

    # --- Training loop ---
    import time
    total_steps = 200000
    print('Resetting env...', flush=True)
    t0 = time.time()
    obs, _ = hier_env.reset()
    print(f'Reset done in {time.time()-t0:.1f}s', flush=True)

    episode_count = 0
    success_count = 0
    recent_episodes = []
    window_size = 150
    arrival_threshold = raw_env.reward_coeff.get('arrival_threshold', 0.45)
    checkpoint_path = './checkpoints_isaac/manager_ppo_curriculum.pt'

    for step in range(total_steps):
        obs_tensor = obs.to(device)
        with torch.no_grad():
            actions = agent.act(obs_tensor, states=obs_tensor,
                                timestep=step, timesteps=total_steps)[0]

        next_obs, rewards, terminated, truncated, info = hier_env.step(actions)
        dones = ((terminated + truncated) > 0).squeeze(1).cpu().numpy()

        # Reset GRU hidden state for environments that are done
        done_env_ids = np.where(dones)[0]
        if len(done_env_ids) > 0:
            manager_actor.reset_hidden(done_env_ids)
            manager_critic.reset_hidden(done_env_ids)

        agent.record_transition(
            observations=obs_tensor, states=obs_tensor,
            actions=actions, rewards=rewards.to(device),
            next_observations=next_obs.to(device),
            next_states=next_obs.to(device),
            terminated=terminated.to(device),
            truncated=truncated.to(device),
            infos=info, timestep=step, timesteps=total_steps,
        )

        if step >= cfg.rollouts:
            agent.pre_interaction(timestep=step, timesteps=total_steps)
            agent.post_interaction(timestep=step, timesteps=total_steps)

        # Track episodes
        # Get arrival status from hier_env (uses actual positions, not normalized obs)
        arrived = info.get('arrived', None) if isinstance(info, dict) else None
        # Ensure dones is 1D numpy array
        dones = np.asarray(dones).flatten()
        for i in range(num_envs):
            if dones[i]:
                if arrived is not None:
                    success = bool(arrived[i])
                else:
                    # Fallback: use terminal_observation
                    terminal_obs = info.get('terminal_observation', next_obs)
                    pos_scale = raw_env._obs_norm['pos']
                    pos = terminal_obs[i, num_rays:num_rays+2].cpu().numpy() * pos_scale
                    ox, oy = raw_env.env_origins[i]
                    goal_rel = raw_env.goals[i].cpu().numpy() - np.array([ox, oy])
                    dist = np.linalg.norm(pos - goal_rel)
                    success = dist < arrival_threshold
                if success:
                    success_count += 1
                episode_count += 1
                recent_episodes.append(success)
                if len(recent_episodes) > window_size:
                    recent_episodes.pop(0)

        obs = next_obs

        # Logging (frequent for monitoring)
        if step > 0 and step % 500 == 0:
            sr = sum(recent_episodes) / len(recent_episodes) if recent_episodes else 0
            avg_reward = rewards.mean().item()
            # Track subgoal achievement from info
            subgoal_achieved = info.get('subgoal_achieved', 0) if isinstance(info, dict) else 0
            stage_steps = step - stage_start_step
            print(f'Step {step}, StageStep {stage_steps}, Ep {episode_count}, Success {sr:.1%}, '
                  f'Stage {current_stage+1}, Goal {stage_min}-{stage_max}m, '
                  f'AvgR {avg_reward:.2f}, SubGoalAch {subgoal_achieved:.1%}', flush=True)

        # Save checkpoint
        if step > 0 and step % 500 == 0:
            try:
                agent.save(checkpoint_path)
            except Exception as e:
                print(f'Checkpoint save failed: {e}', flush=True)

        # Curriculum advancement / degrade
        stage_steps = step - stage_start_step
        if len(recent_episodes) >= window_size and stage_steps >= stage_min_steps:
            sr = sum(recent_episodes) / len(recent_episodes)

            # Advance: success rate meets threshold
            if sr >= stage_threshold:
                print(f'\n=== CURRICULUM ADVANCE: Stage {current_stage+1} -> {current_stage+2} ===', flush=True)
                print(f'Success rate: {sr:.0%} >= {stage_threshold:.0%}', flush=True)
                print(f'Stage steps: {stage_steps}', flush=True)

                current_stage += 1
                if current_stage >= len(curriculum):
                    print(f'\n=== ALL STAGES COMPLETE! ===', flush=True)
                    break

                stage_min, stage_max, stage_threshold, stage_min_steps, stage_difficulty = curriculum[current_stage]
                stage_start_step = step
                raw_env.difficulty = stage_difficulty
                raw_env._reset_env = make_reset_env(stage_min, stage_max)
                recent_episodes.clear()

                print(f'New goal distance: {stage_min}-{stage_max}m, threshold {stage_threshold:.0%}, '
                      f'difficulty={stage_difficulty}', flush=True)

                stage_path = f'./checkpoints_isaac/manager_ppo_stage{current_stage}.pt'
                try:
                    agent.save(stage_path)
                    print(f'Saved stage checkpoint: {stage_path}', flush=True)
                except Exception as e:
                    print(f'Stage checkpoint save failed: {e}', flush=True)

            # Degrade: success rate critically low after enough training
            elif sr < stage_threshold * 0.3 and stage_steps > 2 * stage_min_steps:
                if current_stage > 0:
                    print(f'\n=== CURRICULUM DEGRADE: Stage {current_stage+1} -> {current_stage} ===', flush=True)
                    print(f'Success rate: {sr:.0%} < {stage_threshold * 0.3:.0%}', flush=True)
                    current_stage -= 1
                    stage_min, stage_max, stage_threshold, stage_min_steps, stage_difficulty = curriculum[current_stage]
                    stage_start_step = step
                    raw_env.difficulty = stage_difficulty
                    raw_env._reset_env = make_reset_env(stage_min, stage_max)
                    recent_episodes.clear()
                    print(f'Reverting to: goal {stage_min}-{stage_max}m, difficulty={stage_difficulty}', flush=True)

            # Force timeout: stuck too long at this stage
            elif stage_steps >= stage_min_steps * MAX_STAGE_TIME_MULT:
                print(f'\n=== STAGE TIMEOUT: Stage {current_stage+1} after {stage_steps} steps ===', flush=True)
                print(f'Success rate: {sr:.0%} (threshold {stage_threshold:.0%})', flush=True)
                if current_stage > 0:
                    current_stage -= 1
                    stage_min, stage_max, stage_threshold, stage_min_steps, stage_difficulty = curriculum[current_stage]
                    stage_start_step = step
                    raw_env.difficulty = stage_difficulty
                    raw_env._reset_env = make_reset_env(stage_min, stage_max)
                    recent_episodes.clear()
                    print(f'Degrading to: Stage {current_stage+1}, goal {stage_min}-{stage_max}m', flush=True)

    # Final save
    agent.save(checkpoint_path)
    print('Manager training complete!', flush=True)

    # 注意: Manager ONNX 导出请使用 export_manager_onnx.py
    # (含正确归一化 + GRU hidden 输入; 此处 manager_actor 是 GRU 递归模型,
    #  直接 torch.onnx.export 会缺 hidden 状态且 obs 维度错误, 产物不可用)
    print('Manager ONNX export: 运行 python export_manager_onnx.py', flush=True)

    hier_env.close()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--start-stage', type=int, default=0, help='Start from this stage (0-indexed)')
    parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint to resume from')
    args = parser.parse_args()
    train(start_stage=args.start_stage, resume_path=args.resume)
