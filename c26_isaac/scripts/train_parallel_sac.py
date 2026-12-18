#!/usr/bin/env python3
"""SAC training with parallel environments for C26 LiDAR navigation."""
import os
import sys
import argparse
import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def train(args):
    from models.lidar_nav_models import LidarNavActor, LidarNavCritic
    from env.parallel_nav_env import ParallelNavEnv
    from skrl.agents.torch.sac import SAC, SAC_CFG
    from skrl.memories.torch import RandomMemory
    from skrl.resources.preprocessors.torch import RunningStandardScaler

    num_envs = args.num_envs
    num_rays = args.num_rays
    proprio_dim = 9
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}, Num envs: {num_envs}, Num rays: {num_rays}', flush=True)

    raw_env = ParallelNavEnv(
        num_envs=num_envs, num_rays=num_rays, max_range=10.0,
        dt=0.05, max_steps=500, goal_range=2.0,
        difficulty=args.initial_difficulty, env_spacing=25.0, headless=True,
    )
    print(f'Env created: {num_envs} envs, obs_dim={raw_env.obs_dim}', flush=True)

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
        learning_rate=(3e-4, 3e-4, 1e-3),
        random_timesteps=500,
        learning_starts=500,
        observation_preprocessor=RunningStandardScaler,
        observation_preprocessor_kwargs={'size': num_rays + proprio_dim, 'device': device},
        experiment={'directory': args.log_dir, 'experiment_name': 'c26_parallel_sac'},
    )

    memory = RandomMemory(memory_size=100000, num_envs=num_envs, device=device)

    agent = SAC(
        models={'policy': actor, 'critic_1': critic_1, 'critic_2': critic_2,
                'target_critic_1': target_critic_1, 'target_critic_2': target_critic_2},
        memory=memory, cfg=cfg,
        observation_space=obs_space, action_space=act_space, device=device,
    )
    agent.init()

    checkpoint_path = os.path.join(args.checkpoint_dir, 'c26_parallel_sac.pt')
    if os.path.exists(checkpoint_path):
        try:
            agent.load(checkpoint_path)
            print(f'Loaded checkpoint: {checkpoint_path}', flush=True)
        except Exception as e:
            print(f'Checkpoint load failed: {e}', flush=True)

    total_timesteps = args.timesteps
    difficulty = args.initial_difficulty
    difficulty_step = 0.1
    success_threshold = 0.55
    window_size = 100
    recent_episodes = []
    episode_count = 0

    obs, _ = raw_env.reset()
    print(f'Training for {total_timesteps} timesteps...', flush=True)

    pid_path = os.path.join(args.checkpoint_dir, 'training.pid')
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    with open(pid_path, 'w') as f:
        f.write(str(os.getpid()))

    for step in range(total_timesteps):
        try:
            obs_tensor = obs.to(device)
            with torch.no_grad():
                actions = agent.act(obs_tensor, states=obs_tensor,
                                    timestep=step, timesteps=total_timesteps)[0]

            next_obs, rewards, terminated, truncated, info = raw_env.step(actions)
            dones = ((terminated + truncated) > 0).squeeze(1).cpu().numpy()

            agent.record_transition(
                observations=obs_tensor, states=obs_tensor,
                actions=actions, rewards=rewards.to(device),
                next_observations=next_obs.to(device),
                next_states=next_obs.to(device),
                terminated=terminated.to(device),
                truncated=truncated.to(device),
                infos=info, timestep=step, timesteps=total_timesteps,
            )

            if step >= cfg.learning_starts:
                agent.pre_interaction(timestep=step, timesteps=total_timesteps)
                agent.post_interaction(timestep=step, timesteps=total_timesteps)

            for i in range(num_envs):
                if dones[i]:
                    pos = next_obs[i, num_rays:num_rays+2].cpu().numpy()
                    ox, oy = raw_env.env_origins[i]
                    goal_rel = raw_env.goals[i] - np.array([ox, oy])
                    dist = np.linalg.norm(pos - goal_rel)
                    success = bool(dist < 0.3)
                    recent_episodes.append(success)
                    if len(recent_episodes) > window_size:
                        recent_episodes.pop(0)
                    episode_count += 1

            obs = next_obs

            if step > 0 and step % 1000 == 0:
                sr = sum(recent_episodes) / len(recent_episodes) if recent_episodes else 0
                print(f'Step {step}, Ep {episode_count}, Success {sr:.0%}, Diff {difficulty:.1f}', flush=True)

            if step > 0 and step % 5000 == 0:
                try:
                    agent.save(checkpoint_path)
                except Exception as e:
                    print(f'Checkpoint save failed: {e}', flush=True)

                if len(recent_episodes) >= window_size:
                    sr = sum(recent_episodes) / len(recent_episodes)
                    if sr >= success_threshold and difficulty < 1.0:
                        difficulty = min(1.0, difficulty + difficulty_step)
                        print(f'\n=== CURRICULUM: Difficulty -> {difficulty:.1f} ===\n', flush=True)
                        raw_env.set_difficulty(difficulty)
                        recent_episodes.clear()

        except Exception as e:
            print(f'Error at step {step}: {e}', flush=True)
            import traceback
            traceback.print_exc()
            obs, _ = raw_env.reset()
            continue

    agent.save(checkpoint_path)
    print('Training complete!', flush=True)
    raw_env.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--timesteps', type=int, default=500000)
    parser.add_argument('--num-envs', type=int, default=8)
    parser.add_argument('--num-rays', type=int, default=60)
    parser.add_argument('--initial-difficulty', type=float, default=0.0)
    parser.add_argument('--log-dir', default='./logs_parallel')
    parser.add_argument('--checkpoint-dir', default='./checkpoints_isaac')
    args = parser.parse_args()
    train(args)
