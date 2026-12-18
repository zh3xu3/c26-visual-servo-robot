#!/usr/bin/env python3
"""Minimal SAC test: very close goals (0.3m) to verify training works."""
import os
import sys
import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_train():
    from models.lidar_nav_models import LidarNavActor, LidarNavCritic
    from env.parallel_nav_env import ParallelNavEnv
    from skrl.agents.torch.sac import SAC, SAC_CFG
    from skrl.memories.torch import RandomMemory
    from skrl.resources.preprocessors.torch import RunningStandardScaler

    num_envs = 4
    num_rays = 30  # fewer rays = faster
    proprio_dim = 9
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}', flush=True)

    # Create env with very close goals
    raw_env = ParallelNavEnv(
        num_envs=num_envs, num_rays=num_rays, max_range=5.0,
        dt=0.05, max_steps=100, goal_range=0.3,  # very close goals
        difficulty=0.0, env_spacing=25.0, headless=True,
    )
    print(f'Env created: obs_dim={raw_env.obs_dim}', flush=True)

    # Override: monkey-patch _reset_env to use closer goals
    original_reset_env = raw_env._reset_env
    def patched_reset_env(env_idx):
        original_reset_env(env_idx)
        # After reset, override goal to be very close
        ox, oy = raw_env.env_origins[env_idx]
        angle = raw_env._rng.uniform(0, 2 * np.pi)
        r = raw_env._rng.uniform(0.15, 0.25)
        raw_env.goals[env_idx] = [ox + r * np.cos(angle), oy + r * np.sin(angle)]
        # Update prev_dist
        goal_rel = raw_env.goals[env_idx] - np.array([ox, oy])
        raw_env.prev_dists[env_idx] = np.linalg.norm(np.array([0.0, 0.0]) - goal_rel)
    raw_env._reset_env = patched_reset_env

    # Also patch the initial reset
    for i in range(num_envs):
        ox, oy = raw_env.env_origins[i]
        angle = raw_env._rng.uniform(0, 2 * np.pi)
        r = raw_env._rng.uniform(0.15, 0.25)
        raw_env.goals[i] = [ox + r * np.cos(angle), oy + r * np.sin(angle)]
    print(f'Goals set to 0.15-0.25m range (with patch)', flush=True)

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
        random_timesteps=100,
        learning_starts=100,
        observation_preprocessor=RunningStandardScaler,
        observation_preprocessor_kwargs={'size': num_rays + proprio_dim, 'device': device},
        experiment={'directory': './logs_test', 'experiment_name': 'sac_test'},
    )

    memory = RandomMemory(memory_size=10000, num_envs=num_envs, device=device)

    agent = SAC(
        models={'policy': actor, 'critic_1': critic_1, 'critic_2': critic_2,
                'target_critic_1': target_critic_1, 'target_critic_2': target_critic_2},
        memory=memory, cfg=cfg,
        observation_space=obs_space, action_space=act_space, device=device,
    )
    agent.init()
    print('Agent initialized', flush=True)

    # Training loop
    total_steps = 3000
    obs, _ = raw_env.reset()
    episode_count = 0
    success_count = 0
    episode_lengths = []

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

        # Debug: print first 10 steps
        if step < 10:
            act_np = actions[0].cpu().numpy()
            pos0 = obs[0, num_rays:num_rays+2].cpu().numpy()
            goal0 = raw_env.goals[0] - np.array(raw_env.env_origins[0])
            dist0 = np.linalg.norm(pos0 - goal0)
            min_lidar = obs[0, :num_rays].min().item()
            print(f'Step {step}: pos={pos0}, goal={goal0}, dist={dist0:.3f}, '
                  f'act={act_np}, min_lidar={min_lidar:.2f}', flush=True)

        # Check episodes
        for i in range(num_envs):
            if dones[i]:
                pos = next_obs[i, num_rays:num_rays+2].cpu().numpy()
                ox, oy = raw_env.env_origins[i]
                goal_rel = raw_env.goals[i] - np.array([ox, oy])
                dist = np.linalg.norm(pos - goal_rel)
                terminated_i = terminated[i].item()
                truncated_i = truncated[i].item()
                min_lidar = next_obs[i, :num_rays].min().item()
                success = dist < 0.3
                if success:
                    success_count += 1
                episode_count += 1
                # Print first 5 episodes in detail
                if episode_count <= 5:
                    reason = "arrival" if success else ("collision" if terminated_i and min_lidar < 0.12 else ("stuck" if terminated_i else "timeout"))
                    print(f'  EP {episode_count}: dist={dist:.3f}, min_lidar={min_lidar:.2f}, '
                          f'term={terminated_i}, trunc={truncated_i}, reason={reason}', flush=True)

        obs = next_obs

        if step % 500 == 0:
            sr = success_count / max(episode_count, 1)
            avg_len = np.mean(episode_lengths[-50:]) if episode_lengths else 0
            print(f'=== Step {step}, Episodes {episode_count}, Success {sr:.0%}, AvgLen={avg_len:.0f} ===', flush=True)

    final_sr = success_count / max(episode_count, 1)
    print(f'\nFinal: {episode_count} episodes, {success_count} success ({final_sr:.0%})', flush=True)
    raw_env.close()


if __name__ == '__main__':
    test_train()
