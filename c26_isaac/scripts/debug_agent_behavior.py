#!/usr/bin/env python3
"""Debug agent behavior: check if agent moves toward goal."""
import os
import sys
import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def debug():
    from models.lidar_nav_models import LidarNavActor, LidarNavCritic
    from env.parallel_nav_env import ParallelNavEnv
    from skrl.agents.torch.sac import SAC, SAC_CFG
    from skrl.memories.torch import RandomMemory
    from skrl.resources.preprocessors.torch import RunningStandardScaler

    num_envs = 4
    num_rays = 60
    proprio_dim = 9
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}', flush=True)

    # Create env
    raw_env = ParallelNavEnv(
        num_envs=num_envs, num_rays=num_rays, max_range=10.0,
        dt=0.05, max_steps=50, goal_range=0.5,
        difficulty=0.0, env_spacing=25.0, headless=True,
    )
    print(f'Env created: obs_dim={raw_env.obs_dim}', flush=True)

    # Patch _reset_env to use fixed goals
    original_reset_env = raw_env._reset_env
    directions = [0, np.pi/2, np.pi, 3*np.pi/2]  # right, up, left, down
    def patched_reset_env(env_idx):
        original_reset_env(env_idx)
        ox, oy = raw_env.env_origins[env_idx]
        r = 0.4
        raw_env.goals[env_idx] = [ox + r * np.cos(directions[env_idx]), oy + r * np.sin(directions[env_idx])]
        goal_rel = raw_env.goals[env_idx] - np.array([ox, oy])
        raw_env.prev_dists[env_idx] = np.linalg.norm(np.array([0.0, 0.0]) - goal_rel)
    raw_env._reset_env = patched_reset_env

    # Set initial goals
    for i in range(num_envs):
        ox, oy = raw_env.env_origins[i]
        raw_env.goals[i] = [ox + 0.4 * np.cos(directions[i]), oy + 0.4 * np.sin(directions[i])]
    print(f'Goals set at 0.4m in 4 directions (with patch)', flush=True)

    obs_space = raw_env.single_observation_space
    act_space = raw_env.single_action_space

    # Create agent (same as training)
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
        random_timesteps=0,  # no random exploration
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

    # Load checkpoint if exists
    checkpoint_path = './checkpoints_isaac/c26_curriculum_sac.pt'
    if os.path.exists(checkpoint_path):
        try:
            agent.load(checkpoint_path)
            print(f'Loaded checkpoint: {checkpoint_path}', flush=True)
        except Exception as e:
            print(f'Checkpoint load failed: {e}', flush=True)
    else:
        print('No checkpoint found, using random policy', flush=True)

    # Run 20 steps and print behavior
    obs, _ = raw_env.reset()
    print(f'\nRunning 20 steps...', flush=True)

    for step in range(20):
        obs_tensor = obs.to(device)
        with torch.no_grad():
            actions = agent.act(obs_tensor, states=obs_tensor,
                                timestep=step, timesteps=20)[0]

        next_obs, rewards, terminated, truncated, info = raw_env.step(actions)

        # Print for each env
        for i in range(num_envs):
            pos = next_obs[i, num_rays:num_rays+2].cpu().numpy()
            ox, oy = raw_env.env_origins[i]
            goal_rel = raw_env.goals[i] - np.array([ox, oy])
            dist = np.linalg.norm(pos - goal_rel)
            act = actions[i].cpu().numpy()

            # Goal direction
            goal_dir = goal_rel - pos
            goal_dir_norm = goal_dir / (np.linalg.norm(goal_dir) + 1e-6)

            # Action direction
            act_dir = act[:2] / (np.linalg.norm(act[:2]) + 1e-6)

            # Alignment
            alignment = goal_dir_norm[0] * act_dir[0] + goal_dir_norm[1] * act_dir[1]

            if step % 5 == 0:
                print(f'Step {step} Env {i}: pos={pos}, goal={goal_rel}, dist={dist:.3f}, '
                      f'act={act[:2]}, alignment={alignment:.2f}', flush=True)

        obs = next_obs

    raw_env.close()


if __name__ == '__main__':
    debug()
