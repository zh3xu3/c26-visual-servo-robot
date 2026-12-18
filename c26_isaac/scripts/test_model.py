#!/usr/bin/env python3
"""Load trained model and run navigation episodes with GUI."""
import os
import sys
import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def main():
    from env.isaac_nav_env import IsaacNavEnv
    from models.lidar_nav_models import LidarNavActor, LidarNavCritic
    from skrl.agents.torch.sac import SAC, SAC_CFG
    from skrl.memories.torch import RandomMemory
    from skrl.resources.preprocessors.torch import RunningStandardScaler

    num_rays = 180
    proprio_dim = 9  # 6 proprio + 3 goal-relative
    checkpoint_path = os.path.join('checkpoints_isaac', 'c26_isaac_nav.pt')

    print("Creating environment with GUI...")
    env = IsaacNavEnv(headless=False, num_lidar_rays=num_rays, difficulty=0.3)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    obs_space = env.observation_space
    act_space = env.action_space

    actor = LidarNavActor(obs_space, act_space, device=device, num_rays=num_rays, proprio_dim=proprio_dim)
    critic_1 = LidarNavCritic(obs_space, act_space, device=device, num_rays=num_rays, proprio_dim=proprio_dim)
    critic_2 = LidarNavCritic(obs_space, act_space, device=device, num_rays=num_rays, proprio_dim=proprio_dim)
    target_critic_1 = LidarNavCritic(obs_space, act_space, device=device, num_rays=num_rays, proprio_dim=proprio_dim)
    target_critic_2 = LidarNavCritic(obs_space, act_space, device=device, num_rays=num_rays, proprio_dim=proprio_dim)

    memory = RandomMemory(memory_size=100, num_envs=1, device=device)
    cfg = SAC_CFG(
        gradient_steps=1, batch_size=64, discount_factor=0.99, polyak=0.005,
        learning_rate=(3e-4, 3e-4, 1e-3), random_timesteps=0, learning_starts=0,
        observation_preprocessor=RunningStandardScaler,
        observation_preprocessor_kwargs={'size': num_rays + proprio_dim, 'device': device},
        experiment={'directory': './logs_test', 'experiment_name': 'test'},
    )

    agent = SAC(
        models={'policy': actor, 'critic_1': critic_1, 'critic_2': critic_2,
                'target_critic_1': target_critic_1, 'target_critic_2': target_critic_2},
        memory=memory, cfg=cfg,
        observation_space=obs_space, action_space=act_space, device=device,
    )
    agent.init()

    if os.path.exists(checkpoint_path):
        agent.load(checkpoint_path)
        print(f"Loaded checkpoint: {checkpoint_path}")
    else:
        print(f"No checkpoint found at {checkpoint_path}")
        return

    # Run episodes
    for ep in range(10):
        obs, _ = env.reset()
        total_reward = 0
        for step in range(300):
            obs_t = torch.from_numpy(obs).unsqueeze(0).to(device)
            with torch.no_grad():
                action = agent.act(obs_t, None, timestep=0, timesteps=1)[0]
            action_np = action.cpu().numpy().flatten()
            obs, reward, done, truncated, info = env.step(action_np)
            total_reward += reward

            if done or truncated:
                pos = obs[-6:-4]
                goal = env.goal
                dist = np.linalg.norm(pos - goal)
                success = dist < 0.3
                print(f"Episode {ep+1}: reward={total_reward:.1f}, steps={step+1}, "
                      f"dist={dist:.3f}, {'SUCCESS' if success else 'FAIL'}")
                break
        else:
            print(f"Episode {ep+1}: timeout, reward={total_reward:.1f}")

    env.close()


if __name__ == '__main__':
    main()
