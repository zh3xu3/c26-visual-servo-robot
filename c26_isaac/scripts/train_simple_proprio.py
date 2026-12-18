#!/usr/bin/env python3
"""SAC training with only proprioceptive info (no LiDAR)."""
import os
import sys
import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def train():
    from env.parallel_nav_env import ParallelNavEnv
    from skrl.agents.torch.sac import SAC, SAC_CFG
    from skrl.memories.torch import RandomMemory
    from skrl.resources.preprocessors.torch import RunningStandardScaler
    import torch.nn as nn
    from skrl.models.torch import Model, GaussianMixin, DeterministicMixin

    num_envs = 8
    num_rays = 60
    proprio_dim = 9
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}, Num envs: {num_envs}', flush=True)

    # Create env
    raw_env = ParallelNavEnv(
        num_envs=num_envs, num_rays=num_rays, max_range=10.0,
        dt=0.05, max_steps=300, goal_range=0.3,
        difficulty=0.0, env_spacing=25.0, headless=True,
    )
    print(f'Env created: obs_dim={raw_env.obs_dim}', flush=True)

    # Patch _reset_env to use fixed 0.3m goal
    original_reset_env = raw_env._reset_env
    def patched_reset_env(env_idx):
        original_reset_env(env_idx)
        ox, oy = raw_env.env_origins[env_idx]
        angle = raw_env._rng.uniform(0, 2 * np.pi)
        r = 0.3
        raw_env.goals[env_idx] = [ox + r * np.cos(angle), oy + r * np.sin(angle)]
        goal_rel = raw_env.goals[env_idx] - np.array([ox, oy])
        raw_env.prev_dists[env_idx] = np.linalg.norm(np.array([0.0, 0.0]) - goal_rel)
    raw_env._reset_env = patched_reset_env

    # Set initial goals
    for i in range(num_envs):
        ox, oy = raw_env.env_origins[i]
        angle = raw_env._rng.uniform(0, 2 * np.pi)
        raw_env.goals[i] = [ox + 0.3 * np.cos(angle), oy + 0.3 * np.sin(angle)]
    print(f'Goals fixed at 0.3m distance', flush=True)

    obs_space = raw_env.single_observation_space
    act_space = raw_env.single_action_space

    # Simple proprio-only actor
    class ProprioActor(GaussianMixin, Model):
        def __init__(self, observation_space, action_space, device=None):
            Model.__init__(self, observation_space=observation_space, action_space=action_space, device=device)
            GaussianMixin.__init__(self, clip_actions=True, clip_log_std=True, min_log_std=-5.0, max_log_std=2.0)
            action_dim = action_space.shape[0]
            self.net = nn.Sequential(
                nn.Linear(proprio_dim, 128), nn.ELU(),
                nn.Linear(128, 128), nn.ELU(),
                nn.Linear(128, action_dim),
            )
            self.log_std_parameter = nn.Parameter(torch.zeros(action_dim))

        def compute(self, inputs, role=''):
            obs = inputs.get("observations")
            if "states" in inputs and inputs["states"] is not None:
                obs = inputs["states"]
            # Use only proprio (last 9 dims)
            proprio = obs[:, -proprio_dim:]
            mean = torch.tanh(self.net(proprio))
            return mean, {"log_std": self.log_std_parameter}

    # Simple proprio-only critic
    class ProprioCritic(DeterministicMixin, Model):
        def __init__(self, observation_space, action_space, device=None):
            Model.__init__(self, observation_space=observation_space, action_space=action_space, device=device)
            DeterministicMixin.__init__(self)
            action_dim = action_space.shape[0]
            self.net = nn.Sequential(
                nn.Linear(proprio_dim + action_dim, 128), nn.ELU(),
                nn.Linear(128, 128), nn.ELU(),
                nn.Linear(128, 1),
            )

        def compute(self, inputs, role=''):
            obs = inputs.get("observations")
            if "states" in inputs and inputs["states"] is not None:
                obs = inputs["states"]
            taken_actions = inputs.get('taken_actions', None)
            proprio = obs[:, -proprio_dim:]
            x = torch.cat([proprio, taken_actions], dim=-1)
            return torch.clamp(self.net(x), -500.0, 500.0), {}

    actor = ProprioActor(obs_space, act_space, device=device)
    critic_1 = ProprioCritic(obs_space, act_space, device=device)
    critic_2 = ProprioCritic(obs_space, act_space, device=device)
    target_critic_1 = ProprioCritic(obs_space, act_space, device=device)
    target_critic_2 = ProprioCritic(obs_space, act_space, device=device)

    cfg = SAC_CFG(
        gradient_steps=1,
        batch_size=1024,
        discount_factor=0.99,
        polyak=0.005,
        learning_rate=(1e-4, 1e-4, 3e-4),
        random_timesteps=2000,
        learning_starts=2000,
        observation_preprocessor=RunningStandardScaler,
        observation_preprocessor_kwargs={'size': num_rays + proprio_dim, 'device': device},
        experiment={'directory': './logs_proprio', 'experiment_name': 'sac_proprio'},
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
    checkpoint_path = './checkpoints_isaac/c26_proprio.pt'
    if os.path.exists(checkpoint_path):
        try:
            agent.load(checkpoint_path)
            print(f'Loaded checkpoint: {checkpoint_path}', flush=True)
        except Exception as e:
            print(f'Checkpoint load failed: {e}', flush=True)

    print(f'Agent initialized, starting training', flush=True)

    # Training loop
    total_steps = 100000
    obs, _ = raw_env.reset()
    episode_count = 0
    success_count = 0
    recent_episodes = []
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
                success = dist < 0.3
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
            print(f'Step {step}, Ep {episode_count}, Success {sr:.0%}', flush=True)

        # Save checkpoint
        if step > 0 and step % 5000 == 0:
            try:
                agent.save(checkpoint_path)
            except Exception as e:
                print(f'Checkpoint save failed: {e}', flush=True)

    agent.save(checkpoint_path)
    print('Training complete!', flush=True)
    raw_env.close()


if __name__ == '__main__':
    train()
