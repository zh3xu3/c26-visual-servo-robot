#!/usr/bin/env python3
"""C26 机械臂训练 v5 - 连续奖励优化

核心改进:
1. 连续奖励 (非阶梯式)
2. 保持较大探索 (action_std 不衰减到 0.1)
3. 更稳定的训练

用法:
    python train_arm_v5.py --epochs 4000
"""
import os
import sys
import torch
import torch.nn as nn
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def compute_fk(joint_angles):
    """计算末端执行器位置"""
    batch_size = joint_angles.shape[0]
    device = joint_angles.device

    offsets = [
        (0, 0, -0.08),
        (0, 0, -0.18),
        (0, 0, -0.13),
        (0, 0, -0.04),
        (0, 0, -0.03),
        (0, 0, -0.025),
    ]

    axes = [0, 1, 1, 1, 0, 1]

    pos = torch.zeros(batch_size, 3, device=device)
    R = torch.eye(3, device=device).unsqueeze(0).expand(batch_size, -1, -1).clone()

    for i in range(6):
        theta = joint_angles[:, i]
        axis = axes[i]
        offset = offsets[i]

        if axis == 0:
            cos_t = torch.cos(theta)
            sin_t = torch.sin(theta)
            R_joint = torch.zeros(batch_size, 3, 3, device=device)
            R_joint[:, 0, 0] = cos_t
            R_joint[:, 0, 1] = -sin_t
            R_joint[:, 1, 0] = sin_t
            R_joint[:, 1, 1] = cos_t
            R_joint[:, 2, 2] = 1.0
        else:
            cos_t = torch.cos(theta)
            sin_t = torch.sin(theta)
            R_joint = torch.zeros(batch_size, 3, 3, device=device)
            R_joint[:, 0, 0] = cos_t
            R_joint[:, 0, 2] = sin_t
            R_joint[:, 1, 1] = 1.0
            R_joint[:, 2, 0] = -sin_t
            R_joint[:, 2, 2] = cos_t

        R = torch.bmm(R, R_joint)
        offset_vec = torch.tensor(offset, dtype=torch.float32, device=device).unsqueeze(0).expand(batch_size, -1)
        pos = pos + torch.bmm(R, offset_vec.unsqueeze(-1)).squeeze(-1)

    return pos


class ArmEnvV5:
    """连续奖励环境"""

    def __init__(self, num_envs=200):
        self.num_envs = num_envs
        self.obs_dim = 21
        self.action_dim = 6
        self.max_steps = 100

        self.joint_angles = np.zeros((num_envs, 6))
        self.target_pos = np.zeros((num_envs, 3))
        self.step_count = 0
        self.prev_actions = np.zeros((num_envs, 6))

        # 课程学习
        self.curriculum_level = 0
        self.curriculum_steps = 0
        self.curriculum_interval = 200
        self.r_ranges = [
            (0.05, 0.15),
            (0.10, 0.20),
            (0.15, 0.25),
            (0.20, 0.30),
            (0.25, 0.35),
            (0.10, 0.25),
            (0.15, 0.30),
            (0.20, 0.35),
            (0.10, 0.35),
            (0.10, 0.35),
        ]

    def _random_target(self):
        r_min, r_max = self.r_ranges[self.curriculum_level]
        r = np.random.uniform(r_min, r_max)
        theta = np.random.uniform(-np.pi, np.pi)
        phi = np.random.uniform(np.pi * 0.2, np.pi * 0.8)
        x = r * np.sin(phi) * np.cos(theta)
        y = r * np.sin(phi) * np.sin(theta)
        z = -r * np.cos(phi)
        return np.array([x, y, z])

    def get_obs(self):
        joint_tensor = torch.tensor(self.joint_angles, dtype=torch.float32)
        ee_pos = compute_fk(joint_tensor).numpy()

        obs = np.zeros((self.num_envs, self.obs_dim))
        for i in range(self.num_envs):
            error = self.target_pos[i] - ee_pos[i]
            obs[i] = np.concatenate([
                self.joint_angles[i],
                ee_pos[i],
                self.target_pos[i],
                error,
                self.prev_actions[i],
            ])

        return torch.tensor(obs, dtype=torch.float32), ee_pos

    def step(self, actions):
        actions_np = actions.detach().cpu().numpy()

        self.joint_angles += actions_np * 0.1
        self.joint_angles = np.clip(self.joint_angles, -2.356, 2.356)
        self.prev_actions = actions_np.copy()

        self.step_count += 1
        self.curriculum_steps += 1

        joint_tensor = torch.tensor(self.joint_angles, dtype=torch.float32)
        ee_pos = compute_fk(joint_tensor).numpy()

        # 连续奖励设计
        rewards = np.zeros(self.num_envs)
        for i in range(self.num_envs):
            dist = np.linalg.norm(ee_pos[i] - self.target_pos[i])

            # 1. 连续距离惩罚 (指数衰减)
            rewards[i] = -dist * 100.0  # 强烈的连续信号

            # 2. 接近奖励 (连续)
            if dist < 0.1:
                rewards[i] += (0.1 - dist) * 500.0  # 越近奖励越大

            # 3. 成功奖励
            if dist < 0.02:
                rewards[i] += 1000.0  # 精确到达
            elif dist < 0.05:
                rewards[i] += 500.0   # 成功

            # 4. 进步奖励 (每一步都鼓励接近)
            if self.step_count > 1:
                prev_dist = np.linalg.norm(self.prev_ee_pos[i] - self.target_pos[i])
                progress = prev_dist - dist  # 正值 = 接近
                rewards[i] += progress * 200.0  # 强烈的进步信号

            # 5. 动作惩罚 (鼓励平滑动作)
            action_magnitude = np.linalg.norm(actions_np[i])
            rewards[i] -= action_magnitude * 0.5

        self.prev_ee_pos = ee_pos.copy()

        done = self.step_count >= self.max_steps
        dones = np.array([done] * self.num_envs)

        obs, _ = self.get_obs()
        return obs, torch.tensor(rewards, dtype=torch.float32), dones, ee_pos

    def reset(self):
        self.step_count = 0
        self.prev_actions = np.zeros((self.num_envs, 6))

        for i in range(self.num_envs):
            self.target_pos[i] = self._random_target()
            self.joint_angles[i] = np.random.uniform(-0.5, 0.5, 6)

        self.prev_ee_pos = compute_fk(torch.tensor(self.joint_angles, dtype=torch.float32)).numpy()

        obs, ee_pos = self.get_obs()
        return obs, ee_pos

    def update_curriculum(self, success_rate):
        if self.curriculum_steps >= self.curriculum_interval:
            self.curriculum_steps = 0
            if success_rate > 0.5 and self.curriculum_level < 9:
                self.curriculum_level += 1
                print(f'  -> 课程升级到 Level {self.curriculum_level}')
            elif success_rate < 0.2 and self.curriculum_level > 0:
                self.curriculum_level -= 1
                print(f'  -> 课程降级到 Level {self.curriculum_level}')


class ArmActorV5(nn.Module):
    def __init__(self, obs_dim=21, action_dim=6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
            nn.Tanh(),
        )

    def forward(self, obs):
        return self.net(obs)


class ArmCriticV5(nn.Module):
    def __init__(self, obs_dim=21):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, obs):
        return self.net(obs)


def train_ppo_v5(epochs=4000, num_envs=200):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    env = ArmEnvV5(num_envs=num_envs)
    print(f'Env: obs_dim={env.obs_dim}, action_dim={env.action_dim}, num_envs={num_envs}')

    actor = ArmActorV5(env.obs_dim, env.action_dim).to(device)
    critic = ArmCriticV5(env.obs_dim).to(device)

    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=3e-4)
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=3e-4)

    actor_scheduler = torch.optim.lr_scheduler.StepLR(actor_optimizer, step_size=1000, gamma=0.5)
    critic_scheduler = torch.optim.lr_scheduler.StepLR(critic_optimizer, step_size=1000, gamma=0.5)

    gamma = 0.99
    gae_lambda = 0.95
    clip_ratio = 0.2
    epochs_per_update = 10
    entropy_coef = 0.02

    # 关键改进: 保持较大探索
    initial_action_std = 0.3
    final_action_std = 0.15  # 不衰减到 0.1，保持 0.15
    std_decay_epochs = 2000

    best_success = 0.0
    best_model_path = './checkpoints_isaac/arm_actor_v5_best.pt'

    print('Training v5 (continuous reward)...')
    for epoch in range(epochs):
        if epoch < std_decay_epochs:
            action_std = initial_action_std - (initial_action_std - final_action_std) * (epoch / std_decay_epochs)
        else:
            action_std = final_action_std

        obs, ee_pos = env.reset()
        obs_list, action_list, reward_list, value_list = [], [], [], []

        for step in range(env.max_steps):
            obs_tensor = obs.to(device)
            with torch.no_grad():
                action_mean = actor(obs_tensor)
                action_std_tensor = torch.ones_like(action_mean) * action_std
                dist = torch.distributions.Normal(action_mean, action_std_tensor)
                action = dist.sample()
                value = critic(obs_tensor)

            next_obs, reward, done, next_ee = env.step(action)
            obs_list.append(obs)
            action_list.append(action)
            reward_list.append(reward)
            value_list.append(value)
            obs = next_obs
            ee_pos = next_ee

        final_dists = np.linalg.norm(ee_pos - env.target_pos, axis=1)
        successes = final_dists < 0.05
        success_rate = successes.mean()

        env.update_curriculum(success_rate)

        # GAE
        returns = []
        advantages = []
        R = torch.zeros(num_envs).to(device)
        A = torch.zeros(num_envs).to(device)

        values = torch.cat(value_list).squeeze(-1).to(device)
        rewards = torch.cat(reward_list).to(device)

        T = env.max_steps
        values_tn = values.view(T, num_envs)
        rewards_tn = rewards.view(T, num_envs)

        for t in reversed(range(T)):
            if t == T - 1:
                next_value = torch.zeros(num_envs).to(device)
            else:
                next_value = values_tn[t + 1]
            delta = rewards_tn[t] + gamma * next_value - values_tn[t]
            A = delta + gamma * gae_lambda * A
            R = rewards_tn[t] + gamma * R
            returns.insert(0, R.clone())
            advantages.insert(0, A.clone())

        returns_all = torch.cat(returns)
        advantages_all = torch.cat(advantages)
        advantages_all = (advantages_all - advantages_all.mean()) / (advantages_all.std() + 1e-8)

        obs_all = torch.cat(obs_list).to(device)
        action_all = torch.cat(action_list).to(device)

        with torch.no_grad():
            old_action_mean = actor(obs_all)
            old_dist = torch.distributions.Normal(old_action_mean, action_std)
            old_log_probs = old_dist.log_prob(action_all).sum(dim=-1)

        for _ in range(epochs_per_update):
            action_mean = actor(obs_all)
            dist = torch.distributions.Normal(action_mean, action_std)
            log_probs = dist.log_prob(action_all).sum(dim=-1)

            ratio = torch.exp(log_probs - old_log_probs)
            surr1 = ratio * advantages_all
            surr2 = torch.clamp(ratio, 1 - clip_ratio, 1 + clip_ratio) * advantages_all
            actor_loss = -torch.min(surr1, surr2).mean()
            entropy = dist.entropy().sum(dim=-1).mean()
            actor_loss -= entropy_coef * entropy

            actor_optimizer.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
            actor_optimizer.step()

            values_pred = critic(obs_all).squeeze()
            critic_loss = nn.MSELoss()(values_pred, returns_all)
            critic_optimizer.zero_grad()
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 0.5)
            critic_optimizer.step()

        actor_scheduler.step()
        critic_scheduler.step()

        total_reward = rewards.sum().item()
        avg_dist = final_dists.mean()

        if (epoch + 1) % 10 == 0:
            print(f'Epoch {epoch+1}/{epochs}, Reward: {total_reward:.0f}, '
                  f'AvgDist: {avg_dist:.3f}, Success: {success_rate:.1%}, '
                  f'Level: {env.curriculum_level}, Std: {action_std:.3f}')

        if success_rate > best_success:
            best_success = success_rate
            actor.eval()
            example_obs = torch.randn(1, env.obs_dim).to(device)
            scripted = torch.jit.trace(actor, example_obs)
            scripted.save(best_model_path)
            print(f'  -> New best: {success_rate:.1%}, saved to {best_model_path}')
            actor.train()

    actor.eval()
    example_obs = torch.randn(1, env.obs_dim).to(device)
    scripted = torch.jit.trace(actor, example_obs)
    scripted.save('./checkpoints_isaac/arm_actor_v5.pt')
    print(f'\nTraining complete. Best success: {best_success:.1%}')
    print(f'Best model: {best_model_path}')
    print(f'Final model: arm_actor_v5.pt')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=4000)
    parser.add_argument('--num-envs', type=int, default=200)
    args = parser.parse_args()

    train_ppo_v5(args.epochs, args.num_envs)
