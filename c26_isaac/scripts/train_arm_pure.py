#!/usr/bin/env python3
"""C26 机械臂训练 - 纯 Python FK 环境 (无 Isaac Sim)

快速验证学习算法是否工作。

用法:
    python train_arm_pure.py --epochs 100
"""
import os
import sys
import torch
import torch.nn as nn
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ============ FK 计算 ============

def compute_fk(joint_angles):
    """
    计算末端执行器位置 (相对于 arm_base)
    Args:
        joint_angles: (N, 6) 关节角度 (rad)
    Returns:
        ee_pos: (N, 3) 末端执行器位置
    """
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

    axes = [0, 1, 1, 1, 0, 1]  # 0=Z(yaw), 1=Y(pitch)

    pos = torch.zeros(batch_size, 3, device=device)
    R = torch.eye(3, device=device).unsqueeze(0).expand(batch_size, -1, -1).clone()

    for i in range(6):
        theta = joint_angles[:, i]
        axis = axes[i]
        offset = offsets[i]

        if axis == 0:  # Z 轴旋转
            cos_t = torch.cos(theta)
            sin_t = torch.sin(theta)
            R_joint = torch.zeros(batch_size, 3, 3, device=device)
            R_joint[:, 0, 0] = cos_t
            R_joint[:, 0, 1] = -sin_t
            R_joint[:, 1, 0] = sin_t
            R_joint[:, 1, 1] = cos_t
            R_joint[:, 2, 2] = 1.0
        else:  # Y 轴旋转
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


# ============ 纯 Python 环境 ============

class PureArmEnv:
    """纯 Python 机械臂环境 (无物理仿真)"""

    def __init__(self, num_envs=64):
        self.num_envs = num_envs
        self.obs_dim = 21  # joint_angles(6) + ee_pos(3) + target_pos(3) + error(3) + prev_action(6)
        self.action_dim = 6  # 只控制 6 个关节
        self.max_steps = 100

        self.joint_angles = np.zeros((num_envs, 6))
        self.target_pos = np.zeros((num_envs, 3))
        self.step_count = 0
        self.prev_actions = np.zeros((num_envs, 6))

    def _random_target(self):
        """生成随机目标 (在工作空间内)"""
        # 臂总长 ~0.485m, 工作空间半径 ~0.3-0.4m
        # 用球坐标生成
        r = np.random.uniform(0.1, 0.35)
        theta = np.random.uniform(-np.pi, np.pi)
        phi = np.random.uniform(np.pi * 0.2, np.pi * 0.8)  # 不要太朝上或太朝下
        x = r * np.sin(phi) * np.cos(theta)
        y = r * np.sin(phi) * np.sin(theta)
        z = -r * np.cos(phi)  # 负 Z 方向 (向下)
        return np.array([x, y, z])

    def get_obs(self):
        joint_tensor = torch.tensor(self.joint_angles, dtype=torch.float32)
        ee_pos = compute_fk(joint_tensor).numpy()

        obs = np.zeros((self.num_envs, self.obs_dim))
        for i in range(self.num_envs):
            error = self.target_pos[i] - ee_pos[i]
            obs[i] = np.concatenate([
                self.joint_angles[i],  # 6
                ee_pos[i],             # 3
                self.target_pos[i],    # 3
                error,                 # 3
                self.prev_actions[i],  # 6
            ])

        return torch.tensor(obs, dtype=torch.float32), ee_pos

    def step(self, actions):
        actions_np = actions.detach().cpu().numpy()

        # 动作是关节角度增量
        self.joint_angles += actions_np * 0.1  # scale 0.1 rad/step
        self.joint_angles = np.clip(self.joint_angles, -2.356, 2.356)
        self.prev_actions = actions_np.copy()

        self.step_count += 1

        # 计算 EE 位置
        joint_tensor = torch.tensor(self.joint_angles, dtype=torch.float32)
        ee_pos = compute_fk(joint_tensor).numpy()

        # 奖励
        rewards = np.zeros(self.num_envs)
        for i in range(self.num_envs):
            dist = np.linalg.norm(ee_pos[i] - self.target_pos[i])
            rewards[i] = -dist * 10.0

            # 成功奖励
            if dist < 0.02:
                rewards[i] += 100.0
            elif dist < 0.05:
                rewards[i] += 50.0
            elif dist < 0.1:
                rewards[i] += 20.0

        done = self.step_count >= self.max_steps
        dones = np.array([done] * self.num_envs)

        obs, _ = self.get_obs()
        return obs, torch.tensor(rewards, dtype=torch.float32), dones, ee_pos

    def reset(self):
        self.step_count = 0
        self.prev_actions = np.zeros((self.num_envs, 6))
        for i in range(self.num_envs):
            self.target_pos[i] = self._random_target()
            # 随机初始关节角度
            self.joint_angles[i] = np.random.uniform(-0.5, 0.5, 6)

        obs, ee_pos = self.get_obs()
        return obs, ee_pos


# ============ Actor-Critic ============

class ArmActor(nn.Module):
    def __init__(self, obs_dim=18, action_dim=6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
            nn.Tanh(),
        )

    def forward(self, obs):
        return self.net(obs)


class ArmCritic(nn.Module):
    def __init__(self, obs_dim=18):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, obs):
        return self.net(obs)


# ============ PPO 训练 ============

def train_ppo(epochs=100, num_envs=64):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    env = PureArmEnv(num_envs=num_envs)
    print(f'Env: obs_dim={env.obs_dim}, action_dim={env.action_dim}, num_envs={num_envs}')

    actor = ArmActor(env.obs_dim, env.action_dim).to(device)
    critic = ArmCritic(env.obs_dim).to(device)

    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=1e-3)
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=1e-3)

    gamma = 0.99
    gae_lambda = 0.95
    clip_ratio = 0.2
    epochs_per_update = 10
    entropy_coef = 0.01

    best_success = 0.0

    print('Training...')
    for epoch in range(epochs):
        obs, ee_pos = env.reset()
        obs_list, action_list, reward_list, value_list = [], [], [], []

        for step in range(env.max_steps):
            obs_tensor = obs.to(device)

            with torch.no_grad():
                action_mean = actor(obs_tensor)
                action_std = torch.ones_like(action_mean) * 0.2  # 更大探索
                dist = torch.distributions.Normal(action_mean, action_std)
                action = dist.sample()
                value = critic(obs_tensor)

            next_obs, reward, done, next_ee = env.step(action)

            obs_list.append(obs)
            action_list.append(action)
            reward_list.append(reward)
            value_list.append(value)

            obs = next_obs
            ee_pos = next_ee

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
            old_dist = torch.distributions.Normal(old_action_mean, 0.2)
            old_log_probs = old_dist.log_prob(action_all).sum(dim=-1)

        for _ in range(epochs_per_update):
            action_mean = actor(obs_all)
            dist = torch.distributions.Normal(action_mean, 0.2)
            log_probs = dist.log_prob(action_all).sum(dim=-1)

            ratio = torch.exp(log_probs - old_log_probs)
            surr1 = ratio * advantages_all
            surr2 = torch.clamp(ratio, 1 - clip_ratio, 1 + clip_ratio) * advantages_all
            actor_loss = -torch.min(surr1, surr2).mean()

            entropy = dist.entropy().sum(dim=-1).mean()
            actor_loss -= entropy_coef * entropy

            actor_optimizer.zero_grad()
            actor_loss.backward()
            actor_optimizer.step()

            values_pred = critic(obs_all).squeeze()
            critic_loss = nn.MSELoss()(values_pred, returns_all)

            critic_optimizer.zero_grad()
            critic_loss.backward()
            critic_optimizer.step()

        # 统计
        total_reward = rewards.sum().item()
        dists = np.linalg.norm(ee_pos - env.target_pos, axis=1)
        success_rate = (dists < 0.05).mean()
        avg_dist = dists.mean()

        print(f'Epoch {epoch+1}/{epochs}, Reward: {total_reward:.0f}, '
              f'AvgDist: {avg_dist:.3f}, Success: {success_rate:.1%}')

        if success_rate > best_success:
            best_success = success_rate
            print(f'  -> New best: {success_rate:.1%}')

    # 导出
    actor.eval()
    example_obs = torch.randn(1, env.obs_dim).to(device)
    scripted = torch.jit.trace(actor, example_obs)
    scripted.save('./checkpoints_isaac/arm_actor_ts.pt')
    print('Exported: arm_actor_ts.pt')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--num-envs', type=int, default=64)
    args = parser.parse_args()

    train_ppo(args.epochs, args.num_envs)
