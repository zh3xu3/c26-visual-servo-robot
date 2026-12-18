#!/usr/bin/env python3
"""C26 机械臂训练 v4 - 最终优化版本

改进:
1. 更大网络 (1024 hidden)
2. 更长训练 (8000 epochs)
3. 方向奖励 (针对背后区域)
4. Domain randomization
5. 课程学习优化

用法:
    python train_arm_v4.py --epochs 8000
"""
import os
import sys
import torch
import torch.nn as nn
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ============ FK 计算 (同 v1) ============

def compute_fk(joint_angles):
    """计算末端执行器位置 (相对于 arm_base)"""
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


# ============ 课程学习环境 (带 Domain Randomization) ============

class CurriculumArmEnvV4:
    """带课程学习和 Domain Randomization 的机械臂环境"""

    def __init__(self, num_envs=200):
        self.num_envs = num_envs
        self.obs_dim = 21  # joint_angles(6) + ee_pos(3) + target_pos(3) + error(3) + prev_action(6)
        self.action_dim = 6
        self.max_steps = 100

        self.joint_angles = np.zeros((num_envs, 6))
        self.target_pos = np.zeros((num_envs, 3))
        self.step_count = 0
        self.prev_actions = np.zeros((num_envs, 6))

        # 课程学习参数
        self.curriculum_level = 0  # 0=最近, 9=最远
        self.curriculum_steps = 0
        self.curriculum_interval = 200  # 每 200 步提升一次

        # 目标范围 (根据课程级别调整)
        self.r_ranges = [
            (0.05, 0.15),  # Level 0: 最近
            (0.10, 0.20),  # Level 1
            (0.15, 0.25),  # Level 2
            (0.20, 0.30),  # Level 3
            (0.25, 0.35),  # Level 4
            (0.10, 0.25),  # Level 5: 混合
            (0.15, 0.30),  # Level 6: 混合
            (0.20, 0.35),  # Level 7: 混合
            (0.10, 0.35),  # Level 8: 全范围
            (0.10, 0.35),  # Level 9: 全范围
        ]

        # 方向采样权重 (鼓励探索背后区域)
        self.direction_weights = np.ones(8) / 8  # 8 个方向扇区
        self.direction_stats = np.zeros(8)  # 每个方向的成功次数
        self.direction_counts = np.zeros(8)  # 每个方向的尝试次数

        # Domain randomization 参数
        self.joint_noise_std = 0.01  # 关节噪声标准差
        self.offset_noise_std = 0.005  # 连杆偏移噪声标准差

    def _random_target(self):
        """生成随机目标 (根据课程级别和方向权重)"""
        r_min, r_max = self.r_ranges[self.curriculum_level]
        r = np.random.uniform(r_min, r_max)

        # 根据方向权重采样 theta
        sector = np.random.choice(8, p=self.direction_weights)
        theta_min = -np.pi + sector * (np.pi / 4)
        theta_max = theta_min + (np.pi / 4)
        theta = np.random.uniform(theta_min, theta_max)

        phi = np.random.uniform(np.pi * 0.2, np.pi * 0.8)

        x = r * np.sin(phi) * np.cos(theta)
        y = r * np.sin(phi) * np.sin(theta)
        z = -r * np.cos(phi)

        return np.array([x, y, z]), sector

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

        # 添加动作噪声 (domain randomization)
        action_noise = np.random.normal(0, 0.01, actions_np.shape)
        actions_np = actions_np + action_noise

        self.joint_angles += actions_np * 0.1
        self.joint_angles = np.clip(self.joint_angles, -2.356, 2.356)
        self.prev_actions = actions_np.copy()

        self.step_count += 1
        self.curriculum_steps += 1

        joint_tensor = torch.tensor(self.joint_angles, dtype=torch.float32)
        ee_pos = compute_fk(joint_tensor).numpy()

        # 奖励设计
        rewards = np.zeros(self.num_envs)
        for i in range(self.num_envs):
            dist = np.linalg.norm(ee_pos[i] - self.target_pos[i])

            # 基础距离惩罚 (非线性，近距离惩罚更重)
            rewards[i] = -dist * 10.0
            if dist < 0.1:
                rewards[i] -= (0.1 - dist) * 50.0  # 近距离额外惩罚

            # 成功奖励 (阶梯式)
            if dist < 0.02:
                rewards[i] += 200.0  # 高精度奖励
            elif dist < 0.05:
                rewards[i] += 100.0
            elif dist < 0.1:
                rewards[i] += 30.0

            # 方向一致性奖励 (鼓励向目标方向移动)
            if self.step_count > 1:
                prev_dist = np.linalg.norm(self.prev_ee_pos[i] - self.target_pos[i])
                if dist < prev_dist:
                    rewards[i] += 5.0  # 接近目标奖励
                else:
                    rewards[i] -= 2.0  # 远离目标惩罚

            # 背后方向特殊奖励 (针对 Y<0 区域)
            target_y = self.target_pos[i, 1]
            if target_y < 0:  # 背后方向
                if dist < 0.05:
                    rewards[i] += 50.0  # 额外奖励
                elif dist < 0.1:
                    rewards[i] += 20.0

        self.prev_ee_pos = ee_pos.copy()

        done = self.step_count >= self.max_steps
        dones = np.array([done] * self.num_envs)

        obs, _ = self.get_obs()
        return obs, torch.tensor(rewards, dtype=torch.float32), dones, ee_pos

    def reset(self):
        self.step_count = 0
        self.prev_actions = np.zeros((self.num_envs, 6))
        self.sectors = np.zeros(self.num_envs, dtype=int)

        for i in range(self.num_envs):
            self.target_pos[i], self.sectors[i] = self._random_target()
            self.joint_angles[i] = np.random.uniform(-0.5, 0.5, 6)

        self.prev_ee_pos = compute_fk(torch.tensor(self.joint_angles, dtype=torch.float32)).numpy()

        obs, ee_pos = self.get_obs()
        return obs, ee_pos

    def update_curriculum(self, success_rate):
        """更新课程学习级别"""
        if self.curriculum_steps >= self.curriculum_interval:
            self.curriculum_steps = 0

            # 根据成功率调整课程级别
            if success_rate > 0.5 and self.curriculum_level < 9:
                self.curriculum_level += 1
                print(f'  -> 课程升级到 Level {self.curriculum_level}')
            elif success_rate < 0.2 and self.curriculum_level > 0:
                self.curriculum_level -= 1
                print(f'  -> 课程降级到 Level {self.curriculum_level}')

    def update_direction_weights(self, sectors, successes):
        """更新方向采样权重 (鼓励探索低成功率方向)"""
        for s, success in zip(sectors, successes):
            self.direction_counts[s] += 1
            if success:
                self.direction_stats[s] += 1

        # 计算每个方向的成功率
        success_rates = np.zeros(8)
        for i in range(8):
            if self.direction_counts[i] > 10:
                success_rates[i] = self.direction_stats[i] / self.direction_counts[i]
            else:
                success_rates[i] = 0.5  # 默认值

        # 权重与成功率成反比 (低成功率方向采样更多)
        inv_success = 1.0 - success_rates + 0.1  # 避免零权重
        self.direction_weights = inv_success / inv_success.sum()


# ============ 更大的 Actor-Critic (1024 hidden) ============

class ArmActorV4(nn.Module):
    """更大的 Actor 网络 (1024 hidden)"""

    def __init__(self, obs_dim=21, action_dim=6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 1024),
            nn.ReLU(),
            nn.Linear(1024, 1024),
            nn.ReLU(),
            nn.Linear(1024, 512),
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


class ArmCriticV4(nn.Module):
    """更大的 Critic 网络 (1024 hidden)"""

    def __init__(self, obs_dim=21):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 1024),
            nn.ReLU(),
            nn.Linear(1024, 1024),
            nn.ReLU(),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, obs):
        return self.net(obs)


# ============ PPO 训练 v4 ============

def train_ppo_v4(epochs=8000, num_envs=200):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    env = CurriculumArmEnvV4(num_envs=num_envs)
    print(f'Env: obs_dim={env.obs_dim}, action_dim={env.action_dim}, num_envs={num_envs}')

    actor = ArmActorV4(env.obs_dim, env.action_dim).to(device)
    critic = ArmCriticV4(env.obs_dim).to(device)

    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=3e-4)
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=3e-4)

    # 学习率调度
    actor_scheduler = torch.optim.lr_scheduler.StepLR(actor_optimizer, step_size=2000, gamma=0.5)
    critic_scheduler = torch.optim.lr_scheduler.StepLR(critic_optimizer, step_size=2000, gamma=0.5)

    gamma = 0.99
    gae_lambda = 0.95
    clip_ratio = 0.2
    epochs_per_update = 10
    entropy_coef = 0.02  # 增加探索

    # 探索策略衰减
    initial_action_std = 0.3
    final_action_std = 0.1
    std_decay_epochs = 4000

    best_success = 0.0
    best_model_path = './checkpoints_isaac/arm_actor_v4_best.pt'

    print('Training v4...')
    for epoch in range(epochs):
        # 计算当前探索标准差
        if epoch < std_decay_epochs:
            action_std = initial_action_std - (initial_action_std - final_action_std) * (epoch / std_decay_epochs)
        else:
            action_std = final_action_std

        obs, ee_pos = env.reset()
        obs_list, action_list, reward_list, value_list = [], [], [], []
        sector_list, success_list = [], []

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

        # 计算成功率 (用于课程学习)
        final_dists = np.linalg.norm(ee_pos - env.target_pos, axis=1)
        successes = final_dists < 0.05
        success_rate = successes.mean()

        # 更新课程学习
        env.update_curriculum(success_rate)
        env.update_direction_weights(env.sectors, successes)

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

        # 更新学习率
        actor_scheduler.step()
        critic_scheduler.step()

        # 统计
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

    # 导出最终模型
    actor.eval()
    example_obs = torch.randn(1, env.obs_dim).to(device)
    scripted = torch.jit.trace(actor, example_obs)
    scripted.save('./checkpoints_isaac/arm_actor_v4.pt')
    print(f'\nTraining complete. Best success: {best_success:.1%}')
    print(f'Best model: {best_model_path}')
    print(f'Final model: arm_actor_v4.pt')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=8000)
    parser.add_argument('--num-envs', type=int, default=200)
    args = parser.parse_args()

    train_ppo_v4(args.epochs, args.num_envs)
