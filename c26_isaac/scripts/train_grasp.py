#!/usr/bin/env python3
"""C26 抓取任务训练 - 纯 Python FK 环境

机械臂 reach + grasp + 搬运

任务:
1. 导航到物体附近 (已有)
2. 移动到物体位置 (reach)
3. 抓取物体 (close gripper)
4. 搬运到目标位置

观测空间:
- joint_angles(7): 6臂 + 1夹 gripper
- ee_pos(3): 末端位置
- obj_pos(3): 物体位置
- target_pos(3): 搬运目标位置
- obj_gripped(1): 是否抓住物体
- prev_action(7): 上一步动作
Total: 24

动作空间:
- arm_joints(6): 关节增量
- gripper(1): 夹爪开合 (-1=开, +1=关)

奖励:
- 接近物体: 距离惩罚
- 抓住物体: 大奖励
- 搬运到目标: 距离惩罚 + 最终成功奖励
"""
import os
import sys
import torch
import torch.nn as nn
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ============ FK 计算 ============

def compute_fk(joint_angles):
    """计算末端执行器位置 (相对于 arm_base)"""
    batch_size = joint_angles.shape[0]
    device = joint_angles.device

    # 与 URDF 一致的 link offsets
    offsets = [
        (0, 0, 0),      # joint 1: arm_base_link → arm_joint_1_link
        (0, 0, -0.08),   # joint 2: → arm_joint_2_link
        (0, 0, -0.18),   # joint 3: → arm_joint_3_link
        (0, 0, -0.13),   # joint 4: → arm_joint_4_link
        (0, 0, -0.04),   # joint 5: → arm_joint_5_link
        (0, 0, -0.03),   # joint 6: → arm_joint_6_link
    ]

    axes = [0, 1, 1, 1, 0, 1]  # 0=Z(yaw), 1=Y(pitch)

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


# ============ 抓取环境 ============

class GraspEnv:
    """抓取任务环境"""

    def __init__(self, num_envs=200):
        self.num_envs = num_envs
        self.obs_dim = 24  # joint(7) + ee(3) + obj(3) + target(3) + gripped(1) + prev(7)
        self.action_dim = 7  # 6 arm joints + 1 gripper
        self.max_steps = 200  # 更多步数 (reach + grasp + transport)

        # 状态
        self.joint_angles = np.zeros((num_envs, 6))
        self.gripper_state = np.zeros(num_envs)  # -1=开, +1=关
        self.obj_pos = np.zeros((num_envs, 3))
        self.target_pos = np.zeros((num_envs, 3))
        self.obj_gripped = np.zeros(num_envs, dtype=bool)
        self.step_count = 0
        self.prev_actions = np.zeros((num_envs, 7))

        # 课程参数
        self.phase = 0  # 0=reach only, 1=reach+grasp, 2=full task
        self.phase_steps = 0
        self.phase_interval = 500

    def _random_scene(self):
        """生成随机场景"""
        # 物体在可达范围内
        r = np.random.uniform(0.1, 0.35)
        theta = np.random.uniform(-np.pi, np.pi)
        phi = np.random.uniform(np.pi * 0.2, np.pi * 0.8)
        obj = np.array([
            r * np.sin(phi) * np.cos(theta),
            r * np.sin(phi) * np.sin(theta),
            -r * np.cos(phi)
        ])

        # 搬运目标在另一个位置 (稍远)
        r2 = np.random.uniform(0.15, 0.35)
        theta2 = theta + np.random.uniform(-np.pi/2, np.pi/2)
        target = np.array([
            r2 * np.sin(phi) * np.cos(theta2),
            r2 * np.sin(phi) * np.sin(theta2),
            -r2 * np.cos(phi)
        ])

        return obj, target

    def get_obs(self):
        joint_tensor = torch.tensor(self.joint_angles, dtype=torch.float32)
        ee_pos = compute_fk(joint_tensor).numpy()

        obs = np.zeros((self.num_envs, self.obs_dim))
        for i in range(self.num_envs):
            obs[i] = np.concatenate([
                self.joint_angles[i],                    # 6
                [self.gripper_state[i]],                 # 1
                ee_pos[i],                               # 3
                self.obj_pos[i],                         # 3
                self.target_pos[i],                      # 3
                [float(self.obj_gripped[i])],            # 1
                self.prev_actions[i],                    # 7
            ])

        return torch.tensor(obs, dtype=torch.float32), ee_pos

    def step(self, actions):
        actions_np = actions.detach().cpu().numpy()

        # 动作拆分
        arm_actions = actions_np[:, :6]
        gripper_action = actions_np[:, 6]

        # 更新关节
        self.joint_angles += arm_actions * 0.1
        self.joint_angles = np.clip(self.joint_angles, -2.356, 2.356)

        # 更新夹爪 (-1=开, +1=关)
        self.gripper_state = np.clip(self.gripper_state + gripper_action * 0.2, -1.0, 1.0)

        self.prev_actions = actions_np.copy()
        self.step_count += 1
        self.phase_steps += 1

        # 计算 EE 位置
        joint_tensor = torch.tensor(self.joint_angles, dtype=torch.float32)
        ee_pos = compute_fk(joint_tensor).numpy()

        # 检查抓取
        for i in range(self.num_envs):
            dist_to_obj = np.linalg.norm(ee_pos[i] - self.obj_pos[i])
            if not self.obj_gripped[i]:
                # 夹爪闭合 + 接近物体 = 抓取成功
                if self.gripper_state[i] > 0.5 and dist_to_obj < 0.05:
                    self.obj_gripped[i] = True
            else:
                # 抓住后，物体跟随 EE
                self.obj_pos[i] = ee_pos[i] + np.array([0, 0, -0.03])  # 物体在 EE 下方

        # 奖励
        rewards = np.zeros(self.num_envs)
        for i in range(self.num_envs):
            dist_to_obj = np.linalg.norm(ee_pos[i] - self.obj_pos[i])
            dist_obj_to_target = np.linalg.norm(self.obj_pos[i] - self.target_pos[i])

            if not self.obj_gripped[i]:
                # Phase 1: 接近物体
                rewards[i] = -dist_to_obj * 10.0
                if dist_to_obj < 0.1:
                    rewards[i] += (0.1 - dist_to_obj) * 50.0  # 修复: -= 改为 +=
                # 接近时鼓励闭合夹爪
                if dist_to_obj < 0.05 and self.gripper_state[i] > 0:
                    rewards[i] += 20.0
                # 成功抓取 (压缩稀疏奖励)
                if self.gripper_state[i] > 0.5 and dist_to_obj < 0.05:
                    rewards[i] += 50.0  # 300→50
            else:
                # Phase 2: 搬运到目标
                rewards[i] = -dist_obj_to_target * 10.0
                if dist_obj_to_target < 0.1:
                    rewards[i] += (0.1 - dist_obj_to_target) * 50.0  # 修复: -= 改为 +=
                # 成功搬运 (压缩稀疏奖励)
                if dist_obj_to_target < 0.05:
                    rewards[i] += 80.0  # 500→80
                elif dist_obj_to_target < 0.1:
                    rewards[i] += 20.0  # 100→20

            # 方向一致性
            if self.step_count > 1:
                if not self.obj_gripped[i]:
                    prev_dist = np.linalg.norm(self.prev_ee_pos[i] - self.obj_pos[i])
                    if dist_to_obj < prev_dist:
                        rewards[i] += 3.0
                else:
                    prev_obj_target = np.linalg.norm(self.prev_obj_pos[i] - self.target_pos[i])
                    if dist_obj_to_target < prev_obj_target:
                        rewards[i] += 3.0

        self.prev_ee_pos = ee_pos.copy()
        self.prev_obj_pos = self.obj_pos.copy()

        done = self.step_count >= self.max_steps
        dones = np.array([done] * self.num_envs)

        obs, _ = self.get_obs()
        return obs, torch.tensor(rewards, dtype=torch.float32), dones, ee_pos

    def reset(self):
        self.step_count = 0
        self.phase_steps = 0
        self.prev_actions = np.zeros((self.num_envs, 7))

        for i in range(self.num_envs):
            self.obj_pos[i], self.target_pos[i] = self._random_scene()
            self.joint_angles[i] = np.random.uniform(-0.5, 0.5, 6)
            self.gripper_state[i] = -1.0  # 夹爪初始打开
            self.obj_gripped[i] = False

        joint_tensor = torch.tensor(self.joint_angles, dtype=torch.float32)
        ee_pos = compute_fk(joint_tensor).numpy()
        self.prev_ee_pos = ee_pos.copy()
        self.prev_obj_pos = self.obj_pos.copy()

        obs, _ = self.get_obs()
        return obs, ee_pos

    def get_stats(self, ee_pos):
        """获取统计数据"""
        dist_to_obj = np.linalg.norm(ee_pos - self.obj_pos, axis=1)
        dist_obj_to_target = np.linalg.norm(self.obj_pos - self.target_pos, axis=1)

        reached = dist_to_obj < 0.05
        gripped = self.obj_gripped.copy()
        delivered = gripped & (dist_obj_to_target < 0.05)

        return {
            'reach_rate': reached.mean(),
            'grip_rate': gripped.mean(),
            'deliver_rate': delivered.mean(),
            'avg_dist_to_obj': dist_to_obj.mean(),
            'avg_dist_to_target': dist_obj_to_target.mean(),
        }


# ============ Actor-Critic ============

class GraspActor(nn.Module):
    def __init__(self, obs_dim=24, action_dim=7):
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


class GraspCritic(nn.Module):
    def __init__(self, obs_dim=24):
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


# ============ PPO 训练 ============

def train_grasp(epochs=4000, num_envs=200):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    env = GraspEnv(num_envs=num_envs)
    print(f'Env: obs_dim={env.obs_dim}, action_dim={env.action_dim}, num_envs={num_envs}')

    actor = GraspActor(env.obs_dim, env.action_dim).to(device)
    critic = GraspCritic(env.obs_dim).to(device)

    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=3e-4)
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=3e-4)

    actor_scheduler = torch.optim.lr_scheduler.StepLR(actor_optimizer, step_size=1000, gamma=0.5)
    critic_scheduler = torch.optim.lr_scheduler.StepLR(critic_optimizer, step_size=1000, gamma=0.5)

    gamma = 0.99
    gae_lambda = 0.95
    clip_ratio = 0.2
    epochs_per_update = 10
    entropy_coef = 0.02

    initial_action_std = 0.3
    final_action_std = 0.1
    std_decay_epochs = 2000

    best_deliver_rate = 0.0
    best_model_path = './checkpoints_isaac/grasp_actor_best.pt'

    print('Training grasp...')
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

        # 统计
        stats = env.get_stats(ee_pos)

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

        if (epoch + 1) % 10 == 0:
            print(f'Epoch {epoch+1}/{epochs}, '
                  f'Reach: {stats["reach_rate"]:.1%}, '
                  f'Grip: {stats["grip_rate"]:.1%}, '
                  f'Deliver: {stats["deliver_rate"]:.1%}, '
                  f'DistObj: {stats["avg_dist_to_obj"]:.3f}, '
                  f'DistTarget: {stats["avg_dist_to_target"]:.3f}, '
                  f'Std: {action_std:.3f}')

        if stats['deliver_rate'] > best_deliver_rate:
            best_deliver_rate = stats['deliver_rate']
            actor.eval()
            example_obs = torch.randn(1, env.obs_dim).to(device)
            scripted = torch.jit.trace(actor, example_obs)
            scripted.save(best_model_path)
            print(f'  -> New best deliver: {best_deliver_rate:.1%}')
            actor.train()

    # 导出 JIT (兼容旧部署)
    actor.eval()
    example_obs = torch.randn(1, env.obs_dim).to(device)
    scripted = torch.jit.trace(actor, example_obs)
    scripted.save('./checkpoints_isaac/grasp_actor.pt')

    # 导出 ONNX (部署用, 与 c26_full_pipeline.py 默认 grasp-model 一致)
    try:
        onnx_path = './checkpoints_isaac/grasp_actor_v6.onnx'
        torch.onnx.export(
            actor, example_obs, onnx_path,
            input_names=['obs'], output_names=['action'],
            dynamic_axes={'obs': {0: 'batch'}, 'action': {0: 'batch'}},
            opset_version=17,
            dynamo=False,  # 单文件导出, 无外部 .data
        )
        print(f'ONNX exported: {onnx_path}')
        import onnxruntime as ort
        sess = ort.InferenceSession(onnx_path)
        with torch.no_grad():
            ref = actor(example_obs).cpu().numpy()
        onnx_out = sess.run(None, {'obs': example_obs.cpu().numpy()})[0]
        diff = abs(ref - onnx_out).max()
        print(f'ONNX verification: max_diff={diff:.6f} '
              f'{"PASS" if diff < 1e-4 else "FAIL"}')
    except Exception as e:
        print(f'ONNX export failed: {e}')

    print(f'\nTraining complete. Best deliver rate: {best_deliver_rate:.1%}')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=4000)
    parser.add_argument('--num-envs', type=int, default=200)
    args = parser.parse_args()

    train_grasp(args.epochs, args.num_envs)
