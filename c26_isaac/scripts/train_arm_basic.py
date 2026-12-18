#!/usr/bin/env python3
"""C26 机械臂基础训练 (关节状态 → 动作)

先用关节状态训练 Teacher，成功后再添加视觉。

用法:
    python train_arm_basic.py --epochs 100
"""
import os
import sys
import torch
import torch.nn as nn
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ============ 简化环境 (无视觉) ============

class ArmGraspEnv:
    """机械臂抓取环境 (仅关节状态)"""

    def __init__(self, num_envs=8):
        # 延迟导入 Isaac Sim (复用 parallel_nav_env 的模式)
        from isaacsim import SimulationApp
        experience = os.path.join(os.path.dirname(__file__), '..', '..', 'c26_nav.kit')
        experience = os.path.abspath(experience)
        self.app = SimulationApp({'headless': True, 'experience': experience})

        from omni.isaac.core import World
        from isaacsim.core.utils.stage import add_reference_to_stage
        from omni.isaac.core.robots import Robot
        from pxr import PhysicsSchemaTools, Gf, UsdGeom, UsdPhysics

        self.num_envs = num_envs

        # 观测: 关节状态(12) + 物体位姿(6) = 18
        self.obs_dim = 18
        # 动作: 6 关节增量 + 1 夹爪 = 7
        self.action_dim = 7

        # 创建 World
        self.world = World(stage_units_in_meters=1.0)

        # 加载 C26
        usd_path = os.path.join(os.path.dirname(__file__), '..', 'assets', 'usd', 'c26.usd')
        usd_path = os.path.abspath(usd_path)

        self.robots = []
        self.object_pos = []
        self.env_origins = []

        for i in range(num_envs):
            env_x = (i % 4) * 3.0
            env_y = (i // 4) * 3.0
            self.env_origins.append((env_x, env_y))

            # 机器人 (使用 Robot 而不是 Articulation)
            prim_path = f'/World/env_{i}/C26'
            add_reference_to_stage(usd_path=usd_path, prim_path=prim_path)
            robot = self.world.scene.add(
                Robot(prim_path=prim_path, name=f'c26_{i}')
            )
            self.robots.append(robot)

            # 物体
            obj_x = env_x + np.random.uniform(-0.3, 0.3)
            obj_y = env_y + np.random.uniform(-0.3, 0.3)
            obj_z = 0.05
            self.object_pos.append(np.array([obj_x, obj_y, obj_z]))

            obj_path = f'/World/env_{i}/Object'
            stage = self.world.stage
            cube = UsdGeom.Cube.Define(stage, obj_path)
            cube.AddTranslateOp().Set(Gf.Vec3d(float(obj_x), float(obj_y), float(obj_z)))
            cube.CreateSizeAttr(0.05)
            UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim())
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim())

        # 地面
        PhysicsSchemaTools.addGroundPlane(
            self.world.stage, '/World/Ground', 'Z', 200.0,
            Gf.Vec3f(0, 0, 0), Gf.Vec3f(0.5, 0.5, 0.5)
        )

        # 状态
        self.joint_angles = np.zeros((num_envs, 6))
        self.step_count = 0
        self.max_steps = 200

        # 初始化
        self.world.reset()
        for robot in self.robots:
            robot.initialize()

    def get_obs(self):
        """获取观测: [joint_angles(6), joint_vels(6), object_pos(3), object_rel(3)]"""
        obs = np.zeros((self.num_envs, self.obs_dim))

        for i in range(self.num_envs):
            robot = self.robots[i]
            jpos = robot.get_joint_positions()
            jvel = robot.get_joint_velocities()

            # 机械臂关节 (跳过轮子，取索引 4-9)
            # 关节顺序: wheel_fl, wheel_fr, wheel_rl, wheel_rr, arm_1..6, gripper_l, gripper_r
            if len(jpos) >= 10:
                arm_jpos = jpos[4:10]
                arm_jvel = jvel[4:10]
            else:
                arm_jpos = jpos[:6]
                arm_jvel = jvel[:6]

            self.joint_angles[i] = arm_jpos

            # 物体位置 (相对)
            obj_pos = self.object_pos[i]
            # TODO: 计算末端执行器位置
            ee_pos = np.zeros(3)  # placeholder
            obj_rel = obj_pos - ee_pos

            obs[i] = np.concatenate([
                arm_jpos,      # 6
                arm_jvel,      # 6
                obj_pos,       # 3
                obj_rel,       # 3
            ])

        return torch.tensor(obs, dtype=torch.float32)

    def step(self, actions):
        """执行动作"""
        actions = actions.detach().cpu().numpy()
        rewards = np.zeros(self.num_envs)

        for i in range(self.num_envs):
            # 关节增量 (只更新机械臂 6 个关节)
            delta = actions[i, :6] * 0.05
            self.joint_angles[i] += delta
            self.joint_angles[i] = np.clip(self.joint_angles[i], -2.356, 2.356)

            # 构建完整关节位置 (12 个: 4 轮子 + 6 机械臂 + 2 夹爪)
            full_positions = np.zeros(12)
            full_positions[4:10] = self.joint_angles[i]  # 机械臂关节
            # 轮子和夹爪保持 0

            # 设置关节位置
            self.robots[i].set_joint_positions(full_positions)

        # 物理步进
        self.world.step(render=False)
        self.step_count += 1

        # 计算奖励
        for i in range(self.num_envs):
            # 距离惩罚 (简化)
            obj_pos = self.object_pos[i]
            dist = np.linalg.norm(obj_pos)  # 简化: 假设末端在原点
            rewards[i] = -dist * 2.0

            # 抓取成功 (简化: 关节角度接近目标)
            if dist < 0.1:
                rewards[i] += 10.0

        # 检查结束
        done = self.step_count >= self.max_steps
        dones = np.array([done] * self.num_envs)

        return (
            self.get_obs(),
            torch.tensor(rewards, dtype=torch.float32).unsqueeze(1),
            torch.tensor(dones, dtype=torch.float32).unsqueeze(1),
            torch.tensor(dones, dtype=torch.float32).unsqueeze(1),
            {}
        )

    def reset(self):
        """重置"""
        self.step_count = 0
        for i in range(self.num_envs):
            # 随机化物体
            env_x = (i % 4) * 3.0
            env_y = (i // 4) * 3.0
            self.object_pos[i] = np.array([
                env_x + np.random.uniform(-0.3, 0.3),
                env_y + np.random.uniform(-0.3, 0.3),
                0.05
            ])
            # 重置关节
            self.joint_angles[i] = np.zeros(6)

        self.world.reset()
        for robot in self.robots:
            robot.initialize()

        return self.get_obs(), {}

    def close(self):
        pass


# ============ Actor-Critic 模型 ============

class ArmActor(nn.Module):
    """Actor: 关节状态 → 动作"""

    def __init__(self, obs_dim=18, action_dim=7):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.ELU(),
            nn.Linear(256, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, action_dim),
            nn.Tanh(),
        )

    def forward(self, obs):
        return self.net(obs)


class ArmCritic(nn.Module):
    """Critic: 状态 → 价值"""

    def __init__(self, obs_dim=18):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.ELU(),
            nn.Linear(256, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, 1),
        )

    def forward(self, obs):
        return self.net(obs)


# ============ PPO 训练 ============

def train_ppo(epochs=100, num_envs=8):
    """PPO 训练"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    # 环境
    env = ArmGraspEnv(num_envs=num_envs)
    print(f'Env created: obs_dim={env.obs_dim}, action_dim={env.action_dim}')

    # 模型
    actor = ArmActor(env.obs_dim, env.action_dim).to(device)
    critic = ArmCritic(env.obs_dim).to(device)

    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=3e-4)
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=1e-3)

    # PPO 参数
    gamma = 0.99
    gae_lambda = 0.95
    clip_ratio = 0.2
    epochs_per_update = 5

    print('Training...')
    for epoch in range(epochs):
        # 收集轨迹
        obs, _ = env.reset()
        obs_list, action_list, reward_list = [], [], []

        for step in range(env.max_steps):
            obs_tensor = obs.to(device)

            # 推理
            with torch.no_grad():
                action_mean = actor(obs_tensor)
                action_std = torch.ones_like(action_mean) * 0.1
                dist = torch.distributions.Normal(action_mean, action_std)
                action = dist.sample()
                log_prob = dist.log_prob(action).sum(dim=-1)

            # 执行
            next_obs, reward, done, _, _ = env.step(action)

            obs_list.append(obs)
            action_list.append(action)
            reward_list.append(reward)

            obs = next_obs

        # 计算回报
        returns = []
        R = torch.zeros(num_envs, 1).to(device)
        for r in reversed(reward_list):
            R = r.to(device) + gamma * R
            returns.insert(0, R)

        # PPO 更新
        obs_all = torch.cat(obs_list).to(device)
        action_all = torch.cat(action_list).to(device)
        returns_all = torch.cat(returns)

        # 计算 old log probs
        with torch.no_grad():
            old_action_mean = actor(obs_all)
            old_dist = torch.distributions.Normal(old_action_mean, 0.1)
            old_log_probs = old_dist.log_prob(action_all).sum(dim=-1)

        for _ in range(epochs_per_update):
            # Actor
            action_mean = actor(obs_all)
            dist = torch.distributions.Normal(action_mean, 0.1)
            log_probs = dist.log_prob(action_all).sum(dim=-1)

            ratio = torch.exp(log_probs - old_log_probs)
            surr1 = ratio * returns_all
            surr2 = torch.clamp(ratio, 1 - clip_ratio, 1 + clip_ratio) * returns_all
            actor_loss = -torch.min(surr1, surr2).mean()

            actor_optimizer.zero_grad()
            actor_loss.backward()
            actor_optimizer.step()

            # Critic
            values = critic(obs_all)
            critic_loss = nn.MSELoss()(values, returns_all)

            critic_optimizer.zero_grad()
            critic_loss.backward()
            critic_optimizer.step()

        # 日志
        total_reward = sum(r.sum().item() for r in reward_list)
        print(f'Epoch {epoch+1}/{epochs}, Reward: {total_reward:.1f}, '
              f'Actor Loss: {actor_loss.item():.4f}')

        # 保存
        if (epoch + 1) % 20 == 0:
            torch.save({
                'actor': actor.state_dict(),
                'critic': critic.state_dict(),
            }, './checkpoints_isaac/arm_basic_ppo.pt')
            print(f'Saved checkpoint')

    # 导出 TorchScript
    actor.eval()
    example_obs = torch.randn(1, env.obs_dim).to(device)
    scripted = torch.jit.trace(actor, example_obs)
    scripted.save('./checkpoints_isaac/arm_actor_ts.pt')
    print('Exported: arm_actor_ts.pt')

    env.close()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--num-envs', type=int, default=8)
    args = parser.parse_args()

    train_ppo(args.epochs, args.num_envs)
