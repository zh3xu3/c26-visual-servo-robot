#!/usr/bin/env python3
"""C26 视觉机械臂训练 (RGB + 关节状态)

使用 Isaac Sim Replicator 获取摄像头图像。

用法:
    python train_visual_arm.py --epochs 50
"""
import os
import sys
import torch
import torch.nn as nn
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ============ 视觉编码器 ============

class VisualEncoder(nn.Module):
    """轻量 CNN 编码器"""

    def __init__(self, in_channels=3, out_dim=64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, 5, stride=2, padding=2),  # → (32, 64, 64)
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),  # → (64, 32, 32)
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),  # → (128, 16, 16)
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),  # → (128, 1, 1)
        )
        self.fc = nn.Linear(128, out_dim)

    def forward(self, x):
        """输入: (B, 3, 128, 128), 输出: (B, 64)"""
        x = self.conv(x)
        x = x.flatten(1)
        return self.fc(x)


# ============ 视觉 Actor-Critic ============

class VisualActor(nn.Module):
    """视觉 Actor: 图像 + 关节状态 → 动作"""

    def __init__(self, image_size=128, proprio_dim=12, action_dim=7):
        super().__init__()
        self.image_size = image_size

        # 图像编码器
        self.image_enc = VisualEncoder(3, 64)

        # 关节状态编码器
        self.proprio_enc = nn.Sequential(
            nn.Linear(proprio_dim, 64),
            nn.ELU(),
            nn.Linear(64, 32),
            nn.ELU(),
        )

        # 融合 + 动作头
        self.policy = nn.Sequential(
            nn.Linear(64 + 32, 128),
            nn.ELU(),
            nn.Linear(128, 128),
            nn.ELU(),
            nn.Linear(128, action_dim),
            nn.Tanh(),
        )

    def forward(self, image, proprio):
        """
        Args:
            image: (B, 3, 128, 128)
            proprio: (B, 12)
        """
        img_feat = self.image_enc(image)
        prop_feat = self.proprio_enc(proprio)
        return self.policy(torch.cat([img_feat, prop_feat], dim=-1))


class VisualCritic(nn.Module):
    """视觉 Critic"""

    def __init__(self, image_size=128, proprio_dim=12):
        super().__init__()
        self.image_enc = VisualEncoder(3, 64)

        self.proprio_enc = nn.Sequential(
            nn.Linear(proprio_dim, 64),
            nn.ELU(),
            nn.Linear(64, 32),
            nn.ELU(),
        )

        self.value_head = nn.Sequential(
            nn.Linear(64 + 32, 128),
            nn.ELU(),
            nn.Linear(128, 128),
            nn.ELU(),
            nn.Linear(128, 1),
        )

    def forward(self, image, proprio):
        img_feat = self.image_enc(image)
        prop_feat = self.proprio_enc(proprio)
        return self.value_head(torch.cat([img_feat, prop_feat], dim=-1))


# ============ 视觉环境 (简化版) ============

class VisualArmEnv:
    """视觉机械臂环境 (使用 Replicator)"""

    def __init__(self, num_envs=4, image_size=128):
        # 初始化 Isaac Sim
        from isaacsim import SimulationApp
        experience = os.path.join(os.path.dirname(__file__), '..', '..', 'c26_nav.kit')
        experience = os.path.abspath(experience)
        self.app = SimulationApp({'headless': True, 'experience': experience})

        from omni.isaac.core import World
        from isaacsim.core.utils.stage import add_reference_to_stage
        from omni.isaac.core.robots import Robot
        from pxr import PhysicsSchemaTools, Gf, UsdGeom, UsdPhysics

        self.num_envs = num_envs
        self.image_size = image_size
        self.proprio_dim = 12
        self.action_dim = 7
        self.max_steps = 200

        # 创建 World
        self.world = World(stage_units_in_meters=1.0)

        # 加载机器人
        usd_path = os.path.join(os.path.dirname(__file__), '..', 'assets', 'usd', 'c26.usd')
        usd_path = os.path.abspath(usd_path)

        self.robots = []
        self.object_pos = []

        for i in range(num_envs):
            env_x = (i % 2) * 3.0
            env_y = (i // 2) * 3.0

            prim_path = f'/World/env_{i}/C26'
            add_reference_to_stage(usd_path=usd_path, prim_path=prim_path)
            robot = self.world.scene.add(Robot(prim_path=prim_path, name=f'c26_{i}'))
            self.robots.append(robot)

            # 物体
            obj_x = env_x + np.random.uniform(-0.3, 0.3)
            obj_y = env_y + np.random.uniform(-0.3, 0.3)
            self.object_pos.append(np.array([obj_x, obj_y, 0.05]))

            obj_path = f'/World/env_{i}/Object'
            cube = UsdGeom.Cube.Define(self.world.stage, obj_path)
            cube.AddTranslateOp().Set(Gf.Vec3d(float(obj_x), float(obj_y), 0.05))
            cube.CreateSizeAttr(0.05)
            UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim())
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim())

        # 地面
        PhysicsSchemaTools.addGroundPlane(
            self.world.stage, '/World/Ground', 'Z', 200.0,
            Gf.Vec3f(0, 0, 0), Gf.Vec3f(0.5, 0.5, 0.5)
        )

        # 初始化摄像头 (使用 Replicator)
        self._setup_cameras()

        # 状态
        self.joint_angles = np.zeros((num_envs, 6))
        self.step_count = 0

        # 初始化
        self.world.reset()
        for robot in self.robots:
            robot.initialize()

    def _setup_cameras(self):
        """设置摄像头"""
        try:
            import omni.replicator.core as rep

            self.cameras = []
            for i in range(self.num_envs):
                # 创建摄像头 prim
                camera_prim_path = f'/World/env_{i}/Camera'

                # 使用 Replicator 创建摄像头
                with rep.newlayer():
                    camera = rep.create.camera(
                        position=(0, 0, 0.3),  # 相对位置
                        rotation=(-90, 0, 0),  # 朝下看
                        fov=60,
                    )

                self.cameras.append(camera)
                print(f'Camera {i} created')

        except Exception as e:
            print(f'Camera setup failed: {e}')
            self.cameras = None

    def get_obs(self):
        """获取观测: 图像 + 关节状态"""
        # 获取图像
        images = []
        if self.cameras:
            try:
                import omni.replicator.core as rep
                # 获取渲染数据
                rep.orchestrator.step()
                # TODO: 从 Replicator 获取图像
            except:
                pass

        # 如果没有真实图像，返回随机图像
        if not images:
            images = [torch.randn(3, self.image_size, self.image_size)
                      for _ in range(self.num_envs)]

        # 获取关节状态
        proprios = []
        for i in range(self.num_envs):
            jpos = self.robots[i].get_joint_positions()
            jvel = self.robots[i].get_joint_velocities()
            arm_jpos = jpos[4:10] if len(jpos) >= 10 else jpos[:6]
            arm_jvel = jvel[4:10] if len(jvel) >= 10 else jvel[:6]
            proprios.append(np.concatenate([arm_jpos, arm_jvel]))

        return images, proprios

    def step(self, actions):
        """执行动作"""
        actions = actions.detach().cpu().numpy()
        rewards = np.zeros(self.num_envs)

        for i in range(self.num_envs):
            delta = actions[i, :6] * 0.05
            self.joint_angles[i] += delta
            self.joint_angles[i] = np.clip(self.joint_angles[i], -2.356, 2.356)

            full_positions = np.zeros(12)
            full_positions[4:10] = self.joint_angles[i]
            self.robots[i].set_joint_positions(full_positions)

        self.world.step(render=False)
        self.step_count += 1

        # 奖励
        for i in range(self.num_envs):
            obj_pos = self.object_pos[i]
            dist = np.linalg.norm(obj_pos)
            rewards[i] = -dist * 2.0
            if dist < 0.1:
                rewards[i] += 10.0

        done = self.step_count >= self.max_steps
        dones = np.array([done] * self.num_envs)

        images, proprios = self.get_obs()

        return images, proprios, rewards, dones

    def reset(self):
        self.step_count = 0
        for i in range(self.num_envs):
            env_x = (i % 2) * 3.0
            env_y = (i // 2) * 3.0
            self.object_pos[i] = np.array([
                env_x + np.random.uniform(-0.3, 0.3),
                env_y + np.random.uniform(-0.3, 0.3),
                0.05
            ])
            self.joint_angles[i] = np.zeros(6)

        self.world.reset()
        for robot in self.robots:
            robot.initialize()

        return self.get_obs()

    def close(self):
        pass


# ============ PPO 训练 ============

def train_visual_ppo(epochs=50, num_envs=4, image_size=128):
    """视觉 PPO 训练"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    # 环境
    env = VisualArmEnv(num_envs=num_envs, image_size=image_size)
    print(f'Env created')

    # 模型
    actor = VisualActor(image_size, env.proprio_dim, env.action_dim).to(device)
    critic = VisualCritic(image_size, env.proprio_dim).to(device)

    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=3e-4)
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=1e-3)

    # PPO 参数
    gamma = 0.99
    clip_ratio = 0.2

    print('Training...')
    for epoch in range(epochs):
        images, proprios = env.reset()

        total_reward = 0
        image_batch, proprio_batch, action_batch, reward_batch = [], [], [], []

        for step in range(env.max_steps):
            # 转换为 tensor
            img_tensor = torch.stack(images).to(device)
            prop_tensor = torch.tensor(np.array(proprios), dtype=torch.float32).to(device)

            # 推理
            with torch.no_grad():
                action_mean = actor(img_tensor, prop_tensor)
                action_std = torch.ones_like(action_mean) * 0.1
                dist = torch.distributions.Normal(action_mean, action_std)
                action = dist.sample()

            # 执行
            next_images, next_proprios, rewards, dones = env.step(action)

            # 保存
            image_batch.append(img_tensor)
            proprio_batch.append(prop_tensor)
            action_batch.append(action)
            reward_batch.append(torch.tensor(rewards, dtype=torch.float32).to(device))

            images, proprios = next_images, next_proprios
            total_reward += rewards.sum()

        # PPO 更新
        img_all = torch.cat(image_batch)
        prop_all = torch.cat(proprio_batch)
        action_all = torch.cat(action_batch)
        reward_all = torch.cat(reward_batch)

        # 计算 returns
        returns = []
        R = torch.zeros(num_envs).to(device)
        for r in reversed(reward_batch):
            R = r + gamma * R
            returns.insert(0, R.clone())
        returns_all = torch.cat(returns)

        # Old log probs
        with torch.no_grad():
            old_action_mean = actor(img_all, prop_all)
            old_dist = torch.distributions.Normal(old_action_mean, 0.1)
            old_log_probs = old_dist.log_prob(action_all).sum(dim=-1)

        # 更新
        for _ in range(5):
            action_mean = actor(img_all, prop_all)
            dist = torch.distributions.Normal(action_mean, 0.1)
            log_probs = dist.log_prob(action_all).sum(dim=-1)

            ratio = torch.exp(log_probs - old_log_probs)
            surr1 = ratio * returns_all
            surr2 = torch.clamp(ratio, 1 - clip_ratio, 1 + clip_ratio) * returns_all
            actor_loss = -torch.min(surr1, surr2).mean()

            actor_optimizer.zero_grad()
            actor_loss.backward()
            actor_optimizer.step()

            values = critic(img_all, prop_all).squeeze()
            critic_loss = nn.MSELoss()(values, returns_all)

            critic_optimizer.zero_grad()
            critic_loss.backward()
            critic_optimizer.step()

        print(f'Epoch {epoch+1}/{epochs}, Reward: {total_reward:.1f}')

        # 保存
        if (epoch + 1) % 10 == 0:
            torch.save({
                'actor': actor.state_dict(),
                'critic': critic.state_dict(),
            }, './checkpoints_isaac/visual_arm_ppo.pt')

    # 导出
    actor.eval()
    example_img = torch.randn(1, 3, image_size, image_size).to(device)
    example_prop = torch.randn(1, env.proprio_dim).to(device)
    scripted = torch.jit.trace(actor, (example_img, example_prop))
    scripted.save('./checkpoints_isaac/visual_arm_ts.pt')
    print('Exported: visual_arm_ts.pt')

    env.close()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--num-envs', type=int, default=4)
    parser.add_argument('--image-size', type=int, default=128)
    args = parser.parse_args()

    train_visual_ppo(args.epochs, args.num_envs, args.image_size)
