#!/usr/bin/env python3
"""Sim2Real 视觉抓取训练脚本

流程:
1. Teacher 训练 (有特权信息: 物体位姿)
2. Student 蒸馏 (只有视觉 + 关节状态)
3. Domain Randomization
4. 导出部署模型

用法:
    python train_sim2real.py --stage teacher
    python train_sim2real.py --stage student
    python train_sim2real.py --stage export
"""
import os
import sys
import torch
import torch.nn as nn
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ============ Teacher 模型 (特权信息) ============

class TeacherActor(nn.Module):
    """Teacher Actor: 关节状态 + 物体位姿 → 动作

    关节状态 (12): 6 关节角度 + 6 关节角速度
    物体位姿 (6): 位置 xyz + 方向 rpy
    动作 (7): 6 关节增量 + 1 夹爪
    """

    def __init__(self, proprio_dim=12, object_dim=6, action_dim=7):
        super().__init__()
        # 输入: 关节状态(12) + 物体位姿(6) = 18
        input_dim = proprio_dim + object_dim

        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ELU(),
            nn.Linear(256, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, action_dim),
            nn.Tanh(),
        )

    def forward(self, proprio, object_info):
        """输入: proprio(12), object_info(6)"""
        x = torch.cat([proprio, object_info], dim=-1)
        return self.net(x)


class TeacherCritic(nn.Module):
    """Teacher Critic"""

    def __init__(self, proprio_dim=12, object_dim=6):
        super().__init__()
        input_dim = proprio_dim + object_dim

        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ELU(),
            nn.Linear(256, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, 1),
        )

    def forward(self, proprio, object_info):
        x = torch.cat([proprio, object_info], dim=-1)
        return self.net(x)


# ============ Student 模型 (视觉) ============

class StudentActor(nn.Module):
    """Student Actor: 图像 + 关节状态 → 动作 (模仿 Teacher)

    输入:
    - RGB 图像 (3, 128, 128): 夹爪末端摄像头
    - 关节状态 (12): 6 关节角度 + 6 关节角速度

    输出:
    - 动作 (7): 6 关节增量 + 1 夹爪开合
    """

    def __init__(self, image_size=128, proprio_dim=12, action_dim=7):
        super().__init__()

        # 图像编码器 (轻量 CNN)
        self.image_enc = nn.Sequential(
            nn.Conv2d(3, 32, 5, stride=2, padding=2),  # → (32, 64, 64)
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
        self.image_fc = nn.Linear(128, 64)

        # 本体感知编码器
        self.proprio_enc = nn.Sequential(
            nn.Linear(proprio_dim, 64),
            nn.ELU(),
            nn.Linear(64, 32),
            nn.ELU(),
        )

        # 融合策略
        self.fusion = nn.Sequential(
            nn.Linear(64 + 32, 128),
            nn.ELU(),
            nn.Linear(128, 128),
            nn.ELU(),
        )

        # 动作头
        self.action_head = nn.Sequential(
            nn.Linear(128, action_dim),
            nn.Tanh(),
        )

    def forward(self, image, proprio):
        """
        Args:
            image: (B, 3, 128, 128)
            proprio: (B, 12)
        """
        # 图像特征
        img_feat = self.image_enc(image).flatten(1)
        img_feat = self.image_fc(img_feat)

        # 关节特征
        prop_feat = self.proprio_enc(proprio)

        # 融合
        fused = self.fusion(torch.cat([img_feat, prop_feat], dim=-1))

        return self.action_head(fused)


# ============ Domain Randomization ============

class DomainRandomizer:
    """Domain Randomization 参数"""

    def __init__(self):
        self.config = {
            # 视觉
            'light_intensity': (0.5, 2.0),
            'light_color': (0.8, 1.0),
            'object_color': (0.0, 1.0),
            'camera_noise_std': 0.01,

            # 物理
            'friction': (0.5, 1.5),
            'joint_damping': (0.3, 0.7),
            'joint_friction': (0.05, 0.15),
            'mass_scale': (0.8, 1.2),

            # 动力学
            'action_delay': (0, 2),  # 步
            'action_noise_std': 0.02,
        }

    def randomize_visual(self, image):
        """随机化视觉观测"""
        # 亮度
        brightness = np.random.uniform(*self.config['light_intensity'])
        image = image * brightness

        # 噪声
        noise = torch.randn_like(image) * self.config['camera_noise_std']
        image = image + noise

        return torch.clamp(image, 0, 1)

    def randomize_physics(self, env):
        """随机化物理参数 (需要在 Isaac Sim 中实现)"""
        pass


# ============ 训练函数 ============

def train_teacher(num_epochs=1000, num_envs=8):
    """训练 Teacher (特权信息)"""
    from env.visual_grasp_env import VisualGraspEnv

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 模型
    actor = TeacherActor().to(device)
    critic = TeacherCritic().to(device)

    optimizer = torch.optim.Adam(actor.parameters(), lr=3e-4)

    # 环境
    env = VisualGraspEnv(num_envs=num_envs, image_size=128, headless=True)

    print('Training Teacher...')
    for epoch in range(num_epochs):
        obs, _ = env.reset()

        total_reward = 0
        for step in range(200):
            # 提取关节状态和物体信息
            proprio = obs[:, -12:]  # 最后 12 维
            # TODO: 从环境获取物体位姿
            object_info = torch.zeros(num_envs, 6)  # placeholder

            # 推理
            action = actor(proprio.to(device), object_info.to(device))

            # 执行
            obs, reward, term, trunc, info = env.step(action.cpu())
            total_reward += reward.sum().item()

            # TODO: PPO 更新

        if (epoch + 1) % 10 == 0:
            print(f'Epoch {epoch+1}, Reward: {total_reward:.1f}')

        if (epoch + 1) % 100 == 0:
            torch.save(actor.state_dict(), './checkpoints_isaac/teacher_actor.pt')

    env.close()


def train_student(teacher_path, num_epochs=500):
    """训练 Student (视觉蒸馏)"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 加载 Teacher
    teacher = TeacherActor().to(device)
    teacher.load_state_dict(torch.load(teacher_path))
    teacher.eval()

    # Student
    student = StudentActor().to(device)
    optimizer = torch.optim.Adam(student.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    # 蒸馏数据 (需要从 Teacher 收集)
    # TODO: 实现数据收集

    print('Training Student (distillation)...')
    for epoch in range(num_epochs):
        # TODO: 蒸馏训练
        pass

    torch.save(student.state_dict(), './checkpoints_isaac/student_actor.pt')


def export_model(student_path, image_size=128):
    """导出部署模型 (TorchScript)"""
    device = torch.device('cpu')

    student = StudentActor(image_size=image_size)
    student.load_state_dict(torch.load(student_path, map_location=device))
    student.eval()

    # TorchScript 导出
    example_image = torch.randn(1, 3, image_size, image_size)
    example_proprio = torch.randn(1, 12)

    scripted = torch.jit.trace(student, (example_image, example_proprio))
    scripted.save('./checkpoints_isaac/visual_grasp_ts.pt')

    print('Exported: visual_grasp_ts.pt')
    print(f'Input: image(3,{image_size},{image_size}), proprio(12)')
    print(f'Output: action(7)')


# ============ 主函数 ============

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['teacher', 'student', 'export'],
                        default='teacher')
    parser.add_argument('--teacher-path', default='./checkpoints_isaac/teacher_actor.pt')
    parser.add_argument('--epochs', type=int, default=1000)
    args = parser.parse_args()

    if args.stage == 'teacher':
        train_teacher(args.epochs)
    elif args.stage == 'student':
        train_student(args.teacher_path)
    elif args.stage == 'export':
        export_model('./checkpoints_isaac/student_actor.pt')
