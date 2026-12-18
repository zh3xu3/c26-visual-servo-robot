#!/usr/bin/env python3
"""视觉机械臂专家演示数据采集

用法:
    python collect_visual_demos.py --num-demos 100
    python collect_visual_demos.py --expert ppo --checkpoint ./checkpoints_isaac/arm_ppo.pt
"""
import os
import sys
import torch
import numpy as np
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class ExpertPolicy:
    """专家策略 (可以是 PPO、IK 控制器等)"""

    def __init__(self, policy_type='ik', checkpoint=None):
        self.policy_type = policy_type

        if policy_type == 'ppo' and checkpoint:
            # 加载 PPO 策略
            from models.visual_arm_models import VisualArmActor
            self.model = torch.jit.load(checkpoint)
            self.model.eval()
        elif policy_type == 'ik':
            # IK 控制器 (需要实现)
            self.model = None
        else:
            raise ValueError(f'Unknown policy type: {policy_type}')

    def act(self, obs):
        """返回专家动作"""
        if self.policy_type == 'ppo':
            with torch.no_grad():
                return self.model(obs.unsqueeze(0)).squeeze(0)
        elif self.policy_type == 'ik':
            # IK 控制: 计算关节增量以减小位置误差
            # 这里需要根据实际机械臂实现
            return torch.zeros(6)  # placeholder


def collect_demos(env, expert, num_demos=100, save_dir='./demos'):
    """采集专家演示

    Args:
        env: 环境
        expert: 专家策略
        num_demos: 演示数量
        save_dir: 保存目录
    """
    os.makedirs(save_dir, exist_ok=True)

    demo_count = 0
    ep_count = 0

    while demo_count < num_demos:
        obs, _ = env.reset()
        ep_count += 1

        images = []
        proprios = []
        actions = []

        for step in range(env.max_steps):
            # 获取专家动作
            action = expert.act(obs)

            # 保存数据
            # 需要从环境中获取原始图像和本体感知
            # images.append(current_image)
            # proprios.append(current_proprio)
            actions.append(action.numpy())

            # 执行动作
            obs, reward, term, trunc, info = env.step(action.unsqueeze(0))
            done = (term + trunc).any()

            if done:
                break

        # 保存演示
        if len(actions) > 10:  # 至少 10 步
            demo_path = os.path.join(save_dir, f'demo_{demo_count:04d}.npz')
            np.savez(demo_path,
                     images=np.array(images),
                     proprio=np.array(proprios),
                     actions=np.array(actions))
            demo_count += 1
            print(f'Saved demo {demo_count}/{num_demos} ({len(actions)} steps)')

    print(f'\nCollected {demo_count} demos in {ep_count} episodes')


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--num-demos', type=int, default=100)
    parser.add_argument('--expert', choices=['ik', 'ppo'], default='ik')
    parser.add_argument('--checkpoint', type=str, default=None)
    parser.add_argument('--save-dir', type=str, default='./demos_visual')
    args = parser.parse_args()

    # 创建环境
    from env.visual_arm_env import VisualArmEnv
    env = VisualArmEnv(num_envs=1, image_size=128, headless=False)

    # 创建专家
    expert = ExpertPolicy(args.expert, args.checkpoint)

    # 采集
    collect_demos(env, expert, args.num_demos, args.save_dir)
    env.close()


if __name__ == '__main__':
    main()
