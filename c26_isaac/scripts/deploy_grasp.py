#!/usr/bin/env python3
"""C26 端到端部署: 导航 + 抓取

流程:
1. A* 全局规划 → 子目标序列
2. Worker 局部导航 → 到达物体附近
3. 切换到抓取模式 → reach + grasp + transport

用法:
    python deploy_grasp.py --obj-pos 1.0 2.0 0.0 --target-pos 3.0 4.0 0.0
"""
import os
import sys
import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train_arm_pure import compute_fk


class GraspController:
    """抓取控制器"""

    def __init__(self, model_path='./checkpoints_isaac/grasp_actor_best.pt'):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = torch.jit.load(model_path).to(self.device)
        self.model.eval()

    def get_action(self, obs):
        """获取抓取动作"""
        obs_tensor = torch.tensor(obs, dtype=torch.float32).unsqueeze(0).to(self.device)
        with torch.no_grad():
            action = self.model(obs_tensor)
        return action.cpu().numpy()[0]


class NavigationGraspSystem:
    """导航+抓取系统"""

    def __init__(self, nav_model_path, grasp_model_path):
        self.grasp_controller = GraspController(grasp_model_path)

        # 导航模型 (复用已有的 Worker)
        self.nav_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.nav_model = torch.jit.load(nav_model_path).to(self.nav_device)
        self.nav_model.eval()

    def plan_path(self, start, goal, obstacles=None):
        """A* 全局规划"""
        # 简化版: 直接返回直线路径点
        # 实际应使用 A* 算法
        dist = np.linalg.norm(goal - start)
        num_waypoints = max(2, int(dist / 0.5))
        waypoints = []
        for i in range(num_waypoints + 1):
            t = i / num_waypoints
            waypoints.append(start + t * (goal - start))
        return waypoints

    def navigate_to(self, robot_pos, robot_heading, target_pos, lidar_data):
        """导航到目标位置"""
        obs = np.concatenate([
            lidar_data,
            [robot_pos[0], robot_pos[1], robot_heading],
            [target_pos[0], target_pos[1]],
        ])
        obs_tensor = torch.tensor(obs, dtype=torch.float32).unsqueeze(0).to(self.nav_device)
        with torch.no_grad():
            action = self.nav_model(obs_tensor)
        return action.cpu().numpy()[0]

    def grasp_object(self, joint_angles, gripper_state, obj_pos, target_pos):
        """抓取物体并搬运到目标"""
        # 构建抓取观测
        joint_tensor = torch.tensor(joint_angles, dtype=torch.float32)
        ee_pos = compute_fk(joint_tensor.unsqueeze(0)).numpy()[0]

        obs = np.concatenate([
            joint_angles,                    # 6
            [gripper_state],                 # 1
            ee_pos,                          # 3
            obj_pos,                         # 3
            target_pos,                      # 3
            [0.0],                           # gripped (还没抓)
            np.zeros(7),                     # prev_action
        ])

        action = self.grasp_controller.get_action(obs)
        return action  # 6 arm + 1 gripper

    def run(self, robot_pos, robot_heading, obj_pos, grasp_target_pos, lidar_data):
        """完整流程"""
        print(f"Robot: {robot_pos}, Heading: {robot_heading:.2f}")
        print(f"Object: {obj_pos}")
        print(f"Target: {grasp_target_pos}")

        # Phase 1: 导航到物体附近
        nav_target = obj_pos[:2] + np.array([0.3, 0])  # 距离物体 30cm
        print(f"\nPhase 1: Navigate to {nav_target}")

        for step in range(100):
            action = self.navigate_to(robot_pos, robot_heading, nav_target, lidar_data)
            # 应用动作到机器人 (实际需要 ROS2 接口)
            # robot.apply_action(action)

            dist = np.linalg.norm(robot_pos[:2] - nav_target)
            if dist < 0.3:
                print(f"  Reached object vicinity at step {step}")
                break

        # Phase 2: 抓取物体
        print(f"\nPhase 2: Grasp object at {obj_pos}")
        joint_angles = np.zeros(6)  # 实际应从机器人读取
        gripper_state = -1.0  # 初始打开

        for step in range(200):
            action = self.grasp_object(joint_angles, gripper_state, obj_pos, grasp_target_pos)

            # 应用动作
            joint_angles += action[:6] * 0.1
            joint_angles = np.clip(joint_angles, -2.356, 2.356)
            gripper_state = np.clip(gripper_state + action[6] * 0.2, -1.0, 1.0)

            # 检查是否完成
            joint_tensor = torch.tensor(joint_angles, dtype=torch.float32)
            ee_pos = compute_fk(joint_tensor.unsqueeze(0)).numpy()[0]
            dist_to_target = np.linalg.norm(ee_pos - grasp_target_pos)

            if step % 50 == 0:
                print(f"  Step {step}: EE={ee_pos}, Gripper={gripper_state:.2f}, Dist={dist_to_target:.3f}")

            if dist_to_target < 0.05:
                print(f"  Object delivered at step {step}!")
                return True

        print("  Failed to deliver object")
        return False


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--nav-model', default='./checkpoints_isaac/e2e_curriculum.pt')
    parser.add_argument('--grasp-model', default='./checkpoints_isaac/grasp_actor_best.pt')
    parser.add_argument('--obj-pos', type=float, nargs=3, default=[1.0, 2.0, 0.0])
    parser.add_argument('--target-pos', type=float, nargs=3, default=[3.0, 4.0, 0.0])
    args = parser.parse_args()

    system = NavigationGraspSystem(args.nav_model, args.grasp_model)
    success = system.run(
        robot_pos=np.array([0.0, 0.0, 0.0]),
        robot_heading=0.0,
        obj_pos=np.array(args.obj_pos),
        grasp_target_pos=np.array(args.target_pos),
        lidar_data=np.zeros(360),
    )
    print(f"\nResult: {'SUCCESS' if success else 'FAILED'}")
