#!/usr/bin/env python3
"""C26 视觉抓取环境 - Isaac Sim 实现

C26 机械臂规格:
- 6 DOF 机械臂 (6 个 revolute joints)
- 1 夹爪 (prismatic, 左右联动)
- 舵机: ZX15S×2 + ZX15D×3 + ZX30D×1

观测空间:
- RGB 图像 (3, 128, 128): 夹爪末端摄像头
- 关节状态 (12): 6 关节角度 + 6 关节角速度

动作空间 (7):
- [0:6]: 6 关节增量 (rad, ±0.05)
- [6]: 夹爪命令 (0=张开, 1=闭合)

奖励:
- 距离惩罚: 末端到物体距离
- 抓取成功: 夹爪闭合 + 距离近
- 提起奖励: 物体离开地面
"""
import os
import math
import numpy as np
import torch
import gymnasium as gym
from gymnasium import spaces

# 复用 Isaac Sim 初始化 (与 parallel_nav_env 相同)
_isaac_initialized = False
_app = None


def _init_isaac(headless=True):
    global _isaac_initialized, _app
    if _isaac_initialized:
        return
    from isaacsim import SimulationApp
    experience = os.path.join(os.path.dirname(__file__), '..', '..', 'c26_nav.kit')
    experience = os.path.abspath(experience)
    _app = SimulationApp({'headless': headless, 'experience': experience})
    _isaac_initialized = True


class VisualGraspEnv:
    """视觉抓取环境"""

    def __init__(self, num_envs=8, image_size=128, max_steps=200,
                 difficulty=0.0, env_spacing=4.0, headless=True):
        self.num_envs = num_envs
        self.image_size = image_size
        self.max_steps = max_steps
        self.difficulty = difficulty

        # 观测空间: 图像展平 + 关节状态
        img_dim = 3 * image_size * image_size
        proprio_dim = 12  # 6 关节角度 + 6 关节角速度
        self.obs_dim = img_dim + proprio_dim
        self.proprio_dim = proprio_dim

        self.single_observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.obs_dim,), dtype=np.float32
        )
        self.single_action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(7,), dtype=np.float32  # 6 关节增量 + 1 夹爪
        )

        # 初始化 Isaac Sim
        _init_isaac(headless)
        self._setup_world()

        # 状态
        self.joint_angles = torch.zeros((num_envs, 6))
        self.joint_vels = torch.zeros((num_envs, 6))
        self.gripper_state = torch.zeros(num_envs)
        self.step_counts = torch.zeros(num_envs, dtype=torch.int32)
        self.prev_actions = torch.zeros((num_envs, 7))

        # 物体位置
        self.object_pos = torch.zeros((num_envs, 3))
        self.target_pos = torch.zeros((num_envs, 3))

        # 摄像头
        self.cameras = []

    def _setup_world(self):
        """设置 Isaac Sim World"""
        from omni.isaac.core import World
        from omni.isaac.core.articulations import Articulation
        from omni.isaac.sensor import Camera

        self.world = World(stage_units_in_meters=1.0)

        # 加载 C26 模型
        usd_path = os.path.join(os.path.dirname(__file__), '..', 'assets', 'usd', 'c26.usd')
        usd_path = os.path.abspath(usd_path)

        # 创建多个环境
        self.robots = []
        for i in range(self.num_envs):
            env_x = (i % 4) * 4.0
            env_y = (i // 4) * 4.0

            # 添加机器人
            from isaacsim.core.utils.stage import add_reference_to_stage
            prim_path = f'/World/env_{i}/C26'
            add_reference_to_stage(usd_path=usd_path, prim_path=prim_path)

            robot = Articulation(prim_path=prim_path, name=f'c26_{i}')
            self.world.scene.add(robot)
            self.robots.append(robot)

            # 添加夹爪末端摄像头
            camera = Camera(
                prim_path=f'{prim_path}/arm_joint_6_link/camera',
                resolution=(self.image_size, self.image_size),
            )
            self.cameras.append(camera)

        # 添加地面和物体
        self._setup_scene()

    def _setup_scene(self):
        """设置场景: 地面 + 随机物体"""
        from pxr import UsdGeom, UsdPhysics, Gf

        stage = self.world.stage

        # 地面
        from omni.isaac.core.objects import GroundPlane
        self.world.scene.add(GroundPlane(prim_path="/World/Ground"))

        # 物体 (每个环境一个)
        self.object_prims = []
        for i in range(self.num_envs):
            env_x = (i % 4) * 4.0
            env_y = (i // 4) * 4.0

            # 随机物体位置
            obj_x = env_x + np.random.uniform(-0.3, 0.3)
            obj_y = env_y + np.random.uniform(-0.3, 0.3)
            obj_z = 0.05  # 地面上

            self.object_pos[i] = torch.tensor([obj_x, obj_y, obj_z])

            # 创建物体 (简单立方体)
            obj_path = f'/World/env_{i}/Object'
            cube = UsdGeom.Cube.Define(stage, obj_path)
            cube.AddTranslateOp().Set(Gf.Vec3d(float(obj_x), float(obj_y), float(obj_z)))
            cube.CreateSizeAttr(0.05)  # 5cm 立方体
            UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim())
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim())

            self.object_prims.append(obj_path)

    def _get_camera_image(self, env_idx):
        """获取摄像头图像

        Returns:
            image: (3, H, W) float32 tensor, [0, 1]
        """
        camera = self.cameras[env_idx]
        camera.initialize()

        # 获取 RGBA 图像
        rgba = camera.get_rgba()  # (H, W, 4)
        rgb = rgba[:, :, :3].astype(np.float32) / 255.0

        return torch.from_numpy(rgb).permute(2, 0, 1)  # (3, H, W)

    def _get_proprio(self, env_idx):
        """获取关节状态

        Returns:
            proprio: (12,) tensor [joint_angles(6), joint_vels(6)]
        """
        robot = self.robots[env_idx]

        # 获取关节状态
        joint_pos = robot.get_joint_positions()  # (num_joints,)
        joint_vel = robot.get_joint_velocities()  # (num_joints,)

        # 只取机械臂 6 个关节 (跳过轮子)
        arm_jpos = joint_pos[4:10] if len(joint_pos) >= 10 else joint_pos[:6]
        arm_jvel = joint_vel[4:10] if len(joint_vel) >= 10 else joint_vel[:6]

        self.joint_angles[env_idx] = torch.from_numpy(arm_jpos)
        self.joint_vels[env_idx] = torch.from_numpy(arm_jvel)

        return torch.cat([
            self.joint_angles[env_idx],
            self.joint_vels[env_idx],
        ])

    def _get_obs(self):
        """获取所有环境的观测

        Returns:
            obs: (num_envs, obs_dim) tensor
        """
        obs = torch.zeros(self.num_envs, self.obs_dim)

        for i in range(self.num_envs):
            # 图像
            image = self._get_camera_image(i)
            img_flat = image.flatten()

            # 关节状态
            proprio = self._get_proprio(i)

            # 拼接
            obs[i] = torch.cat([img_flat, proprio])

        return obs

    def _compute_reward(self, env_idx):
        """计算奖励

        Returns:
            reward: float
            done: bool
            info: dict
        """
        robot = self.robots[env_idx]

        # 末端执行器位置 (近似)
        # 需要从 FK 计算，这里简化
        ee_pos = self._get_end_effector_pos(env_idx)

        # 物体位置
        obj_pos = self.object_pos[env_idx]

        # 距离
        dist = torch.norm(ee_pos - obj_pos).item()

        # 奖励
        reward = 0.0

        # 1. 距离奖励 (dense)
        reward -= dist * 2.0

        # 2. 抓取成功 (夹爪闭合 + 距离近)
        if dist < 0.05 and self.gripper_state[env_idx] > 0.5:
            reward += 10.0

            # 3. 提起奖励 (物体离开地面)
            if obj_pos[2] > 0.1:
                reward += 20.0

        # 4. 碰撞惩罚
        # TODO: 检测碰撞

        # 5. 动作平滑
        action_diff = torch.norm(self.prev_actions[env_idx] - self.prev_actions[env_idx])
        reward -= 0.01 * action_diff.item()

        done = False
        info = {
            'distance': dist,
            'grasped': dist < 0.05 and self.gripper_state[env_idx] > 0.5,
        }

        return reward, done, info

    def _get_end_effector_pos(self, env_idx):
        """获取末端执行器位置 (简化)"""
        # TODO: 使用正运动学计算
        # 这里返回一个近似值
        return torch.zeros(3)

    def reset(self):
        """重置所有环境"""
        self.world.reset()

        # 随机化物体位置
        for i in range(self.num_envs):
            self._randomize_object(i)

        # 初始化摄像头
        for camera in self.cameras:
            camera.initialize()

        obs = self._get_obs()
        return obs, {}

    def _randomize_object(self, env_idx):
        """随机化物体位置"""
        env_x = (env_idx % 4) * 4.0
        env_y = (env_idx // 4) * 4.0

        # 根据难度调整范围
        range_x = 0.2 + 0.3 * self.difficulty
        range_y = 0.2 + 0.3 * self.difficulty

        obj_x = env_x + np.random.uniform(-range_x, range_x)
        obj_y = env_y + np.random.uniform(-range_y, range_y)
        obj_z = 0.05

        self.object_pos[env_idx] = torch.tensor([obj_x, obj_y, obj_z])

        # 更新 USD 物体位置
        # TODO: 移动物体 prim

    def step(self, actions):
        """执行动作

        Args:
            actions: (num_envs, 7) tensor [joint_deltas(6), gripper(1)]

        Returns:
            obs, rewards, terminated, truncated, info
        """
        if isinstance(actions, torch.Tensor):
            actions = actions.detach().cpu()

        rewards = torch.zeros(self.num_envs, 1)
        terminated = torch.zeros(self.num_envs, 1)
        truncated = torch.zeros(self.num_envs, 1)
        infos = []

        for i in range(self.num_envs):
            # 分离动作
            joint_delta = actions[i, :6] * 0.05  # 缩放到 ±0.05 rad
            gripper_cmd = actions[i, 6]

            # 应用关节增量
            new_angles = self.joint_angles[i] + joint_delta
            # 限制关节范围 [-2.356, 2.356]
            new_angles = torch.clamp(new_angles, -2.356, 2.356)

            # 设置关节目标
            self.robots[i].set_joint_position_targets(new_angles.numpy())

            # 夹爪控制
            if gripper_cmd > 0:
                # 闭合
                self.gripper_state[i] = 1.0
            else:
                # 张开
                self.gripper_state[i] = 0.0

            # 物理步进
            self.world.step(render=False)

            # 计算奖励
            reward, done, info = self._compute_reward(i)
            rewards[i] = reward
            infos.append(info)

            if done:
                terminated[i] = 1.0

            # 超时检查
            self.step_counts[i] += 1
            if self.step_counts[i] >= self.max_steps:
                truncated[i] = 1.0

        self.prev_actions = actions.clone()
        obs = self._get_obs()

        return obs, rewards, terminated, truncated, {'infos': infos}

    def close(self):
        """关闭环境 (不关闭 Isaac Sim，因为是全局共享的)"""
        pass


# ============ 测试 ============

if __name__ == '__main__':
    env = VisualGraspEnv(num_envs=2, image_size=128, headless=False)
    obs, _ = env.reset()
    print(f'Obs shape: {obs.shape}')

    for step in range(100):
        action = torch.randn(2, 7) * 0.1
        obs, reward, term, trunc, info = env.step(action)
        print(f'Step {step}: reward={reward.mean().item():.2f}')

    env.close()
