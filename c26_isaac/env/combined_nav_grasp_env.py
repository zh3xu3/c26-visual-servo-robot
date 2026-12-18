#!/usr/bin/env python3
"""C26 联合仿真环境: 导航 + 抓取

流程:
1. Phase 1 (导航): nav 模型控制底盘避障导航到物体附近, 臂保持收拢
2. 切换: 距离物体 < 0.3m 时切换到抓取模式
3. Phase 2 (抓取): grasp 模型控制臂 reach+grasp+transport, 底盘停止

观测空间:
- Nav:  60 lidar + 9 proprio = 69D
- Grasp: joint(6) + gripper(1) + ee(3) + obj(3) + target(3) + gripped(1) + prev(7) = 24D

动作空间:
- Nav:  [vx, vy, omega] → 底盘速度
- Grasp: [joint_delta(6), gripper] → 臂关节增量 + 夹爪
"""
import os
import math
import numpy as np
import torch
import torch.nn as nn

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


# ============ FK 计算 (与 train_grasp.py 一致) ============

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


# ============ 联合仿真环境 ============

class CombinedNavGraspEnv:
    """导航+抓取联合仿真环境 (Isaac Sim)"""

    # 臂关节名称 (URDF 中的 6 个 revolute joint)
    ARM_JOINT_NAMES = [
        'arm_joint_1_joint', 'arm_joint_2_joint', 'arm_joint_3_joint',
        'arm_joint_4_joint', 'arm_joint_5_joint', 'arm_joint_6_joint',
    ]
    GRIPPER_JOINT_NAMES = ['gripper_left_joint', 'gripper_right_joint']

    # 收拢姿态 (导航时保持)
    TUCKED_ANGLES = [0.0, 0.5, -1.0, 0.0, 0.0, 0.0]

    def __init__(self, num_rays=60, max_range=10.0, dt=0.05,
                 max_nav_steps=1000, max_grasp_steps=300,
                 env_spacing=6.0, headless=True):
        _init_isaac(headless)

        from omni.isaac.core import World
        from isaacsim.core.utils.stage import add_reference_to_stage
        from pxr import PhysicsSchemaTools, Gf, UsdGeom, UsdPhysics

        self.num_rays = num_rays
        self.max_range = max_range
        self.dt = dt
        self.max_nav_steps = max_nav_steps
        self.max_grasp_steps = max_grasp_steps
        self.env_spacing = env_spacing

        # Obs dims
        self.nav_obs_dim = num_rays + 10  # lidar(60) + proprio(10)
        self.grasp_obs_dim = 24  # joint(6)+gripper(1)+ee(3)+obj(3)+target(3)+gripped(1)+prev(7)

        # 创建 World
        self.world = World(stage_units_in_meters=1.0, physics_dt=dt, rendering_dt=dt)
        stage = self.world.stage

        # 地面
        PhysicsSchemaTools.addGroundPlane(
            stage, '/World/Ground', 'Z', 50.0,
            Gf.Vec3f(0, 0, 0), Gf.Vec3f(0.5, 0.5, 0.5)
        )

        # USD 路径
        usd_path = os.path.join(os.path.dirname(__file__), '..', 'assets', 'usd', 'c26.usd')
        usd_path = os.path.abspath(usd_path)

        # 创建机器人 (单个环境)
        prim_path = '/World/C26'
        add_reference_to_stage(usd_path=usd_path, prim_path=prim_path)

        from omni.isaac.core.robots import Robot
        self.robot = self.world.scene.add(
            Robot(prim_path=prim_path, name='c26')
        )

        # 物体 (可抓取立方体)
        self.obj_path = '/World/GraspObject'
        obj_box = UsdGeom.Cube.Define(stage, self.obj_path)
        obj_box.AddTranslateOp().Set(Gf.Vec3d(2.0, 0.0, 0.05))
        obj_box.CreateSizeAttr(0.05)
        UsdPhysics.CollisionAPI.Apply(obj_box.GetPrim())
        rb_api = UsdPhysics.RigidBodyAPI.Apply(obj_box.GetPrim())
        mass_api = UsdPhysics.MassAPI.Apply(obj_box.GetPrim())
        mass_api.CreateMassAttr(0.1)

        # 搬运目标 (可视化标记)
        self.target_path = '/World/DropTarget'
        target_box = UsdGeom.Cube.Define(stage, self.target_path)
        target_box.AddTranslateOp().Set(Gf.Vec3d(2.5, 0.5, 0.05))
        target_box.CreateSizeAttr(0.08)

        # Ray 方向
        angles = 2.0 * np.pi * np.arange(num_rays) / num_rays
        self._ray_dirs = np.zeros((num_rays, 3), dtype=np.float32)
        self._ray_dirs[:, 0] = np.cos(angles)
        self._ray_dirs[:, 1] = np.sin(angles)

        # 状态
        self.phase = 'nav'  # 'nav' or 'grasp'
        self.nav_step = 0
        self.grasp_step = 0
        self.joint_angles = np.zeros(6)
        self.gripper_state = -1.0  # -1=开, +1=关
        self.prev_action = np.zeros(7)
        self.obj_gripped = False
        self.arm_base_pos = np.array([0.12, 0.0, 0.14])  # arm_base 在 base_link 上的偏移

        # 目标位置
        self.goal_pos = np.array([2.0, 0.0])  # 导航目标 (物体附近)
        self.obj_pos = np.array([2.0, 0.0, 0.05])  # 物体位置
        self.target_pos = np.array([2.5, 0.5, 0.05])  # 搬运目标

        self._world_initialized = False

    def _init_world(self):
        """首次 reset 时初始化物理世界"""
        if self._world_initialized:
            return
        self.world.reset()
        # 初始化关节索引
        self._init_joint_indices()
        self._world_initialized = True

    def _init_joint_indices(self):
        """获取关节在 Articulation 中的索引"""
        from omni.isaac.core.articulations import Articulation
        # 用 Dynamic Control 获取关节信息
        from omni.isaac.dynamic_control import _dynamic_control
        dc = _dynamic_control.acquire_dynamic_control_interface()

        art = dc.get_articulation(self.robot.prim_path)
        if art is None:
            # 需要先 step 一次让物理引擎初始化
            self.world.step(render=False)
            art = dc.get_articulation(self.robot.prim_path)

        self.arm_joint_indices = []
        self.gripper_joint_indices = []

        for i in range(dc.get_articulation_dof_count(art)):
            dof = dc.get_articulation_dof(art, i)
            name = dc.get_dof_name(dof)
            if name in self.ARM_JOINT_NAMES:
                self.arm_joint_indices.append(i)
            elif name in self.GRIPPER_JOINT_NAMES:
                self.gripper_joint_indices.append(i)

        print(f"Arm joint indices: {self.arm_joint_indices}")
        print(f"Gripper joint indices: {self.gripper_joint_indices}")

    def set_scene(self, obj_pos=None, target_pos=None, robot_pos=None):
        """设置场景参数"""
        if obj_pos is not None:
            self.obj_pos = np.array(obj_pos)
        if target_pos is not None:
            self.target_pos = np.array(target_pos)
        if robot_pos is not None:
            self.robot_start_pos = np.array(robot_pos)
        else:
            self.robot_start_pos = np.array([0.0, 0.0, 0.06])

        # 导航目标: 物体位置 (nav model 会在 0.3-0.5m 处停止)
        self.goal_pos = self.obj_pos[:2].copy()

    def reset(self):
        """重置环境"""
        from pxr import Gf

        self._init_world()

        # 重置机器人位置
        self.robot.set_world_pose(position=self.robot_start_pos)
        self.robot.set_linear_velocity(np.zeros(3))
        self.robot.set_angular_velocity(np.zeros(3))

        # 重置物体位置
        obj_prim = self.world.stage.GetPrimAtPath(self.obj_path)
        if obj_prim.IsValid():
            xformable = obj_prim.GetAttribute('xformOp:translate')
            if xformable:
                xformable.Set(Gf.Vec3d(float(self.obj_pos[0]), float(self.obj_pos[1]), float(self.obj_pos[2])))

        # 重置搬运目标
        target_prim = self.world.stage.GetPrimAtPath(self.target_path)
        if target_prim.IsValid():
            xformable = target_prim.GetAttribute('xformOp:translate')
            if xformable:
                xformable.Set(Gf.Vec3d(float(self.target_pos[0]), float(self.target_pos[1]), float(self.target_pos[2])))

        # 重置臂关节
        self._set_arm_angles(self.TUCKED_ANGLES)
        self._set_gripper(-1.0)  # 打开夹爪

        # 物理步进
        self.world.step(render=False)
        self.world.step(render=False)

        # 重置状态
        self.phase = 'nav'
        self.nav_step = 0
        self.grasp_step = 0
        self.joint_angles = np.array(self.TUCKED_ANGLES)
        self.gripper_state = -1.0
        self.prev_action = np.zeros(7)
        self.obj_gripped = False

        return self._get_nav_obs()

    def step(self, action, mode='nav'):
        """
        执行一步

        Args:
            action: nav 模式 (3D) 或 grasp 模式 (7D)
            mode: 'nav' 或 'grasp'

        Returns:
            obs, done, info
        """
        if mode == 'nav':
            return self._step_nav(action)
        else:
            return self._step_grasp(action)

    def _step_nav(self, action):
        """导航步: 控制底盘"""
        a = np.clip(action, -1.0, 1.0)
        vx = a[0] * 1.5
        vy = a[1] * 1.5
        omega = a[2] * 3.0

        self.robot.set_linear_velocity(np.array([vx, vy, 0.0]))
        self.robot.set_angular_velocity(np.array([0.0, 0.0, omega]))

        # 保持臂收拢
        self._set_arm_angles(self.TUCKED_ANGLES)

        self.world.step(render=False)
        self.nav_step += 1

        # 检查是否到达物体附近
        pos = self._get_robot_pos()
        dist_to_obj = np.linalg.norm(pos[:2] - self.obj_pos[:2])

        done = False
        info = {'phase': 'nav', 'dist_to_obj': dist_to_obj}

        if dist_to_obj < 0.4:
            # 切换到抓取模式
            self.phase = 'grasp'
            done = True
            info['switch_to_grasp'] = True

            # 关键修复: 设置搬运目标为臂可达范围 (训练范围 0.15-0.35m)
            arm_base_world = self._get_robot_pos() + self.arm_base_pos
            # 目标在物体垂直方向 0.25m 处
            obj_dir = self.obj_pos[:2] - arm_base_world[:2]
            obj_dir_norm = obj_dir / (np.linalg.norm(obj_dir) + 1e-6)
            perp_dir = np.array([-obj_dir_norm[1], obj_dir_norm[0]])
            self.target_pos = np.array([
                arm_base_world[0] + perp_dir[0] * 0.25,
                arm_base_world[1] + perp_dir[1] * 0.25,
                self.obj_pos[2]
            ])
            # 更新可视化目标位置
            target_prim = self.world.stage.GetPrimAtPath(self.target_path)
            if target_prim.IsValid():
                from pxr import Gf
                xformable = target_prim.GetAttribute('xformOp:translate')
                if xformable:
                    xformable.Set(Gf.Vec3d(float(self.target_pos[0]), float(self.target_pos[1]), float(self.target_pos[2])))

            # 重置关节到训练范围 (模型从 [-0.5, 0.5] 训练)
            self.joint_angles = np.random.uniform(-0.5, 0.5, 6)
            self._set_arm_angles(self.joint_angles.tolist())
            self.gripper_state = -1.0
            self._set_gripper(-1.0)
            self.prev_action = np.zeros(7)
            self.obj_gripped = False

            obj_rel = self.obj_pos - arm_base_world
            target_rel = self.target_pos - arm_base_world
            print(f"[NAV] 到达物体附近! dist={dist_to_obj:.3f}m, 切换到抓取模式")
            print(f"  物体(arm_base相对): {obj_rel.round(3)}, 目标(arm_base相对): {target_rel.round(3)}")
            return self._get_grasp_obs(), done, info
        elif self.nav_step >= self.max_nav_steps:
            done = True
            info['timeout'] = True
            print(f"[NAV] 超时 ({self.max_nav_steps} steps), dist={dist_to_obj:.3f}m")

        return self._get_nav_obs(), done, info

    def _step_grasp(self, action):
        """抓取步: 控制机械臂"""
        a = np.clip(action, -1.0, 1.0)

        # 更新关节角度
        joint_delta = a[:6] * 0.1  # 与训练一致
        self.joint_angles = np.clip(
            self.joint_angles + joint_delta, -2.356, 2.356
        )
        self._set_arm_angles(self.joint_angles.tolist())

        # 更新夹爪 (与训练一致: 连续控制)
        self.gripper_state = np.clip(
            self.gripper_state + a[6] * 0.2, -1.0, 1.0
        )
        self._set_gripper(self.gripper_state)

        # Debug: 每步打印动作和关节
        if self.grasp_step < 5 or self.grasp_step % 50 == 0:
            print(f"  [DEBUG] step={self.grasp_step} action={a[:6].round(3)} joints={self.joint_angles.round(3)}")

        self.world.step(render=False)
        self.grasp_step += 1

        # 计算 EE 世界位置
        joint_tensor = torch.tensor(self.joint_angles, dtype=torch.float32).unsqueeze(0)
        ee_pos_local = compute_fk(joint_tensor).numpy()[0]
        robot_pos = self._get_robot_pos()
        ee_pos = ee_pos_local + robot_pos + self.arm_base_pos

        # Debug: 打印坐标
        if self.grasp_step < 5 or self.grasp_step % 50 == 0:
            arm_base_world = robot_pos + self.arm_base_pos
            print(f"  [COORD] robot={robot_pos.round(3)}, arm_base_w={arm_base_world.round(3)}, ee_local={ee_pos_local.round(3)}, ee_world={ee_pos.round(3)}")

        # 检查抓取状态
        dist_to_obj = np.linalg.norm(ee_pos - self.obj_pos)
        dist_to_target = np.linalg.norm(ee_pos - self.target_pos)

        # 简单抓取判定: 夹爪闭合 + 距离近
        if not self.obj_gripped and self.gripper_state > 0.5 and dist_to_obj < 0.08:
            self.obj_gripped = True
            print(f"[GRASP] 抓住物体! step={self.grasp_step}")

        # 抓住后物体跟随 EE
        if self.obj_gripped:
            self.obj_pos = ee_pos + np.array([0, 0, -0.03])
            dist_to_obj = np.linalg.norm(ee_pos - self.obj_pos)
            dist_to_target = np.linalg.norm(self.obj_pos - self.target_pos)

        # 搬运判定
        done = False
        info = {
            'phase': 'grasp',
            'ee_pos': ee_pos,
            'dist_to_obj': dist_to_obj,
            'dist_to_target': dist_to_target,
            'obj_gripped': self.obj_gripped,
        }

        if self.obj_gripped and dist_to_target < 0.05:
            done = True
            info['success'] = True
            print(f"[GRASP] 搬运成功! step={self.grasp_step}")
        elif self.grasp_step >= self.max_grasp_steps:
            done = True
            info['timeout'] = True
            print(f"[GRASP] 超时 ({self.max_grasp_steps} steps), dist_target={dist_to_target:.3f}m")

        self.prev_action = a
        return self._get_grasp_obs(), done, info

    def _get_robot_pos(self):
        """获取机器人位置"""
        pos, _ = self.robot.get_world_pose()
        return np.array([pos[0], pos[1], pos[2]])

    def _get_robot_yaw(self):
        """获取机器人朝向"""
        _, orient = self.robot.get_world_pose()
        x, y, z, w = orient
        return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

    def _get_nav_obs(self):
        """构建导航观测 (69D)"""
        from omni.physx import get_physx_scene_query_interface
        query = get_physx_scene_query_interface()

        pos, orient = self.robot.get_world_pose()
        vel = self.robot.get_linear_velocity()
        ang_vel = self.robot.get_angular_velocity()
        x, y, z, w = orient
        yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

        # LiDAR
        cos_yaw, sin_yaw = math.cos(yaw), math.sin(yaw)
        rot = np.array([[cos_yaw, -sin_yaw], [sin_yaw, cos_yaw]], dtype=np.float32)
        dirs = self._ray_dirs.copy()
        dirs[:, :2] = dirs[:, :2] @ rot.T

        origin = [float(pos[0]), float(pos[1]), float(pos[2] + 0.1)]
        scan = np.full(self.num_rays, self.max_range, dtype=np.float32)
        for j in range(self.num_rays):
            d = dirs[j].tolist()
            hit = query.raycast_closest(origin, d, self.max_range)
            if hit and hit['hit']:
                scan[j] = hit['distance']

        # 归一化
        scan_norm = scan / self.max_range

        # 目标方向
        goal_dx = self.goal_pos[0] - pos[0]
        goal_dy = self.goal_pos[1] - pos[1]
        goal_dist = math.sqrt(goal_dx**2 + goal_dy**2)
        goal_yaw = math.atan2(goal_dy, goal_dx)
        heading_err = math.atan2(math.sin(goal_yaw - yaw), math.cos(goal_yaw - yaw))

        # 构建 70D obs: 60 lidar + 10 proprio
        # proprio = [pos_x, pos_y, yaw, vx, vy, omega, goal_dx, goal_dy, goal_dist, heading_err]
        obs = np.zeros(self.nav_obs_dim, dtype=np.float32)
        obs[:self.num_rays] = scan_norm
        obs[self.num_rays] = pos[0] / 2.0      # pos x 归一化
        obs[self.num_rays + 1] = pos[1] / 2.0  # pos y 归一化
        obs[self.num_rays + 2] = yaw / math.pi
        obs[self.num_rays + 3] = vel[0] / 1.5
        obs[self.num_rays + 4] = vel[1] / 1.5
        obs[self.num_rays + 5] = ang_vel[2] / 3.0
        obs[self.num_rays + 6] = goal_dx / 5.0
        obs[self.num_rays + 7] = goal_dy / 5.0
        obs[self.num_rays + 8] = goal_dist / 5.0
        obs[self.num_rays + 9] = heading_err / math.pi

        return obs

    def _get_grasp_obs(self):
        """构建抓取观测 (24D)"""
        # 关节角度
        joint_tensor = torch.tensor(self.joint_angles, dtype=torch.float32).unsqueeze(0)
        ee_pos = compute_fk(joint_tensor).numpy()[0]

        # arm_base 世界位置 = 机器人世界位置 + arm_base 偏移
        robot_pos = self._get_robot_pos()
        arm_base_world = robot_pos + self.arm_base_pos

        obs = np.zeros(24, dtype=np.float32)
        obs[0:6] = self.joint_angles          # 6 关节角度
        obs[6] = self.gripper_state            # 夹爪状态
        obs[7:10] = ee_pos                     # EE 位置 (相对 arm_base)
        obs[10:13] = self.obj_pos - arm_base_world  # 物体位置 (相对 arm_base)
        obs[13:16] = self.target_pos - arm_base_world  # 目标位置 (相对 arm_base)
        obs[16] = 1.0 if self.obj_gripped else 0.0  # 是否抓住
        obs[17:24] = self.prev_action          # 上一步动作

        return obs

    def _set_arm_angles(self, angles):
        """设置臂关节角度"""
        from omni.isaac.dynamic_control import _dynamic_control
        dc = _dynamic_control.acquire_dynamic_control_interface()
        art = dc.get_articulation(self.robot.prim_path)
        if art is None:
            print("[WARN] articulation is None in _set_arm_angles")
            return

        for idx, angle in zip(self.arm_joint_indices, angles):
            dof = dc.get_articulation_dof(art, idx)
            if dof is not None:
                dc.set_dof_position_target(dof, float(angle))
            else:
                print(f"[WARN] dof is None for idx={idx}")

    def _set_gripper(self, value):
        """设置夹爪 (-1=开, +1=关)"""
        from omni.isaac.dynamic_control import _dynamic_control
        dc = _dynamic_control.acquire_dynamic_control_interface()
        art = dc.get_articulation(self.robot.prim_path)
        if art is None:
            return

        # 左右夹爪对称: value>0 闭合, value<0 张开
        left_pos = value * 0.03   # prismatic range [0, 0.03]
        right_pos = -value * 0.03  # 反向

        for idx in self.gripper_joint_indices:
            dof = dc.get_articulation_dof(art, idx)
            if dof is not None:
                if idx == self.gripper_joint_indices[0]:
                    dc.set_dof_position_target(dof, float(left_pos))
                else:
                    dc.set_dof_position_target(dof, float(right_pos))

    def get_phase(self):
        return self.phase

    def close(self):
        pass
