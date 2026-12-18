#!/usr/bin/env python3
"""测试机械臂模型 (Isaac Sim 可视化)

用法:
    python test_arm_model.py                    # 默认测试
    python test_arm_model.py --checkpoint xxx.pt # 指定模型
"""
import os
import sys
import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_model(checkpoint_path=None, num_steps=200):
    """在 Isaac Sim 中测试模型"""
    # 初始化 Isaac Sim
    from isaacsim import SimulationApp
    experience = os.path.join(os.path.dirname(__file__), '..', '..', 'c26_nav.kit')
    experience = os.path.abspath(experience)
    app = SimulationApp({'headless': False, 'experience': experience})

    from omni.isaac.core import World
    from isaacsim.core.utils.stage import add_reference_to_stage
    from omni.isaac.core.robots import Robot
    from pxr import PhysicsSchemaTools, Gf, UsdGeom, UsdPhysics

    # 加载模型
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if checkpoint_path is None:
        # 模型在项目根目录的 checkpoints_isaac 下
        checkpoint_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            'checkpoints_isaac', 'arm_actor_ts.pt'
        )

    model = torch.jit.load(checkpoint_path, map_location=device)
    model.eval()
    print(f'Loaded model: {checkpoint_path}')

    # 创建环境
    world = World(stage_units_in_meters=1.0)

    # 加载机器人
    usd_path = os.path.join(os.path.dirname(__file__), '..', 'assets', 'usd', 'c26.usd')
    usd_path = os.path.abspath(usd_path)

    prim_path = '/World/C26'
    add_reference_to_stage(usd_path=usd_path, prim_path=prim_path)
    robot = world.scene.add(Robot(prim_path=prim_path, name='c26'))

    # 添加目标物体
    stage = world.stage
    obj_x, obj_y, obj_z = 0.3, 0.2, 0.05
    cube = UsdGeom.Cube.Define(stage, '/World/Object')
    cube.AddTranslateOp().Set(Gf.Vec3d(float(obj_x), float(obj_y), float(obj_z)))
    cube.CreateSizeAttr(0.05)
    UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim())
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())

    # 地面
    PhysicsSchemaTools.addGroundPlane(
        stage, '/World/Ground', 'Z', 200.0,
        Gf.Vec3f(0, 0, 0), Gf.Vec3f(0.5, 0.5, 0.5)
    )

    # 初始化
    world.reset()
    robot.initialize()

    # 状态
    joint_angles = np.zeros(6)
    object_pos = np.array([obj_x, obj_y, obj_z])

    print(f'\n=== 开始测试 ===')
    print(f'目标物体位置: ({obj_x}, {obj_y}, {obj_z})')
    print(f'测试步数: {num_steps}')

    for step in range(num_steps):
        # 获取关节状态
        jpos = robot.get_joint_positions()
        jvel = robot.get_joint_velocities()

        # 机械臂关节 (索引 4-9)
        arm_jpos = jpos[4:10] if len(jpos) >= 10 else jpos[:6]
        arm_jvel = jvel[4:10] if len(jvel) >= 10 else jvel[:6]

        # 物体相对位置 (简化)
        obj_rel = object_pos  # 假设末端在原点

        # 构建观测
        obs = np.concatenate([
            arm_jpos,      # 6
            arm_jvel,      # 6
            object_pos,    # 3
            obj_rel,       # 3
        ])
        obs_tensor = torch.tensor(obs, dtype=torch.float32).unsqueeze(0).to(device)

        # 模型推理
        with torch.no_grad():
            action = model(obs_tensor).squeeze().cpu().numpy()

        # 更新关节
        delta = action[:6] * 0.05
        joint_angles += delta
        joint_angles = np.clip(joint_angles, -2.356, 2.356)

        # 构建完整关节位置
        full_positions = np.zeros(12)
        full_positions[4:10] = joint_angles

        # 设置关节
        robot.set_joint_positions(full_positions)

        # 物理步进
        world.step(render=False)

        # 日志
        if step % 20 == 0:
            gripper_state = "闭合" if action[6] > 0 else "张开"
            print(f'Step {step}: joints={joint_angles[:3]}..., gripper={gripper_state}')

    print('\n=== 测试完成 ===')
    app.close()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, default=None)
    parser.add_argument('--steps', type=int, default=200)
    args = parser.parse_args()

    test_model(args.checkpoint, args.steps)
