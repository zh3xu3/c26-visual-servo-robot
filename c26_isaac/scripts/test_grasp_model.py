#!/usr/bin/env python3
"""测试抓取模型推理 — 无需硬件

测试项:
1. 模型加载
2. 各种场景下的输出
3. 动作合理性检查
4. 与训练环境对比

用法:
  python3 test_grasp_model.py                    # 测试默认模型
  python3 test_grasp_model.py --model grasp_actor.onnx  # 指定模型
  python3 test_grasp_model.py --verbose          # 详细输出
"""
import argparse
import math
import sys

import numpy as np

try:
    import onnxruntime as ort
    HAS_ONNX = True
except ImportError:
    HAS_ONNX = False

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


# ============ FK (与训练一致) ============

def compute_fk(joint_angles):
    """NumPy FK"""
    offsets = [
        (0, 0, 0), (0, 0, -0.08), (0, 0, -0.18),
        (0, 0, -0.13), (0, 0, -0.04), (0, 0, -0.03),
    ]
    axes = [0, 1, 1, 1, 0, 1]
    pos = np.zeros(3)
    R = np.eye(3)
    for i in range(6):
        theta = joint_angles[i]
        axis = axes[i]
        offset = offsets[i]
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        if axis == 0:
            R_joint = np.array([[cos_t, -sin_t, 0], [sin_t, cos_t, 0], [0, 0, 1]])
        else:
            R_joint = np.array([[cos_t, 0, sin_t], [0, 1, 0], [-sin_t, 0, cos_t]])
        R = R @ R_joint
        pos = pos + R @ np.array(offset)
    return pos


def build_obs(joint_angles, gripper_state, obj_pos, target_pos, obj_gripped, prev_action):
    """构建 24D 观测"""
    ee_pos = compute_fk(joint_angles)
    obs = np.zeros(24, dtype=np.float32)
    obs[0:6] = joint_angles
    obs[6] = gripper_state
    obs[7:10] = ee_pos
    obs[10:13] = obj_pos
    obs[13:16] = target_pos
    obs[16] = 1.0 if obj_gripped else 0.0
    obs[17:24] = prev_action
    return obs


# ============ 测试场景 ============

def make_scenarios():
    """创建多种测试场景"""
    scenarios = []

    # 场景 1: 物体在正前方
    scenarios.append({
        'name': '物体在正前方 (x=0.2, y=0)',
        'obj': np.array([0.2, 0.0, 0.0]),
        'target': np.array([0.0, 0.25, 0.0]),
    })

    # 场景 2: 物体在左侧
    scenarios.append({
        'name': '物体在左侧 (x=0.15, y=0.15)',
        'obj': np.array([0.15, 0.15, 0.0]),
        'target': np.array([0.0, -0.2, 0.0]),
    })

    # 场景 3: 物体在右侧
    scenarios.append({
        'name': '物体在右侧 (x=0.15, y=-0.15)',
        'obj': np.array([0.15, -0.15, 0.0]),
        'target': np.array([0.0, 0.2, 0.0]),
    })

    # 场景 4: 物体在远处
    scenarios.append({
        'name': '物体在远处 (x=0.3, y=0)',
        'obj': np.array([0.3, 0.0, 0.0]),
        'target': np.array([0.0, 0.2, 0.0]),
    })

    # 场景 5: 物体在近处
    scenarios.append({
        'name': '物体在近处 (x=0.1, y=0)',
        'obj': np.array([0.1, 0.0, 0.0]),
        'target': np.array([0.0, 0.2, 0.0]),
    })

    # 场景 6: 物体在背后
    scenarios.append({
        'name': '物体在背后 (x=-0.15, y=0)',
        'obj': np.array([-0.15, 0.0, 0.0]),
        'target': np.array([0.2, 0.0, 0.0]),
    })

    return scenarios


def test_model(model_path, verbose=False):
    """测试模型推理"""
    print(f"\n{'='*60}")
    print(f"测试模型: {model_path}")
    print(f"{'='*60}")

    # 加载模型
    if model_path.endswith('.onnx'):
        if not HAS_ONNX:
            print("❌ onnxruntime 未安装")
            return False
        session = ort.InferenceSession(model_path)
        input_name = session.get_inputs()[0].name
        print(f"✅ ONNX 模型加载成功")
        print(f"   Input: {input_name}, shape: {session.get_inputs()[0].shape}")

        def predict(obs):
            obs_batch = obs.reshape(1, -1).astype(np.float32)
            return session.run(None, {input_name: obs_batch})[0][0]

    elif model_path.endswith('.pt'):
        if not HAS_TORCH:
            print("❌ PyTorch 未安装")
            return False
        model = torch.jit.load(model_path)
        model.eval()
        print(f"✅ PyTorch 模型加载成功")

        def predict(obs):
            with torch.no_grad():
                obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
                return model(obs_t).numpy()[0]
    else:
        print(f"❌ 不支持的模型格式: {model_path}")
        return False

    # 测试场景
    scenarios = make_scenarios()
    joint_angles = np.zeros(6)
    gripper_state = -1.0
    prev_action = np.zeros(7)

    print(f"\n{'场景':<35} {'动作范围':<20} {'关节变化':<20} {'夹爪':<8} {'EE距离':<10}")
    print("-" * 95)

    all_ok = True
    for sc in scenarios:
        obs = build_obs(joint_angles, gripper_state, sc['obj'], sc['target'], False, prev_action)
        action = predict(obs)

        # 分析动作
        arm_delta = action[:6]
        gripper_delta = action[6]

        # 模拟执行
        new_joints = np.clip(joint_angles + arm_delta * 0.1, -2.356, 2.356)
        new_gripper = np.clip(gripper_state + gripper_delta * 0.2, -1.0, 1.0)
        new_ee = compute_fk(new_joints)
        dist_to_obj = np.linalg.norm(new_ee - sc['obj'])

        arm_range = f"[{arm_delta.min():.3f}, {arm_delta.max():.3f}]"
        joint_change = f"Δ={np.linalg.norm(arm_delta*0.1):.3f}rad"

        if verbose:
            print(f"\n  {sc['name']}:")
            print(f"    obj: {sc['obj']}, target: {sc['target']}")
            print(f"    obs[0:6] (joints): {obs[0:6].round(3)}")
            print(f"    obs[7:10] (ee): {obs[7:10].round(3)}")
            print(f"    obs[10:13] (obj): {obs[10:13].round(3)}")
            print(f"    action: {action.round(3)}")
            print(f"    new_joints: {new_joints.round(3)}")
            print(f"    new_ee: {new_ee.round(3)}")
            print(f"    dist_to_obj: {dist_to_obj:.3f}m")

        print(f"  {sc['name']:<33} {arm_range:<20} {joint_change:<20} {gripper_delta:+.3f}  {dist_to_obj:.3f}m")

        # 合理性检查
        if np.any(np.abs(action) > 1.01):
            print(f"    ⚠️ 动作超出 [-1, 1] 范围!")
            all_ok = False
        if dist_to_obj > 0.5:
            print(f"    ⚠️ EE 距离物体太远 ({dist_to_obj:.3f}m)")
            all_ok = False

    print(f"\n{'='*60}")
    if all_ok:
        print("✅ 所有场景测试通过")
    else:
        print("⚠️ 部分场景有问题")

    return all_ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='grasp_actor.onnx')
    parser.add_argument('--verbose', action='store_true')
    args = parser.parse_args()

    # 尝试多个路径
    import os
    model_path = args.model
    if not os.path.exists(model_path):
        candidates = [
            f'./checkpoints_isaac/{args.model}',
            f'./{args.model}',
            f'~/c26_deploy/{args.model}',
        ]
        for c in candidates:
            if os.path.exists(c):
                model_path = c
                break

    if not os.path.exists(model_path):
        print(f"❌ 模型文件不存在: {model_path}")
        print("可用模型:")
        import glob
        for f in glob.glob('./checkpoints_isaac/*.onnx') + glob.glob('./checkpoints_isaac/*.pt'):
            print(f"  {f}")
        sys.exit(1)

    test_model(model_path, args.verbose)


if __name__ == '__main__':
    main()
