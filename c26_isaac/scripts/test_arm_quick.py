#!/usr/bin/env python3
"""快速测试机械臂硬件 — 无需视觉

测试项:
1. 串口连接
2. 归零
3. 各关节运动
4. 夹爪开合
5. FK 验证
6. 简单抓取动作序列

用法:
  python3 test_arm_quick.py              # 交互式测试
  python3 test_arm_quick.py --auto       # 自动测试 (不需确认)
  python3 test_arm_quick.py --grasp-only # 只测试抓取序列
"""
import argparse
import math
import sys
import time

import numpy as np
import serial


# ============ FK (与训练一致) ============

def compute_fk_np(joint_angles):
    """NumPy FK — 与训练脚本一致"""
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

        if axis == 0:
            R_joint = np.array([
                [math.cos(theta), -math.sin(theta), 0],
                [math.sin(theta),  math.cos(theta), 0],
                [0, 0, 1]
            ])
        else:
            R_joint = np.array([
                [math.cos(theta), 0, math.sin(theta)],
                [0, 1, 0],
                [-math.sin(theta), 0, math.cos(theta)]
            ])

        R = R @ R_joint
        pos = pos + R @ np.array(offset)

    return pos


# ============ 串口控制 ============

class ArmSerial:
    PWM_CENTER = 1500
    PWM_MIN = 500
    PWM_MAX = 2500
    RAD_TO_PWM = 1000 / math.pi

    def __init__(self, port='/dev/ttyACM0', baudrate=115200, num_joints=6):
        self.port = port
        self.num_joints = num_joints
        self.ser = None
        self.joint_angles = np.zeros(num_joints)

    def connect(self):
        try:
            self.ser = serial.Serial(self.port, 115200, timeout=1)
            self._send_raw(b"$DJR!")
            time.sleep(0.3)
            self.ser.read(self.ser.in_waiting)
            print(f"[ARM] ✅ 连接成功: {self.port}")
            return True
        except Exception as e:
            print(f"[ARM] ❌ 连接失败: {e}")
            return False

    def _send_raw(self, data):
        if self.ser:
            self.ser.write(data)
            self.ser.flush()

    def send_joints(self, joint_angles, time_ms=500):
        if self.ser is None:
            return
        joint_angles = np.clip(joint_angles, -2.356, 2.356)
        pwms = [int(self.PWM_CENTER + a * self.RAD_TO_PWM)
                for a in joint_angles[:self.num_joints]]
        parts = b"".join(
            f"#{i:03d}P{max(self.PWM_MIN, min(self.PWM_MAX, int(p))):04d}"
            f"T{time_ms:04d}!".encode()
            for i, p in enumerate(pwms)
        )
        self._send_raw(b"{" + parts + b"}")
        self.joint_angles = joint_angles.copy()

    def send_gripper(self, value, time_ms=300):
        if self.ser is None:
            return
        pwm = int(2000 - (value + 1) * 500)
        pwm = max(self.PWM_MIN, min(self.PWM_MAX, pwm))
        cmd = f"#{self.num_joints:03d}P{pwm:04d}T{time_ms:04d}!".encode()
        self._send_raw(cmd)

    def home(self, time_ms=1000):
        print("[ARM] 归零...")
        self.send_joints(np.zeros(self.num_joints), time_ms)
        time.sleep(time_ms / 1000 + 0.3)
        ee = compute_fk_np(np.zeros(6))
        print(f"[ARM] 归零完成, EE = ({ee[0]:.3f}, {ee[1]:.3f}, {ee[2]:.3f})")

    def close(self):
        if self.ser:
            self._send_raw(b"$DJR!")
            self.ser.close()


# ============ 测试序列 ============

def test_joints(arm):
    """逐关节测试"""
    print("\n=== 关节逐个测试 ===")
    print("观察每个关节是否运动正确方向和范围\n")

    for j in range(6):
        print(f"--- Joint {j+1} ---")
        angles = np.zeros(6)

        # 正向
        angles[j] = 0.5
        arm.send_joints(angles, 500)
        time.sleep(0.8)
        ee = compute_fk_np(angles)
        print(f"  +0.5 rad: EE = ({ee[0]:.3f}, {ee[1]:.3f}, {ee[2]:.3f})")

        # 负向
        angles[j] = -0.5
        arm.send_joints(angles, 500)
        time.sleep(0.8)
        ee = compute_fk_np(angles)
        print(f"  -0.5 rad: EE = ({ee[0]:.3f}, {ee[1]:.3f}, {ee[2]:.3f})")

        # 回零
        angles[j] = 0
        arm.send_joints(angles, 300)
        time.sleep(0.5)

    print("\n✅ 关节测试完成")


def test_gripper(arm):
    """夹爪测试"""
    print("\n=== 夹爪测试 ===")

    print("打开夹爪...")
    arm.send_gripper(-1.0, 500)
    time.sleep(1.0)

    print("闭合夹爪...")
    arm.send_gripper(1.0, 500)
    time.sleep(1.0)

    print("半开...")
    arm.send_gripper(0.0, 300)
    time.sleep(0.5)

    print("打开...")
    arm.send_gripper(-1.0, 300)
    time.sleep(0.5)

    print("✅ 夹爪测试完成")


def test_grasp_sequence(arm):
    """模拟抓取序列 — 验证完整动作链"""
    print("\n=== 抓取动作序列测试 ===")
    print("模拟: 归零 → 接近物体 → 闭合夹爪 → 搬运 → 松开\n")

    # 1. 归零
    arm.home()
    arm.send_gripper(-1.0, 500)  # 打开夹爪
    time.sleep(1.0)

    # 2. 预设抓取姿态 (臂向前伸)
    # joint 1 (yaw): 0, joint 2-4 (pitch): 向前倾斜
    grasp_pose = np.array([0.0, 0.8, -0.5, 0.3, 0.0, 0.0])
    arm.send_joints(grasp_pose, 800)
    time.sleep(1.2)
    ee = compute_fk_np(grasp_pose)
    print(f"抓取姿态: EE = ({ee[0]:.3f}, {ee[1]:.3f}, {ee[2]:.3f})")

    # 3. 闭合夹爪
    print("闭合夹爪...")
    arm.send_gripper(0.8, 400)
    time.sleep(0.8)

    # 4. 抬起
    lift_pose = grasp_pose.copy()
    lift_pose[1] -= 0.3  # joint 2 微调
    lift_pose[2] += 0.2  # joint 3 微调
    arm.send_joints(lift_pose, 600)
    time.sleep(1.0)
    ee = compute_fk_np(lift_pose)
    print(f"抬起姿态: EE = ({ee[0]:.3f}, {ee[1]:.3f}, {ee[2]:.3f})")

    # 5. 搬运到侧面
    deliver_pose = np.array([0.8, 0.6, -0.3, 0.2, 0.0, 0.0])
    arm.send_joints(deliver_pose, 800)
    time.sleep(1.2)
    ee = compute_fk_np(deliver_pose)
    print(f"放置姿态: EE = ({ee[0]:.3f}, {ee[1]:.3f}, {ee[2]:.3f})")

    # 6. 松开
    print("松开夹爪...")
    arm.send_gripper(-1.0, 400)
    time.sleep(0.8)

    # 7. 归零
    arm.home()

    print("\n✅ 抓取序列测试完成")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', default='/dev/ttyACM0')
    parser.add_argument('--auto', action='store_true')
    parser.add_argument('--grasp-only', action='store_true')
    args = parser.parse_args()

    arm = ArmSerial(port=args.port)
    if not arm.connect():
        sys.exit(1)

    try:
        if args.grasp_only:
            test_grasp_sequence(arm)
        else:
            arm.home()
            if not args.auto:
                input("按 Enter 开始关节测试...")
            test_joints(arm)

            if not args.auto:
                input("按 Enter 开始夹爪测试...")
            test_gripper(arm)

            if not args.auto:
                input("按 Enter 开始抓取序列测试...")
            test_grasp_sequence(arm)

            print("\n🎉 所有测试完成！")
            print("如果关节运动方向不对，需要检查 URDF 或舵机接线。")
            print("如果夹爪开合反了，需要调整 send_gripper 的 PWM 映射。")

    except KeyboardInterrupt:
        print("\n中断")
    finally:
        arm.home()
        arm.close()


if __name__ == '__main__':
    main()
