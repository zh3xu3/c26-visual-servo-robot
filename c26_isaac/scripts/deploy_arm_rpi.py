#!/usr/bin/env python3
"""C26 机械臂抓取部署脚本 (树莓派)

ONNX 模型推理 + 串口通信控制机械臂

用法:
    python3 deploy_arm_rpi.py --obj-pos 0.2 0.1 0.05 --target-pos 0.0 0.25 0.05
    python3 deploy_arm_rpi.py --test-fk  # 测试 FK
    python3 deploy_arm_rpi.py --test-serial  # 测试串口
"""
import argparse
import time
import numpy as np
import onnxruntime as ort

# ============ FK 计算 (与训练一致) ============

def compute_fk(joint_angles):
    """计算末端执行器位置 (相对于 arm_base)

    Args:
        joint_angles: numpy array shape (N,), 关节角度 (rad), N=5 or 6
    Returns:
        ee_pos: numpy array shape (3,), EE 位置 (x, y, z)
    """
    offsets = [
        (0, 0, 0),       # joint 1
        (0, 0, -0.08),   # joint 2
        (0, 0, -0.18),   # joint 3
        (0, 0, -0.13),   # joint 4
        (0, 0, -0.04),   # joint 5
        (0, 0, -0.03),   # joint 6
    ]
    axes = [0, 1, 1, 1, 0, 1]  # 0=Z(yaw), 1=Y(pitch)

    n = len(joint_angles)
    pos = np.zeros(3)
    R = np.eye(3)

    for i in range(n):
        theta = joint_angles[i]
        axis = axes[i]
        offset = offsets[i]

        if axis == 0:  # Z rotation
            cos_t = np.cos(theta)
            sin_t = np.sin(theta)
            R_joint = np.array([
                [cos_t, -sin_t, 0],
                [sin_t,  cos_t, 0],
                [0,      0,     1]
            ])
        else:  # Y rotation
            cos_t = np.cos(theta)
            sin_t = np.sin(theta)
            R_joint = np.array([
                [cos_t,  0, sin_t],
                [0,      1, 0    ],
                [-sin_t, 0, cos_t]
            ])

        R = R @ R_joint
        pos = pos + R @ np.array(offset)

    return pos


# ============ 串口通信 ============

class ArmSerial:
    """C26 机械臂串口通信 (SSC-32 协议)"""

    PWM_MIN, PWM_MAX, PWM_CENTER = 500, 2500, 1500
    RAD_TO_PWM = 1000.0 / 3.14159

    def __init__(self, port='/dev/ttyACM0', baudrate=115200, num_joints=6):
        self.port = port
        self.baudrate = baudrate
        self.ser = None
        self.num_joints = num_joints
        self.joint_angles = np.zeros(num_joints)

    def connect(self):
        """连接串口"""
        try:
            import serial
            self.ser = serial.Serial(self.port, self.baudrate, timeout=0.5)
            # 锁定舵机 — 防止上电自走
            self._send_raw(b"$DJR!")
            time.sleep(0.3)
            self.ser.read(self.ser.in_waiting)
            print(f"[ARM] Connected to {self.port}")
            return True
        except Exception as e:
            print(f"[ARM] Connection failed: {e}")
            return False

    def _send_raw(self, data):
        """非阻塞发送字节"""
        if self.ser:
            self.ser.write(data)
            self.ser.flush()

    def send_joints(self, joint_angles, time_ms=100):
        """发送关节角度命令 (SSC-32 协议)

        Args:
            joint_angles: numpy array (num_joints,), 目标角度 (rad)
            time_ms: 运动时间 (ms)
        """
        if self.ser is None:
            return

        joint_angles = np.clip(joint_angles, -2.356, 2.356)
        pwms = [int(self.PWM_CENTER + a * self.RAD_TO_PWM) for a in joint_angles[:self.num_joints]]

        # SSC-32 协议: #xxxPyyyyTzzzz!
        parts = b"".join(
            f"#{i:03d}P{max(self.PWM_MIN, min(self.PWM_MAX, int(p))):04d}T{time_ms:04d}!".encode()
            for i, p in enumerate(pwms)
        )
        self._send_raw(b"{" + parts + b"}")
        self.joint_angles = joint_angles.copy()

    def send_gripper(self, value, time_ms=200):
        """发送夹爪命令

        Args:
            value: float [-1, 1], -1=开, +1=关
            time_ms: 运动时间 (ms)
        """
        if self.ser is None:
            return

        # PWM: 2000=开, 1000=关
        pwm = int(2000 - (value + 1) * 500)  # -1→2000(开), +1→1000(关)
        pwm = max(self.PWM_MIN, min(self.PWM_MAX, pwm))
        cmd = f"#{self.num_joints:03d}P{pwm:04d}T{time_ms:04d}!".encode()
        self._send_raw(cmd)

    def home(self, time_ms=1000):
        """回到零位"""
        self.send_joints(np.zeros(self.num_joints), time_ms)
        time.sleep(time_ms / 1000 + 0.2)
        print("[ARM] Home position reached")

    def stop(self):
        """紧急停止"""
        self._send_raw(b"$DJR!")

    def close(self):
        if self.ser:
            self.stop()
            self.ser.close()


# ============ 抓取控制器 ============

class GraspController:
    """ONNX 抓取模型推理"""

    def __init__(self, model_path):
        self.session = ort.InferenceSession(model_path)
        self.input_name = self.session.get_inputs()[0].name
        print(f"[GRASP] Model loaded: {model_path}")

    def predict(self, obs):
        """推理

        Args:
            obs: numpy array (24,), 观测向量
        Returns:
            action: numpy array (7,), [joint_delta(6), gripper]
        """
        obs_batch = obs.reshape(1, -1).astype(np.float32)
        result = self.session.run(None, {self.input_name: obs_batch})
        return result[0][0]


def build_grasp_obs(joint_angles, gripper_state, obj_pos, target_pos, obj_gripped, prev_action):
    """构建抓取观测 (24D)

    与训练环境一致:
    [joint(6), gripper(1), ee_pos(3), obj_pos(3), target_pos(3), gripped(1), prev_action(7)]
    """
    n = len(joint_angles)
    ee_pos = compute_fk(joint_angles)

    obs = np.zeros(24, dtype=np.float32)
    obs[0:n] = joint_angles  # 5 or 6 joints
    obs[6] = gripper_state
    obs[7:10] = ee_pos
    obs[10:13] = obj_pos  # 相对于 arm_base
    obs[13:16] = target_pos  # 相对于 arm_base
    obs[16] = 1.0 if obj_gripped else 0.0
    obs[17:24] = prev_action

    return obs


# ============ 主控制循环 ============

def run_grasp(controller, arm_serial, obj_pos, target_pos, max_steps=200, dt=0.05):
    """运行抓取任务

    Args:
        controller: GraspController
        arm_serial: ArmSerial
        obj_pos: numpy (3,), 物体位置 (相对 arm_base)
        target_pos: numpy (3,), 目标位置 (相对 arm_base)
        max_steps: 最大步数
        dt: 控制周期 (秒)
    """
    print(f"\n{'='*50}")
    print(f"Grasp Task")
    print(f"  Object: {obj_pos}")
    print(f"  Target: {target_pos}")
    print(f"{'='*50}\n")

    # 初始化
    joint_angles = np.random.uniform(-0.5, 0.5, 6)
    gripper_state = -1.0
    prev_action = np.zeros(7)
    obj_gripped = False

    arm_serial.send_joints(joint_angles)
    arm_serial.send_gripper(gripper_state)
    time.sleep(0.5)

    for step in range(max_steps):
        # 构建观测
        obs = build_grasp_obs(
            joint_angles, gripper_state,
            obj_pos, target_pos,
            obj_gripped, prev_action
        )

        # 推理
        action = controller.predict(obs)
        action = np.clip(action, -1.0, 1.0)

        # 更新关节
        joint_delta = action[:6] * 0.1
        joint_angles = np.clip(joint_angles + joint_delta, -2.356, 2.356)

        # 更新夹爪
        gripper_state = np.clip(gripper_state + action[6] * 0.2, -1.0, 1.0)

        # 发送命令
        arm_serial.send_joints(joint_angles)
        arm_serial.send_gripper(gripper_state)

        # 计算状态
        ee_pos = compute_fk(joint_angles)
        dist_to_obj = np.linalg.norm(ee_pos - obj_pos)
        dist_to_target = np.linalg.norm(ee_pos - target_pos)

        # 抓取判定
        if not obj_gripped and gripper_state > 0.5 and dist_to_obj < 0.08:
            obj_gripped = True
            print(f"[GRASP] Object gripped at step {step}!")

        # 搬运判定
        if obj_gripped:
            obj_pos = ee_pos + np.array([0, 0, -0.03])
            dist_to_target = np.linalg.norm(obj_pos - target_pos)

            if dist_to_target < 0.05:
                print(f"[GRASP] Object delivered at step {step}!")
                return True

        # 日志
        if step % 20 == 0:
            print(f"  Step {step}: EE={ee_pos.round(3)}, "
                  f"dist_obj={dist_to_obj:.3f}, dist_target={dist_to_target:.3f}, "
                  f"gripper={gripper_state:.2f}")

        prev_action = action
        time.sleep(dt)

    print(f"[GRASP] Timeout after {max_steps} steps")
    return False


# ============ 测试函数 ============

def test_fk():
    """测试 FK 计算"""
    print("Testing FK...")

    # 全零 → 应该在 (0, 0, -0.46)
    joints = np.zeros(6)
    ee = compute_fk(joints)
    print(f"  All zeros: EE={ee}, expected=(0, 0, -0.46)")

    # 随机
    joints = np.random.uniform(-0.5, 0.5, 6)
    ee = compute_fk(joints)
    dist = np.linalg.norm(ee)
    print(f"  Random: EE={ee.round(3)}, dist={dist:.3f}m")

    # 检查范围
    max_dist = 0
    for _ in range(1000):
        joints = np.random.uniform(-2.356, 2.356, 6)
        ee = compute_fk(joints)
        d = np.linalg.norm(ee)
        max_dist = max(max_dist, d)
    print(f"  Max reach (1000 random): {max_dist:.3f}m")


def test_serial(port='/dev/ttyACM0', num_joints=6):
    """测试串口通信"""
    print(f"Testing serial on {port} ({num_joints} joints)...")

    arm = ArmSerial(port, num_joints=num_joints)
    if not arm.connect():
        print("Failed to connect")
        return

    # 测试移动到零位
    print("  Moving to home position...")
    arm.home(1000)

    # 测试夹爪
    print("  Testing gripper...")
    arm.send_gripper(-1.0)  # 打开
    time.sleep(0.5)
    arm.send_gripper(1.0)   # 关闭
    time.sleep(0.5)
    arm.send_gripper(-1.0)  # 打开

    # 测试关节移动
    print("  Testing joint movement...")
    test_angles = np.array([0.5, -0.3, 0.2, -0.1, 0.0, 0.0])[:num_joints]
    arm.send_joints(test_angles, 500)
    time.sleep(1)

    ee = compute_fk(test_angles)
    print(f"  EE position: {ee.round(3)}")

    # 回零位
    arm.home(1000)
    arm.close()
    print("Test complete")


# ============ 主函数 ============

def main():
    parser = argparse.ArgumentParser(description='C26 Arm Grasp Deployment')
    parser.add_argument('--model', default='grasp_actor.onnx', help='ONNX model path')
    parser.add_argument('--port', default='/dev/ttyACM0', help='Serial port')
    parser.add_argument('--num-joints', type=int, default=6, help='Number of arm joints')
    parser.add_argument('--obj-pos', type=float, nargs=3, default=[0.2, 0.1, 0.05],
                        help='Object position (relative to arm_base)')
    parser.add_argument('--target-pos', type=float, nargs=3, default=[0.0, 0.25, 0.05],
                        help='Target position (relative to arm_base)')
    parser.add_argument('--max-steps', type=int, default=200)
    parser.add_argument('--test-fk', action='store_true', help='Test FK computation')
    parser.add_argument('--test-serial', action='store_true', help='Test serial communication')
    parser.add_argument('--no-serial', action='store_true', help='Run without serial (simulation)')
    args = parser.parse_args()

    if args.test_fk:
        test_fk()
        return

    if args.test_serial:
        test_serial(args.port, args.num_joints)
        return

    # 加载模型
    controller = GraspController(args.model)

    # 连接串口
    arm_serial = ArmSerial(args.port, num_joints=args.num_joints)
    if not args.no_serial:
        if not arm_serial.connect():
            print("Serial connection failed, use --no-serial for simulation")
            return

    # 运行抓取
    obj_pos = np.array(args.obj_pos)
    target_pos = np.array(args.target_pos)

    try:
        success = run_grasp(
            controller, arm_serial,
            obj_pos, target_pos,
            max_steps=args.max_steps
        )
        print(f"\nResult: {'SUCCESS' if success else 'FAILED'}")
    finally:
        arm_serial.close()


if __name__ == '__main__':
    main()
