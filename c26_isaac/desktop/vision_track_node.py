#!/usr/bin/env python3
"""C26 Vision Track Node — 树莓派桥接脚本

OpenMV 摄像头 → 台式机 LocateAnything 检测 → 坐标标定 → 抓取控制

硬件:
  - /dev/ttyACM1: OpenMV 视觉相机 (USB VCP)
  - /dev/ttyACM0: 机械臂控制器 (SSC-32)

用法:
    # 标定模式（首次使用）
    python3 vision_track_node.py --calibrate

    # 运行模式
    python3 vision_track_node.py --server 100.74.x.x:5555 --target "red cup"

    # 无视觉模式（调试用）
    python3 vision_track_node.py --obj-pos 0.2 0.1 0.05
"""
import argparse
import base64
import io
import json
import socket
import struct
import sys
import time

import cv2
import numpy as np
import onnxruntime as ort
import serial


# ============ OpenMV 相机 ============

class OpenMVCamera:
    """通过 USB VCP 读取 OpenMV 帧

    协议: [0xAA][4字节长度 little-endian][JPEG数据]
    """

    def __init__(self, port='/dev/ttyACM1', baudrate=115200):
        self.ser = serial.Serial(port, baudrate, timeout=2)
        self._buf = b''
        time.sleep(0.5)
        self.ser.read(self.ser.in_waiting)
        time.sleep(0.2)
        self._buf = self.ser.read(self.ser.in_waiting)
        print(f"[CAM] OpenMV connected: {port}")

    def read_frame(self):
        """读取一帧 JPEG → numpy BGR"""
        if self.ser.in_waiting:
            self._buf += self.ser.read(self.ser.in_waiting)

        for _ in range(100):
            idx = self._buf.find(b'\xaa')
            if idx == -1:
                self._buf = b''
                time.sleep(0.1)
                if self.ser.in_waiting:
                    self._buf = self.ser.read(self.ser.in_waiting)
                continue

            while len(self._buf) < idx + 5:
                if self.ser.in_waiting:
                    self._buf += self.ser.read(self.ser.in_waiting)
                else:
                    time.sleep(0.02)
                    if self.ser.in_waiting:
                        self._buf += self.ser.read(self.ser.in_waiting)
                    else:
                        break

            if len(self._buf) < idx + 5:
                self._buf = self._buf[idx+1:]
                continue

            length = struct.unpack('<I', self._buf[idx+1:idx+5])[0]
            if length < 500 or length > 50000:
                self._buf = self._buf[idx+1:]
                continue

            frame_end = idx + 5 + length
            while len(self._buf) < frame_end:
                need = frame_end - len(self._buf)
                chunk = self.ser.read(need)
                if chunk:
                    self._buf += chunk
                else:
                    time.sleep(0.02)
                    chunk = self.ser.read(self.ser.in_waiting)
                    if chunk:
                        self._buf += chunk
                    else:
                        break

            if len(self._buf) < frame_end:
                self._buf = self._buf[idx+1:]
                continue

            jpeg_data = self._buf[idx+5:frame_end]
            self._buf = self._buf[frame_end:]

            np_arr = np.frombuffer(jpeg_data, np.uint8)
            frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if frame is None:
                continue

            # BGR → RGB for PIL/LocateAnything
            return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        return None

    def close(self):
        self.ser.close()


# ============ 台式机检测客户端 ============

class DetectionClient:
    """TCP 客户端，连接台式机 LocateAnything 服务器

    协议: 4字节 big-endian 长度 + JSON
    请求: {target, image_base64}
    响应: {found, bbox, center, confidence, label}
    """

    def __init__(self, server_addr: str):
        if ':' in server_addr:
            host, port = server_addr.rsplit(':', 1)
            self.host = host
            self.port = int(port)
        else:
            self.host = server_addr
            self.port = 5555
        self._sock = None

    def connect(self):
        try:
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self._sock.settimeout(10.0)
            self._sock.connect((self.host, self.port))
            print(f"[DETECT] Connected to {self.host}:{self.port}")
            return True
        except Exception as e:
            print(f"[DETECT] Connection failed: {e}")
            self._sock = None
            return False

    def detect(self, image_rgb: np.ndarray, target: str) -> dict:
        """发送图像到台式机检测

        Args:
            image_rgb: numpy array (H, W, 3) RGB
            target: 自然语言目标描述

        Returns:
            dict with keys: found, bbox, center, confidence
        """
        if self._sock is None:
            if not self.connect():
                return {"found": False, "error": "Not connected"}

        try:
            # numpy → JPEG → base64
            img_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
            _, jpeg_buf = cv2.imencode('.jpg', img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
            img_b64 = base64.b64encode(jpeg_buf.tobytes()).decode('ascii')

            # 发送请求
            req = {"target": target, "image_base64": img_b64}
            data = json.dumps(req).encode('utf-8')
            self._sock.sendall(struct.pack('>I', len(data)) + data)

            # 接收响应
            len_bytes = self._recv_exact(4)
            length = struct.unpack('>I', len_bytes)[0]
            resp_bytes = self._recv_exact(length)
            return json.loads(resp_bytes.decode('utf-8'))

        except (ConnectionError, socket.timeout, OSError) as e:
            print(f"[DETECT] Error: {e}")
            self._sock = None
            return {"found": False, "error": str(e)}

    def _recv_exact(self, n: int) -> bytes:
        data = b""
        while len(data) < n:
            chunk = self._sock.recv(n - len(data))
            if not chunk:
                raise ConnectionError("Socket closed")
            data += chunk
        return data

    def close(self):
        if self._sock:
            self._sock.close()
            self._sock = None


# ============ 坐标标定 ============

class PixelToArmCalibration:
    """像素坐标 → arm_base 坐标 (单应性变换)"""

    def __init__(self, calib_file=None):
        self.H = None
        self.arm_points = []
        self.pixel_points = []
        if calib_file:
            self.load(calib_file)

    def add_point(self, pixel_xy, arm_xy):
        self.pixel_points.append(pixel_xy)
        self.arm_points.append(arm_xy)

    def compute(self):
        if len(self.pixel_points) < 4:
            print(f"[CAL] 需要至少 4 个点, 当前 {len(self.pixel_points)} 个")
            return False
        src = np.array(self.pixel_points, dtype=np.float32)
        dst = np.array(self.arm_points, dtype=np.float32)
        self.H, _ = cv2.findHomography(src, dst)
        print(f"[CAL] 单应性矩阵已计算 ({len(self.pixel_points)} 个点)")
        return True

    def pixel_to_arm(self, pixel_xy):
        if self.H is None:
            return None
        pt = np.array([[[pixel_xy[0], pixel_xy[1]]]], dtype=np.float32)
        result = cv2.perspectiveTransform(pt, self.H)
        x, y = result[0][0]
        return np.array([x, y, 0.05], dtype=np.float32)

    def save(self, calib_file):
        data = {
            'H': self.H.tolist() if self.H is not None else None,
            'pixel_points': self.pixel_points,
            'arm_points': self.arm_points,
        }
        np.savez(calib_file, **data)
        print(f"[CAL] 标定已保存: {calib_file}")

    def load(self, calib_file):
        data = np.load(calib_file, allow_pickle=True)
        self.H = np.array(data['H']) if data['H'] is not None else None
        self.pixel_points = data['pixel_points'].tolist()
        self.arm_points = data['arm_points'].tolist()
        print(f"[CAL] 标定已加载: {calib_file} ({len(self.pixel_points)} 个点)")


# ============ FK 计算 ============

def compute_fk(joint_angles):
    """计算末端执行器位置 (相对于 arm_base)"""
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

        if axis == 0:
            cos_t, sin_t = np.cos(theta), np.sin(theta)
            R_joint = np.array([
                [cos_t, -sin_t, 0],
                [sin_t,  cos_t, 0],
                [0,      0,     1]
            ])
        else:
            cos_t, sin_t = np.cos(theta), np.sin(theta)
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
        try:
            self.ser = serial.Serial(self.port, self.baudrate, timeout=0.5)
            self._send_raw(b"$DJR!")
            time.sleep(0.3)
            self.ser.read(self.ser.in_waiting)
            print(f"[ARM] Connected: {self.port}")
            return True
        except Exception as e:
            print(f"[ARM] Connection failed: {e}")
            return False

    def _send_raw(self, data):
        if self.ser:
            self.ser.write(data)
            self.ser.flush()

    def send_joints(self, joint_angles, time_ms=100):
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

    def send_gripper(self, value, time_ms=200):
        if self.ser is None:
            return
        pwm = int(2000 - (value + 1) * 500)
        pwm = max(self.PWM_MIN, min(self.PWM_MAX, pwm))
        cmd = f"#{self.num_joints:03d}P{pwm:04d}T{time_ms:04d}!".encode()
        self._send_raw(cmd)

    def home(self, time_ms=1000):
        self.send_joints(np.zeros(self.num_joints), time_ms)
        time.sleep(time_ms / 1000 + 0.2)

    def close(self):
        if self.ser:
            self._send_raw(b"$DJR!")
            self.ser.close()


# ============ 抓取控制器 ============

class GraspController:
    """ONNX 抓取模型推理"""

    def __init__(self, model_path):
        self.session = ort.InferenceSession(model_path)
        self.input_name = self.session.get_inputs()[0].name
        print(f"[GRASP] Model loaded: {model_path}")

    def predict(self, obs):
        obs_batch = obs.reshape(1, -1).astype(np.float32)
        result = self.session.run(None, {self.input_name: obs_batch})
        return result[0][0]


def build_grasp_obs(joint_angles, gripper_state, obj_pos, target_pos,
                    obj_gripped, prev_action):
    """构建抓取观测 (24D)"""
    n = len(joint_angles)
    ee_pos = compute_fk(joint_angles)

    obs = np.zeros(24, dtype=np.float32)
    obs[0:n] = joint_angles
    obs[6] = gripper_state
    obs[7:10] = ee_pos
    obs[10:13] = obj_pos
    obs[13:16] = target_pos
    obs[16] = 1.0 if obj_gripped else 0.0
    obs[17:24] = prev_action

    return obs


# ============ 标定模式 ============

def run_calibration(camera):
    """交互式标定：点击像素位置，输入 arm 坐标"""
    calib = PixelToArmCalibration()

    print("\n" + "=" * 50)
    print("坐标标定模式")
    print("=" * 50)
    print("在工作台上放 4+ 个标记物")
    print("记录每个标记物在 arm_base 坐标系中的 (x, y)")
    print("然后在图像中点击对应的像素位置")
    print("按 'q' 结束标定\n")

    click_pos = [None]

    def mouse_callback(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            click_pos[0] = (x, y)

    cv2.namedWindow('Calibration')
    cv2.setMouseCallback('Calibration', mouse_callback)

    point_idx = 0
    while True:
        frame = camera.read_frame()
        if frame is None:
            continue

        # RGB → BGR for OpenCV display
        display = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

        for i, (px, arm) in enumerate(zip(calib.pixel_points, calib.arm_points)):
            cv2.circle(display, (int(px[0]), int(px[1])), 8, (0, 255, 0), 2)
            cv2.putText(display, f"P{i}: ({arm[0]:.2f},{arm[1]:.2f})",
                        (int(px[0]) + 10, int(px[1]) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

        cv2.putText(display, f"Points: {len(calib.pixel_points)} | "
                             f"Click point {point_idx}",
                    (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        cv2.imshow('Calibration', display)
        key = cv2.waitKey(30) & 0xFF

        if key == ord('q'):
            break

        if click_pos[0] is not None:
            px = click_pos[0]
            click_pos[0] = None

            print(f"\n点击像素: ({px[0]}, {px[1]})")
            try:
                arm_input = input("输入 arm_base 坐标 (x y): ").strip()
                x, y = map(float, arm_input.split())
                calib.add_point(px, (x, y))
                point_idx += 1
                print(f"已添加点 {point_idx - 1}: pixel={px}, arm=({x:.3f}, {y:.3f})")
            except (ValueError, EOFError):
                print("输入无效, 跳过")

    cv2.destroyAllWindows()

    if calib.compute():
        calib.save('grasp_calibration.npz')
        return calib
    return None


# ============ 主跟踪抓取循环 ============

def run_vision_grasp(detector_client, controller, arm, camera, calib,
                     target, target_pos, max_steps=200, dt=0.05):
    """视觉跟踪 + 抓取主循环

    Args:
        detector_client: DetectionClient (台式机检测)
        controller: GraspController (ONNX 推理)
        arm: ArmSerial (机械臂控制)
        camera: OpenMVCamera
        calib: PixelToArmCalibration
        target: 自然语言目标描述
        target_pos: numpy (3,) 搬运目标位置
    """
    print("\n" + "=" * 50)
    print("C26 Vision Track + Grasp")
    print(f"  Target: '{target}'")
    print(f"  Destination: {target_pos}")
    print("=" * 50)

    joint_angles = np.random.uniform(-0.5, 0.5, 6)
    gripper_state = -1.0
    prev_action = np.zeros(7)
    obj_gripped = False

    arm.send_joints(joint_angles)
    arm.send_gripper(gripper_state)
    time.sleep(0.5)

    for step in range(max_steps):
        # 1. 读 OpenMV 帧
        frame = camera.read_frame()
        if frame is None:
            time.sleep(dt)
            continue

        # 2. 发送到台式机检测
        det = detector_client.detect(frame, target)
        if not det.get("found"):
            if step % 20 == 0:
                print(f"  Step {step}: target '{target}' not found")
            time.sleep(dt)
            continue

        # 3. 像素坐标 → arm_base 坐标
        center = det["center"]  # [cx, cy] 归一化 [0,1]
        h, w = frame.shape[:2]
        pixel_xy = (center[0] * w, center[1] * h)
        obj_pos = calib.pixel_to_arm(pixel_xy)

        if obj_pos is None:
            time.sleep(dt)
            continue

        # 4. 构建观测 + 推理
        obs = build_grasp_obs(
            joint_angles, gripper_state,
            obj_pos, target_pos,
            obj_gripped, prev_action
        )

        action = controller.predict(obs)
        action = np.clip(action, -1.0, 1.0)

        # 5. 更新关节
        joint_delta = action[:6] * 0.1
        joint_angles = np.clip(joint_angles + joint_delta, -2.356, 2.356)

        # 6. 更新夹爪
        gripper_state = np.clip(gripper_state + action[6] * 0.2, -1.0, 1.0)

        # 7. 发送指令
        arm.send_joints(joint_angles)
        arm.send_gripper(gripper_state)

        # 8. 状态判断
        ee_pos = compute_fk(joint_angles)
        dist_to_obj = np.linalg.norm(ee_pos - obj_pos)

        if not obj_gripped and gripper_state > 0.5 and dist_to_obj < 0.08:
            obj_gripped = True
            print(f"  [GRASP] Object gripped at step {step}!")

        if obj_gripped:
            obj_pos_gripped = ee_pos + np.array([0, 0, -0.03])
            dist_to_target = np.linalg.norm(obj_pos_gripped - target_pos)
            if dist_to_target < 0.05:
                print(f"  [GRASP] Object delivered at step {step}!")
                return True

        # 日志
        if step % 20 == 0:
            print(f"  Step {step}: EE={ee_pos.round(3)}, "
                  f"obj={obj_pos.round(3)}, dist={dist_to_obj:.3f}, "
                  f"grip={gripper_state:.2f}")

        prev_action = action
        time.sleep(dt)

    print(f"[GRASP] Timeout after {max_steps} steps")
    return False


# ============ 主函数 ============

def main():
    parser = argparse.ArgumentParser(description='C26 Vision Track Node')
    parser.add_argument('--server', default=None,
                        help='台式机 LocateAnything 服务器 (host:port)')
    parser.add_argument('--target', default='red cup',
                        help='目标描述 (自然语言)')
    parser.add_argument('--model', default='grasp_actor.onnx',
                        help='抓取 ONNX 模型路径')
    parser.add_argument('--cam-port', default='/dev/ttyACM1',
                        help='OpenMV 串口')
    parser.add_argument('--arm-port', default='/dev/ttyACM0',
                        help='机械臂串口')
    parser.add_argument('--calib', default='grasp_calibration.npz',
                        help='标定文件路径')
    parser.add_argument('--target-pos', type=float, nargs=3,
                        default=[0.0, 0.25, 0.05],
                        help='搬运目标位置 (x y z)')
    parser.add_argument('--obj-pos', type=float, nargs=3, default=None,
                        help='固定物体位置 (无视觉模式)')
    parser.add_argument('--max-steps', type=int, default=200)
    parser.add_argument('--num-joints', type=int, default=6)
    parser.add_argument('--calibrate', action='store_true',
                        help='进入标定模式')
    args = parser.parse_args()

    # 标定模式
    if args.calibrate:
        cam = OpenMVCamera(args.cam_port)
        run_calibration(cam)
        cam.close()
        return

    # 无视觉模式
    no_vision = args.obj_pos is not None

    if no_vision:
        print("[MODE] 无视觉模式 (固定位置)")
        camera = None
        detector_client = None
        calib = None
        fixed_obj_pos = np.array(args.obj_pos)
    else:
        # 需要服务器地址
        if not args.server:
            print("[ERROR] 需要指定 --server HOST:PORT (台式机 LocateAnything 服务器)")
            print("        或使用 --obj-pos 进入无视觉模式")
            sys.exit(1)

        # 加载标定
        calib = PixelToArmCalibration()
        try:
            calib.load(args.calib)
        except FileNotFoundError:
            print(f"[ERROR] 标定文件不存在: {args.calib}")
            print("请先运行 --calibrate 进行标定")
            sys.exit(1)

        camera = OpenMVCamera(args.cam_port)
        detector_client = DetectionClient(args.server)
        if not detector_client.connect():
            print("[ERROR] 无法连接台式机服务器")
            sys.exit(1)
        fixed_obj_pos = None

    # 加载抓取模型
    controller = GraspController(args.model)

    # 连接机械臂
    arm = ArmSerial(args.arm_port, num_joints=args.num_joints)
    if not arm.connect():
        print("[ERROR] 机械臂连接失败")
        sys.exit(1)

    target_pos = np.array(args.target_pos)

    try:
        if no_vision:
            # 无视觉模式：直接用固定位置
            obs = build_grasp_obs(
                np.zeros(6), -1.0,
                fixed_obj_pos, target_pos,
                False, np.zeros(7)
            )
            # 简单循环
            joint_angles = np.random.uniform(-0.5, 0.5, 6)
            gripper_state = -1.0
            prev_action = np.zeros(7)
            obj_gripped = False

            arm.send_joints(joint_angles)
            arm.send_gripper(gripper_state)
            time.sleep(0.5)

            for step in range(args.max_steps):
                obs = build_grasp_obs(
                    joint_angles, gripper_state,
                    fixed_obj_pos, target_pos,
                    obj_gripped, prev_action
                )
                action = controller.predict(obs)
                action = np.clip(action, -1.0, 1.0)

                joint_delta = action[:6] * 0.1
                joint_angles = np.clip(joint_angles + joint_delta, -2.356, 2.356)
                gripper_state = np.clip(gripper_state + action[6] * 0.2, -1.0, 1.0)

                arm.send_joints(joint_angles)
                arm.send_gripper(gripper_state)

                ee_pos = compute_fk(joint_angles)
                dist = np.linalg.norm(ee_pos - fixed_obj_pos)

                if step % 20 == 0:
                    print(f"  Step {step}: EE={ee_pos.round(3)}, dist={dist:.3f}")

                if not obj_gripped and gripper_state > 0.5 and dist < 0.08:
                    obj_gripped = True
                    print(f"  [GRASP] Gripped at step {step}!")

                if obj_gripped:
                    ee_pos = compute_fk(joint_angles)
                    d = np.linalg.norm(ee_pos + [0, 0, -0.03] - target_pos)
                    if d < 0.05:
                        print(f"  [GRASP] Delivered at step {step}!")
                        break

                prev_action = action
                time.sleep(0.05)
        else:
            success = run_vision_grasp(
                detector_client, controller, arm, camera, calib,
                target=args.target,
                target_pos=target_pos,
                max_steps=args.max_steps,
            )
            print(f"\nResult: {'SUCCESS' if success else 'FAILED'}")
    finally:
        arm.close()
        if camera:
            camera.close()
        if detector_client:
            detector_client.close()


if __name__ == '__main__':
    main()
