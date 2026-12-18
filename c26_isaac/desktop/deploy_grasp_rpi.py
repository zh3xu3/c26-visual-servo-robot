#!/usr/bin/env python3
"""C26 Sim2Real 抓取部署脚本 (树莓派)

OpenMV 视觉 + ONNX 推理 + SSC-32 串口控制

硬件:
  - /dev/ttyACM0: 机械臂控制器 (SSC-32)
  - /dev/ttyACM1: OpenMV 视觉相机

用法:
    # 标定模式 — 放置物体在已知位置，采集像素坐标
    python3 deploy_grasp_rpi.py --calibrate

    # 运行模式 — 本地颜色检测 (HSV)
    python3 deploy_grasp_rpi.py

    # 指定物体颜色 (HSV 范围)
    python3 deploy_grasp_rpi.py --hsv-low 0 100 100 --hsv-high 10 255 255

    # 远程检测模式 — 台式机 LocateAnything 视觉模型
    python3 deploy_grasp_rpi.py --remote 100.74.x.x:5555 --target "red cup"

    # 无视觉模式 (固定位置)
    python3 deploy_grasp_rpi.py --obj-pos 0.2 0.1 0.05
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
    OpenMV 持续发送 JPEG 流, 帧间以 0xAA + 长度分隔
    """

    def __init__(self, port='/dev/ttyACM1', baudrate=115200):
        self.ser = serial.Serial(port, baudrate, timeout=2)
        self._buf = b''
        # 清空缓冲区, 等待一帧完整数据
        time.sleep(0.5)
        self.ser.read(self.ser.in_waiting)
        # 预读一些数据到缓冲区
        time.sleep(0.2)
        self._buf = self.ser.read(self.ser.in_waiting)
        print(f"[CAM] OpenMV connected: {port}")

    def read_frame(self):
        """读取一帧 JPEG 图像

        Returns: numpy.ndarray (BGR) or None
        """
        # 补充缓冲区
        if self.ser.in_waiting:
            self._buf += self.ser.read(self.ser.in_waiting)

        # 在缓冲区中找帧: 0xAA + 4字节长度 + JPEG数据
        for _ in range(100):  # 最多尝试 100 次
            # 找 0xAA 标记
            idx = self._buf.find(b'\xaa')
            if idx == -1:
                # 没找到, 清空并重新读取
                self._buf = b''
                time.sleep(0.1)
                if self.ser.in_waiting:
                    self._buf = self.ser.read(self.ser.in_waiting)
                continue

            # 需要至少 5 字节 (marker + 4 byte length)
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

            # 解析长度
            length = struct.unpack('<I', self._buf[idx+1:idx+5])[0]

            # 合理性检查: 240x240 JPEG 约 5-15KB
            if length < 500 or length > 50000:
                # 不是有效帧头, 跳过这个 0xAA
                self._buf = self._buf[idx+1:]
                continue

            # 等待完整帧数据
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

            # 提取 JPEG 数据
            jpeg_data = self._buf[idx+5:frame_end]
            # 移除已处理的数据 (保留帧尾之后的数据)
            self._buf = self._buf[frame_end:]

            # 解码 JPEG
            np_arr = np.frombuffer(jpeg_data, np.uint8)
            frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if frame is not None:
                return frame

            # 解码失败, 继续找下一帧

        return None

    def close(self):
        self.ser.close()


# ============ 台式机远程检测 ============

class RemoteDetector:
    """TCP 客户端，连接台式机 LocateAnything 服务器

    协议: 4字节 big-endian 长度 + JSON
    请求: {target, image_base64}
    响应: {found, bbox, center, confidence}
    """

    def __init__(self, server_addr: str, target: str):
        if ':' in server_addr:
            host, port = server_addr.rsplit(':', 1)
            self.host = host
            self.port = int(port)
        else:
            self.host = server_addr
            self.port = 5555
        self.target = target
        self._sock = None

    def connect(self):
        try:
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self._sock.settimeout(10.0)
            self._sock.connect((self.host, self.port))
            print(f"[REMOTE] Connected to {self.host}:{self.port}")
            return True
        except Exception as e:
            print(f"[REMOTE] Connection failed: {e}")
            self._sock = None
            return False

    def detect(self, frame_bgr: np.ndarray):
        """发送帧到台式机检测，返回 (cx, cy, area) 或 None

        接口兼容 ColorDetector.detect()
        """
        if self._sock is None:
            if not self.connect():
                return None

        try:
            _, jpeg_buf = cv2.imencode('.jpg', frame_bgr,
                                       [cv2.IMWRITE_JPEG_QUALITY, 80])
            img_b64 = base64.b64encode(jpeg_buf.tobytes()).decode('ascii')

            req = {"target": self.target, "image_base64": img_b64}
            data = json.dumps(req).encode('utf-8')
            self._sock.sendall(struct.pack('>I', len(data)) + data)

            len_bytes = self._recv_exact(4)
            length = struct.unpack('>I', len_bytes)[0]
            resp_bytes = self._recv_exact(length)
            result = json.loads(resp_bytes.decode('utf-8'))

            if not result.get("found"):
                return None

            center = result["center"]  # [cx, cy] 归一化 [0,1]
            h, w = frame_bgr.shape[:2]
            cx = int(center[0] * w)
            cy = int(center[1] * h)

            bbox = result.get("bbox")
            area = 0
            if bbox:
                bw = (bbox[2] - bbox[0]) * w
                bh = (bbox[3] - bbox[1]) * h
                area = bw * bh

            return (cx, cy, area)

        except (ConnectionError, socket.timeout, OSError) as e:
            print(f"[REMOTE] Error: {e}")
            self._sock = None
            return None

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


# ============ 颜色检测 ============

class ColorDetector:
    """基于 HSV 颜色的物体检测"""

    def __init__(self, hsv_low, hsv_high, min_area=200):
        self.hsv_low = np.array(hsv_low)
        self.hsv_high = np.array(hsv_high)
        self.min_area = min_area

    def detect(self, frame):
        """检测物体

        Returns: (cx, cy, area) or None
        """
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.hsv_low, self.hsv_high)

        # 形态学操作去噪
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            return None

        # 找最大轮廓
        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)

        if area < self.min_area:
            return None

        M = cv2.moments(largest)
        if M['m00'] == 0:
            return None

        cx = int(M['m10'] / M['m00'])
        cy = int(M['m01'] / M['m00'])

        return (cx, cy, area)


# ============ 坐标标定 ============

class PixelToArmCalibration:
    """像素坐标 → arm_base 坐标 (单应性变换)

    标定方法:
    1. 在工作台上放 4+ 个已知位置的标定点
    2. 用 --calibrate 模式点击像素位置
    3. 自动生成变换矩阵
    """

    def __init__(self, calib_file=None):
        self.H = None  # 3x3 单应性矩阵
        self.arm_points = []  # arm_base 坐标
        self.pixel_points = []  # 像素坐标

        if calib_file:
            self.load(calib_file)

    def add_point(self, pixel_xy, arm_xy):
        """添加标定点"""
        self.pixel_points.append(pixel_xy)
        self.arm_points.append(arm_xy)

    def compute(self):
        """计算单应性矩阵 (至少 4 个点)"""
        if len(self.pixel_points) < 4:
            print(f"[CAL] 需要至少 4 个点, 当前 {len(self.pixel_points)} 个")
            return False

        src = np.array(self.pixel_points, dtype=np.float32)
        dst = np.array(self.arm_points, dtype=np.float32)

        self.H, _ = cv2.findHomography(src, dst)
        print(f"[CAL] 单应性矩阵已计算 ({len(self.pixel_points)} 个点)")
        return True

    def pixel_to_arm(self, pixel_xy):
        """像素坐标 → arm_base 坐标

        Returns: numpy array (3,) [x, y, 0.05] (z 固定为桌面高度)
        """
        if self.H is None:
            return None

        pt = np.array([[[pixel_xy[0], pixel_xy[1]]]], dtype=np.float32)
        result = cv2.perspectiveTransform(pt, self.H)
        x, y = result[0][0]

        return np.array([x, y, 0.05], dtype=np.float32)

    def save(self, calib_file):
        """保存标定数据"""
        data = {
            'H': self.H.tolist() if self.H is not None else None,
            'pixel_points': self.pixel_points,
            'arm_points': self.arm_points,
        }
        np.savez(calib_file, **data)
        print(f"[CAL] 标定已保存: {calib_file}")

    def load(self, calib_file):
        """加载标定数据"""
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

        if axis == 0:  # Z rotation
            cos_t, sin_t = np.cos(theta), np.sin(theta)
            R_joint = np.array([
                [cos_t, -sin_t, 0],
                [sin_t,  cos_t, 0],
                [0,      0,     1]
            ])
        else:  # Y rotation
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
        """value: [-1, 1], -1=开, +1=关"""
        if self.ser is None:
            return
        pwm = int(2000 - (value + 1) * 500)
        pwm = max(self.PWM_MIN, min(self.PWM_MAX, pwm))
        cmd = f"#{self.num_joints:03d}P{pwm:04d}T{time_ms:04d}!".encode()
        self._send_raw(cmd)

    def home(self, time_ms=1000):
        self.send_joints(np.zeros(self.num_joints), time_ms)
        time.sleep(time_ms / 1000 + 0.2)

    def stop(self):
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
    """交互式标定

    步骤:
    1. 在工作台上放 4+ 个标定点 (如硬币)
    2. 记录每个点在 arm_base 坐标系中的位置
    3. 逐个点击像素位置
    """
    calib = PixelToArmCalibration()

    print("\n" + "=" * 50)
    print("坐标标定模式")
    print("=" * 50)
    print("在工作台上放 4+ 个标记物 (如硬币)")
    print("记录每个标记物在 arm_base 坐标系中的 (x, y) 位置")
    print("然后在图像中点击对应的像素位置")
    print("按 'q' 结束标定\n")

    frame = camera.read_frame()
    if frame is None:
        print("[ERROR] 无法读取相机帧")
        return None

    # 点击回调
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

        # 绘制已标定点
        for i, (px, arm) in enumerate(zip(calib.pixel_points, calib.arm_points)):
            cv2.circle(frame, (int(px[0]), int(px[1])), 8, (0, 255, 0), 2)
            cv2.putText(frame, f"P{i}: ({arm[0]:.2f},{arm[1]:.2f})",
                        (int(px[0]) + 10, int(px[1]) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

        cv2.putText(frame, f"Points: {len(calib.pixel_points)} | "
                           f"Click point {point_idx}, then enter arm coords",
                    (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        cv2.imshow('Calibration', frame)
        key = cv2.waitKey(30) & 0xFF

        if key == ord('q'):
            break

        if click_pos[0] is not None:
            px = click_pos[0]
            click_pos[0] = None

            # 获取 arm 坐标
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


# ============ 主抓取循环 ============

def run_grasp(controller, arm, camera, detector, calib,
              target_pos=None, max_steps=200, dt=0.05,
              no_vision=False, fixed_obj_pos=None):
    """运行抓取任务

    Args:
        controller: GraspController
        arm: ArmSerial
        camera: OpenMVCamera or None
        detector: ColorDetector or None
        calib: PixelToArmCalibration or None
        target_pos: numpy (3,), 目标位置
        max_steps: 最大步数
        dt: 控制周期
        no_vision: 不使用视觉 (用固定位置)
        fixed_obj_pos: 固定物体位置 (no_vision 模式)
    """
    print("\n" + "=" * 50)
    print("C26 Sim2Real 抓取")
    print("=" * 50)

    # 初始化
    joint_angles = np.random.uniform(-0.5, 0.5, 6)
    gripper_state = -1.0
    prev_action = np.zeros(7)
    obj_gripped = False

    arm.send_joints(joint_angles)
    arm.send_gripper(gripper_state)
    time.sleep(0.5)

    for step in range(max_steps):
        # 获取物体位置
        if no_vision:
            obj_pos = fixed_obj_pos
        else:
            frame = camera.read_frame()
            if frame is None:
                time.sleep(dt)
                continue

            det = detector.detect(frame)
            if det is None:
                # 未检测到物体，保持当前动作
                time.sleep(dt)
                continue

            cx, cy, area = det
            obj_pos = calib.pixel_to_arm((cx, cy))
            if obj_pos is None:
                time.sleep(dt)
                continue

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
        arm.send_joints(joint_angles)
        arm.send_gripper(gripper_state)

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


# ============ 主函数 ============

def main():
    parser = argparse.ArgumentParser(description='C26 Sim2Real Grasp')
    parser.add_argument('--model', default='grasp_actor.onnx')
    parser.add_argument('--arm-port', default='/dev/ttyACM0')
    parser.add_argument('--cam-port', default='/dev/ttyACM1')
    parser.add_argument('--calib', default='grasp_calibration.npz',
                        help='标定文件路径')
    parser.add_argument('--calibrate', action='store_true',
                        help='进入标定模式')
    parser.add_argument('--obj-pos', type=float, nargs=3, default=None,
                        help='固定物体位置 (无视觉模式)')
    parser.add_argument('--target-pos', type=float, nargs=3,
                        default=[0.0, 0.25, 0.05])
    parser.add_argument('--hsv-low', type=int, nargs=3, default=[0, 100, 100],
                        help='HSV 下限 (H S V)')
    parser.add_argument('--hsv-high', type=int, nargs=3, default=[10, 255, 255],
                        help='HSV 上限 (H S V)')
    parser.add_argument('--min-area', type=int, default=200,
                        help='最小轮廓面积')
    parser.add_argument('--max-steps', type=int, default=200)
    parser.add_argument('--num-joints', type=int, default=6)
    parser.add_argument('--test-fk', action='store_true')
    parser.add_argument('--test-serial', action='store_true')
    parser.add_argument('--test-cam', action='store_true')
    parser.add_argument('--remote', default=None,
                        help='台式机 LocateAnything 服务器 (host:port)')
    parser.add_argument('--target', default='red cup',
                        help='远程检测目标描述 (自然语言, 配合 --remote)')
    args = parser.parse_args()

    # 测试模式
    if args.test_fk:
        joints = np.zeros(6)
        ee = compute_fk(joints)
        print(f"FK zeros: EE={ee}, expected=(0, 0, -0.46)")
        return

    if args.test_serial:
        arm = ArmSerial(args.arm_port, num_joints=args.num_joints)
        if arm.connect():
            arm.home()
            arm.close()
        return

    if args.test_cam:
        cam = OpenMVCamera(args.cam_port)
        for i in range(10):
            frame = cam.read_frame()
            if frame is not None:
                print(f"Frame {i}: {frame.shape}")
                cv2.imwrite(f'/tmp/cam_test_{i}.jpg', frame)
            else:
                print(f"Frame {i}: None")
            time.sleep(0.5)
        cam.close()
        return

    # 标定模式
    if args.calibrate:
        cam = OpenMVCamera(args.cam_port)
        run_calibration(cam)
        cam.close()
        return

    # 判断模式: 无视觉 / 远程检测 / 本地颜色检测
    no_vision = args.obj_pos is not None
    use_remote = args.remote is not None

    if no_vision:
        print("[MODE] 无视觉模式 (固定位置)")
        camera = None
        detector = None
        calib = None
        fixed_obj_pos = np.array(args.obj_pos)
    elif use_remote:
        print(f"[MODE] 远程检测模式 → {args.remote}, target='{args.target}'")
        calib = PixelToArmCalibration()
        try:
            calib.load(args.calib)
        except FileNotFoundError:
            print(f"[ERROR] 标定文件不存在: {args.calib}")
            print("请先运行 --calibrate 进行标定")
            return

        camera = OpenMVCamera(args.cam_port)
        detector = RemoteDetector(args.remote, args.target)
        if not detector.connect():
            print("[ERROR] 无法连接台式机服务器")
            return
        fixed_obj_pos = None
    else:
        # 加载标定
        calib = PixelToArmCalibration()
        try:
            calib.load(args.calib)
        except FileNotFoundError:
            print(f"[ERROR] 标定文件不存在: {args.calib}")
            print("请先运行 --calibrate 进行标定")
            return

        camera = OpenMVCamera(args.cam_port)
        detector = ColorDetector(args.hsv_low, args.hsv_high, args.min_area)
        fixed_obj_pos = None

    # 加载模型
    controller = GraspController(args.model)

    # 连接机械臂
    arm = ArmSerial(args.arm_port, num_joints=args.num_joints)
    if not arm.connect():
        print("[ERROR] 机械臂连接失败")
        return

    target_pos = np.array(args.target_pos)

    try:
        success = run_grasp(
            controller, arm, camera, detector, calib,
            target_pos=target_pos,
            max_steps=args.max_steps,
            no_vision=no_vision,
            fixed_obj_pos=fixed_obj_pos,
        )
        print(f"\nResult: {'SUCCESS' if success else 'FAILED'}")
    finally:
        arm.close()
        if camera:
            camera.close()


if __name__ == '__main__':
    main()
