#!/usr/bin/env python3
"""C26 完整任务链路: 搜索 → 导航 → 视觉接近 → 抓取 → 返回放置

状态机:
  SEARCH    — OpenMV + LocateAnything 检测目标
  NAVIGATE  — 导航模型驱动到目标附近 (nav 70D → 3D cmd_vel)
  APPROACH  — 视觉伺服接近 (bbox 中心 + 大小)
  GRASP     — 抓取模型控制机械臂 (24D → 7D arm+gripper)
  RETURN    — 导航回放置区
  PLACE     — 松开夹爪放下物体

硬件链路:
  OpenMV(/dev/ttyACM1) → RPi → TCP → Desktop(LocateAnything-3B)
  RPi → /cmd_vel → cmd_vel_bridge → STM32 → 麦轮底盘
  RPi → /dev/ttyACM0(ArmSerial) → SSC-32 → 机械臂舵机

用法:
  # 完整任务 (默认搜索 "red cup")
  python3 c26_full_pipeline.py --server 100.74.x.x:5555 --target "red cup"

  # 指定放置位置
  python3 c26_full_pipeline.py --server 100.74.x.x:5555 --target "red cup" --dropoff 0.0 0.0

  # 跳过导航 (只做抓取测试)
  python3 c26_full_pipeline.py --skip-nav --obj-pos 0.2 0.1 0.05

  # 无视觉 (固定位置抓取)
  python3 c26_full_pipeline.py --skip-nav --no-vision --obj-pos 0.2 0.1 0.05
"""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from c26_isaac.control_link import open_link
import base64
import json
import math
import os
import socket
import struct
import sys
import threading
import time

import cv2
import numpy as np
import onnxruntime as ort
import serial

# 使用共享的 obs 定义（#1）— 支持本地运行和 RPi 部署
try:
    from c26_isaac.obs_definition import NAV_OBS_DIM, LIDAR_RAYS, build_nav_obs
except ImportError:
    from obs_definition import NAV_OBS_DIM, LIDAR_RAYS, build_nav_obs

# ============ 常量 ============

NUM_RAYS = 60
MAX_RANGE = 10.0
GRASP_OBS_DIM = 24
ARM_BASE_OFFSET = np.array([0.0, 0.0, 0.15])  # arm_base 相对 robot_center
APPROACH_DIST = 0.45  # 切换到 APPROACH 的距离 (m)
GRASP_DIST = 0.30     # 切换到 GRASP 的距离 (m)
GRIP_CLOSE_THRESH = 0.5
GRIP_OBJ_DIST = 0.08  # 判定抓到的 EE-物体距离 (m)
DELIVER_DIST = 0.05   # 判定送达的 EE-目标距离 (m)
DT = 0.05             # 控制周期 (20Hz)


# ============ OpenMV 相机 ============

class OpenMVCamera:
    """OpenMV camera reader - 使用 JPEG SOI/EOI 解析 + 后台线程"""

    def __init__(self, port='/dev/ttyACM1', baudrate=115200):
        self.port = port
        self.baud = baudrate
        self._buf = b""
        self._latest_frame = None
        self._lock = threading.Lock()
        self._running = True
        self._err_count = 0
        self._last_err_log = 0
        self._max_err_log = 3
        self._err_backoff = 0.05  # 解析失败退避 (s)
        self.ser = serial.Serial(port, baudrate, timeout=1.0)
        time.sleep(1.0)
        try:
            self.ser.reset_input_buffer()
        except Exception:
            pass
        print(f"[CAM] OpenMV connected: {port}")

        # 后台线程：持续读串口，防止缓冲区溢出
        self._reader_thread = threading.Thread(target=self._background_reader, daemon=True)
        self._reader_thread.start()

    def _background_reader(self):
        """后台持续读串口数据，并用 JPEG 标记解析帧"""
        while self._running:
            try:
                with self._lock:
                    if self.ser and self.ser.in_waiting:
                        chunk = self.ser.read(self.ser.in_waiting)
                        if chunk:
                            self._buf += chunk

                # 解析完整帧
                frame = self._parse_frame()
                if frame is not None:
                    self._latest_frame = frame
                    self._err_count = 0
                    self._err_backoff = 0.05
            except Exception as e:
                if self._running:
                    self._err_count += 1
                    now = time.time()
                    if self._err_count <= self._max_err_log or now - self._last_err_log > 30:
                        print(f"[CAM] Reader error: {e}")
                        self._last_err_log = now
                    with self._lock:
                        self.ser = None
                    # 串口失效后退避重试，避免空转刷屏
                    time.sleep(min(1.0, 0.05 * 2 ** min(self._err_count, 5)))
                    continue
            time.sleep(self._err_backoff)  # 10ms 轮询; 解析失败时指数退避

    def _parse_frame(self):
        """用 JPEG SOI/EOI 标记解析帧（#3: 整个解析在同一个锁内）"""
        with self._lock:
            buf = self._buf
            while len(buf) > 4:
                # 找 JPEG SOI (FF D8)
                soi = buf.find(b"\xff\xd8")
                if soi < 0:
                    break
                # 找 JPEG EOI (FF D9)
                eoi = buf.find(b"\xff\xd9", soi + 2)
                if eoi < 0:
                    break
                # 提取完整 JPEG
                jpeg_data = buf[soi:eoi + 2]
                np_arr = np.frombuffer(jpeg_data, np.uint8)
                frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
                # 移除已处理的数据
                consumed = eoi + 2
                self._buf = self._buf[consumed:]
                if frame is not None:
                    return frame
        return None

    def read_frame(self):
        """获取最新帧（非阻塞，后台持续更新）"""
        return self._latest_frame

    def close(self):
        self._running = False
        with self._lock:
            self.ser = None


# ============ 台式机检测客户端 ============

class DetectionClient:
    """TCP → Desktop LocateAnything-3B: {target, image_base64} → {found, bbox, center, confidence}"""

    def __init__(self, server_addr: str):
        if ':' in server_addr:
            host, port = server_addr.rsplit(':', 1)
            self.host = host
            self.port = int(port)
        else:
            self.host = server_addr
            self.port = 5555
        self._sock = None
        self._reconnect_delay = 1.0
        self._max_reconnect_delay = 30.0
        self._last_reconnect = 0.0

    def connect(self):
        now = time.time()
        if now - self._last_reconnect < self._reconnect_delay:
            return False
        try:
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self._sock.settimeout(10.0)
            self._sock.connect((self.host, self.port))
            print(f"[DETECT] Connected to {self.host}:{self.port}")
            self._reconnect_delay = 1.0
            return True
        except Exception as e:
            self._sock = None
            self._last_reconnect = now
            self._reconnect_delay = min(self._reconnect_delay * 2.0, self._max_reconnect_delay)
            print(f"[DETECT] Connection failed ({self._reconnect_delay:.0f}s 后重试): {e}")
            return False

    def detect(self, image_bgr: np.ndarray, target: str) -> dict:
        if self._sock is None:
            if not self.connect():
                return {"found": False, "error": "Not connected"}
        try:
            _, jpeg_buf = cv2.imencode('.jpg', image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
            img_b64 = base64.b64encode(jpeg_buf.tobytes()).decode('ascii')
            req = {"target": target, "image_base64": img_b64}
            data = json.dumps(req).encode('utf-8')
            self._sock.sendall(struct.pack('>I', len(data)) + data)

            len_bytes = self._recv_exact(4)
            length = struct.unpack('>I', len_bytes)[0]
            resp_bytes = self._recv_exact(length)
            return json.loads(resp_bytes.decode('utf-8'))
        except (ConnectionError, socket.timeout, OSError) as e:
            print(f"[DETECT] Error: {e}")
            self._sock = None
            self._last_reconnect = time.time()
            self._reconnect_delay = min(self._reconnect_delay * 2.0, self._max_reconnect_delay)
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


# ============ 像素→机械臂坐标标定 ============

class PixelToArmCalibration:
    """单应性变换: 像素坐标 → arm_base 坐标"""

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

        # 计算重投影误差
        errors = []
        for i in range(len(self.pixel_points)):
            predicted = self.pixel_to_arm(self.pixel_points[i])
            actual = np.array([self.arm_points[i][0], self.arm_points[i][1], 0.05])
            err = np.linalg.norm(predicted[:2] - actual[:2])
            errors.append(err)
        avg_err = np.mean(errors)
        max_err = np.max(errors)

        print(f"[CAL] 单应性矩阵已计算 ({len(self.pixel_points)} 个点)")
        print(f"[CAL] 重投影误差: 平均={avg_err*1000:.1f}mm, 最大={max_err*1000:.1f}mm")
        if max_err > 0.05:  # > 5cm
            print(f"[CAL] ⚠️ 最大误差较大 ({max_err*1000:.1f}mm), 建议重新标定")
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
        print(f"[CAL] 已保存: {calib_file}")

    def load(self, calib_file):
        data = np.load(calib_file, allow_pickle=True)
        self.H = np.array(data['H']) if data['H'] is not None else None
        self.pixel_points = data['pixel_points'].tolist()
        self.arm_points = data['arm_points'].tolist()
        print(f"[CAL] 已加载: {calib_file} ({len(self.pixel_points)} 个点)")

    def quick_calibrate(self, camera_height=0.40, fov_degrees=60):
        """无需标定点，用相机高度和 FOV 估算（适合桌面抓取场景）"""
        self._use_quick = True
        self._cam_h = camera_height
        self._half_fov = math.radians(fov_degrees / 2)
        print(f"[CAL] 快速标定: 相机高度={camera_height}m, FOV={fov_degrees}°")

    def pixel_to_arm(self, pixel_xy):
        if hasattr(self, '_use_quick') and self._use_quick:
            return self._pixel_to_arm_quick(pixel_xy)
        if self.H is None:
            return None
        pt = np.array([[[pixel_xy[0], pixel_xy[1]]]], dtype=np.float32)
        result = cv2.perspectiveTransform(pt, self.H)
        x, y = result[0][0]
        return np.array([x, y, 0.05], dtype=np.float32)

    def _pixel_to_arm_quick(self, pixel_xy, img_w=640, img_h=480):
        """快速估算: 像素 → arm_base 坐标"""
        cx_norm = pixel_xy[0] / img_w - 0.5  # [-0.5, 0.5]
        cy_norm = pixel_xy[1] / img_h - 0.5  # [-0.5, 0.5]
        arm_y = cx_norm * 2 * self._cam_h * math.tan(self._half_fov)
        arm_x = (0.5 - cy_norm) * self._cam_h * math.tan(self._half_fov) * 0.5
        return np.array([
            np.clip(arm_x, 0.05, 0.40),
            np.clip(arm_y, -0.25, 0.25),
            0.05
        ], dtype=np.float32)


# ============ FK 计算 ============

FK_OFFSETS = [
    (0, 0, 0),       # joint 1
    (0, 0, -0.08),   # joint 2
    (0, 0, -0.18),   # joint 3
    (0, 0, -0.13),   # joint 4
    (0, 0, -0.04),   # joint 5
    (0, 0, -0.03),   # joint 6
]
FK_AXES = [0, 1, 1, 1, 0, 1]  # 0=Z(yaw), 1=Y(pitch)


def compute_fk(joint_angles):
    """计算 EE 位置 (相对 arm_base)"""
    pos = np.zeros(3)
    R = np.eye(3)
    for i in range(len(joint_angles)):
        theta = joint_angles[i]
        axis = FK_AXES[i]
        offset = FK_OFFSETS[i]
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        if axis == 0:
            R_joint = np.array([[cos_t, -sin_t, 0], [sin_t, cos_t, 0], [0, 0, 1]])
        else:
            R_joint = np.array([[cos_t, 0, sin_t], [0, 1, 0], [-sin_t, 0, cos_t]])
        R = R @ R_joint
        pos = pos + R @ np.array(offset)
    return pos


# ============ 串口: 机械臂 ============

class ArmSerial:
    """Experimental angle adapter. Config and explicit arming are mandatory.

    joint_angles is a command target cache, not a measured joint position.
    """
    def __init__(self, port=None, baudrate=115200, num_joints=6, *,
                 servo_config=None, joint_channels=None, gripper_channel=None, link=None):
        self.port, self.baudrate = port, baudrate
        self.num_joints = num_joints
        self.joint_channels = joint_channels
        self.gripper_channel = gripper_channel
        self.servo_config = servo_config
        self.link = link
        self.ser = link.wire if link else None
        self.joint_angles = None

    def connect(self):
        if self.link is None:
            self.link = open_link(self.port,baud=self.baudrate,servo_config=self.servo_config)
            self.ser = self.link.wire
        return True

    def request_arm(self):
        return self.link.request_arm() if self.link else False

    def send_joints(self, joint_angles, time_ms=100):
        if self.link is None or self.joint_channels is None:
            raise ValueError('explicit installation and joint channel mapping required')
        if len(joint_angles)!=self.num_joints or len(self.joint_channels)!=self.num_joints:
            raise ValueError('joint mapping length mismatch')
        if len(set(self.joint_channels))!=self.num_joints:
            raise ValueError('duplicate joint channel')
        # Conversion remains a command convention, never an actual joint measurement.
        targets={ch:int(1500+float(a)*1000/math.pi)
                 for ch,a in zip(self.joint_channels,joint_angles)}
        if self.link.send_servos(targets,time_ms):
            self.joint_angles=np.array(joint_angles,copy=True)
            return True
        return False

    def send_gripper(self,value,time_ms=200):
        if self.link is None or self.gripper_channel is None:
            raise ValueError('explicit gripper channel required')
        if self.joint_channels is None or self.gripper_channel in self.joint_channels:
            raise ValueError('gripper must have an independent configured channel')
        if not math.isfinite(value) or not -1<=value<=1:
            raise ValueError('invalid gripper command')
        return self.link.send_servos({self.gripper_channel:int(1500-value*500)},time_ms)

    def get_joints(self):
        raise RuntimeError('measured joint feedback unavailable; command cache is not feedback')

    def set_joints(self,angles,time_ms=100):
        return self.send_joints(angles,time_ms)

    def home(self,time_ms=1000):
        return self.send_joints(np.zeros(self.num_joints),time_ms)

    def stop(self):
        if self.link: self.link.stop()

    def close(self):
        if self.link:
            self.link.close()
            self.link.wire.close()


# ============ 抓取控制器 ============

class GraspController:
    """ONNX 抓取模型"""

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
    """构建 24D 抓取观测"""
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


# ============ ROS2 线程 (可选) ============

class CmdVelSerial:
    """Signed m/s protocol; default missing geometry deliberately prevents motion."""
    def __init__(self, port=None, baud=115200, wheel_base=None, track_width=None,
                 max_speed=None, link=None):
        self.link = link or open_link(port, baud=baud, wheel_base=wheel_base,
                                     track_width=track_width,max_speed=max_speed)

    def request_arm(self):
        return self.link.request_arm()

    def send(self,vx,vy,omega):
        return self.link.submit_twist(vx,vy,omega)

    def close(self):
        self.link.close()
        self.link.wire.close()


class ROS2NavBridge:
    """ROS2 桥接: 订阅 /scan, 发布 /cmd_vel

    如果 ROS2 不可用, 降级为串口直连
    """

    def __init__(self, wheel_port=None):
        self.available = False
        self.node = None
        self._lidar = np.zeros(NUM_RAYS, dtype=np.float32)
        self._lidar_ready = False
        self._thread = None
        self._serial_bridge = None

        try:
            import rclpy
            from rclpy.node import Node
            from sensor_msgs.msg import LaserScan
            from geometry_msgs.msg import Twist

            rclpy.init()
            self._rclpy = rclpy
            self._Twist = Twist

            class _NavNode(Node):
                def __init__(self_bridge):
                    super().__init__('c26_pipeline_nav')
                    self_bridge.create_subscription(LaserScan, '/scan', self_bridge._scan_cb, 10)
                    self_bridge.cmd_pub = self_bridge.create_publisher(Twist, '/cmd_vel', 10)

                def _scan_cb(self_bridge, msg):
                    ranges = np.array(msg.ranges, dtype=np.float32)
                    ranges = np.nan_to_num(ranges, nan=MAX_RANGE, posinf=MAX_RANGE, neginf=0.0)
                    ranges = np.clip(ranges, 0.0, MAX_RANGE)
                    if len(ranges) != NUM_RAYS:
                        indices = np.linspace(0, len(ranges) - 1, NUM_RAYS, dtype=int)
                        ranges = ranges[indices]
                    # 保存原始距离 (m) — ONNX 内嵌归一化, 不可预归一化(否则双归一化)
                    self._lidar = ranges
                    self._lidar_ready = True

            self.node = _NavNode()
            self.available = True

            def _spin():
                try:
                    rclpy.spin(self.node)
                except Exception:
                    pass

            self._thread = threading.Thread(target=_spin, daemon=True)
            self._thread.start()
            print("[ROS2] 桥接已启动 (/scan → /cmd_vel)")

        except Exception as e:
            print(f"[ROS2] 不可用 ({e}), 降级为串口直连")

        if not self.available and wheel_port:
            self._serial_bridge = CmdVelSerial(wheel_port)

        if not self.available and not wheel_port:
            print("[CAR] 未指定轮组串口 (--wheel-port), 小车将无法移动")

    @property
    def lidar(self):
        return self._lidar

    @property
    def lidar_ready(self):
        return self._lidar_ready

    def publish_cmd_vel(self, vx, vy, omega):
        if self.available:
            try:
                cmd = self._Twist()
                cmd.linear.x = float(vx)
                cmd.linear.y = float(vy)
                cmd.angular.z = float(omega)
                self.node.cmd_pub.publish(cmd)
            except Exception:
                pass
        elif self._serial_bridge:
            self._serial_bridge.send(vx, vy, omega)

    def shutdown(self):
        if self._serial_bridge:
            self._serial_bridge.close()
            self._serial_bridge = None
        if self.available:
            self.publish_cmd_vel(0, 0, 0)
            try:
                self.node.destroy_node()
            except Exception:
                pass
            try:
                self._rclpy.shutdown()
            except Exception:
                pass


# ============ 状态机 ============

class State:
    IDLE = "IDLE"
    SEARCH = "SEARCH"
    NAVIGATE = "NAVIGATE"
    APPROACH = "APPROACH"
    GRASP = "GRASP"
    RETURN = "RETURN"
    PLACE = "PLACE"
    DONE = "DONE"
    FAILED = "FAILED"


class MissionController:
    """完整任务状态机"""

    def __init__(self, args):
        self.args = args
        self.state = State.IDLE
        self.step_count = 0

        # 导航模型
        self.nav_session = None
        if args.nav_model and os.path.exists(args.nav_model):
            self.nav_session = ort.InferenceSession(args.nav_model)
            print(f"[NAV] Model loaded: {args.nav_model}")

        # 抓取模型
        self.grasp_ctrl = GraspController(args.grasp_model)

        # 机械臂
        self.arm = ArmSerial(args.arm_port, num_joints=args.num_joints)

        # 相机
        self.camera = None
        if not args.no_vision:
            self.camera = OpenMVCamera(args.cam_port)

        # 检测客户端
        self.detector = None
        if args.server and not args.no_vision:
            self.detector = DetectionClient(args.server)

        # 标定
        self.calib = None
        if args.calib and os.path.exists(args.calib):
            self.calib = PixelToArmCalibration(args.calib)
        else:
            # 无标定文件，使用快速标定（相机参数估算）
            self.calib = PixelToArmCalibration()
            self.calib.quick_calibrate(camera_height=0.40, fov_degrees=60)

        # ROS2
        self.ros2 = ROS2NavBridge(wheel_port=self.args.wheel_port)

        # ROS2 指令订阅 (从其他节点接收指令)
        if self.ros2.available:
            try:
                from std_msgs.msg import String
                self.ros2.node.create_subscription(
                    String, '/c26/command', self._ros2_cmd_cb, 10)
                self.cmd_pub = self.ros2.node.create_publisher(
                    String, '/c26/status', 10)
                print("[ROS2] 指令话题: /c26/command, 状态: /c26/status")
            except Exception:
                self.cmd_pub = None
        else:
            self.cmd_pub = None

        # 机器人状态 (dead reckoning)
        self.robot_x = 0.0
        self.robot_y = 0.0
        self.robot_yaw = 0.0
        self.vx = 0.0
        self.vy = 0.0
        self.omega = 0.0

        # 目标
        self.target_name = args.target
        self.dropoff_pos = np.array(args.dropoff)  # 世界坐标 (x, y)

        # 搜索参数
        self.search_yaw = 0.0
        self.search_dir = 1.0

        # 接近参数
        self.approach_bbox_area_thresh = 0.15  # bbox 面积阈值 → 够近了

        # 抓取状态 (初始化为零位, 避免实测时突然乱动)
        self.joint_angles = np.zeros(6)
        self.gripper_state = -1.0
        self.prev_action = np.zeros(7)
        self.obj_gripped = False
        self.obj_pos_arm = None   # 物体在 arm_base 坐标系中的位置
        self.target_pos_arm = np.array([0.0, 0.25, 0.05])  # 搬运目标 (arm_base)

    def connect(self):
        """连接所有硬件"""
        if not self.arm.connect():
            print("[ERROR] 机械臂连接失败")
            return False
        if self.detector and not self.detector.connect():
            print("[WARN] 检测服务器连接失败, 将重试")
        return True

    def reset_state(self):
        """重置任务状态 (用于新指令)"""
        self.state = State.IDLE
        self.step_count = 0
        self.search_yaw = 0.0
        self.search_dir = 1.0
        self.joint_angles = np.zeros(6)  # 零位初始化, 安全
        self.gripper_state = -1.0
        self.prev_action = np.zeros(7)
        self.obj_gripped = False
        self.obj_pos_arm = None
        if hasattr(self, 'nav_target_x'):
            del self.nav_target_x
        self.ros2.publish_cmd_vel(0, 0, 0)

    def start_mission(self):
        """开始任务"""
        self.state = State.SEARCH
        self.step_count = 0
        self.arm.home()
        print(f"\n{'=' * 50}")
        print(f"任务开始: 搜索 '{self.target_name}'")
        print(f"放置位置: {self.dropoff_pos}")
        print(f"{'=' * 50}\n")
        self._publish_status("started")

    def _ros2_cmd_cb(self, msg):
        """ROS2 指令回调: 收到 /c26/command 消息"""
        raw = msg.data.strip()
        print(f"[ROS2] 收到指令: '{raw}'")
        target, dropoff = parse_command(raw)
        if target:
            self.target_name = target
            if dropoff:
                self.dropoff_name = dropoff
            self.reset_state()
            self.start_mission()
        elif raw in ('stop', '停'):
            self.ros2.publish_cmd_vel(0, 0, 0)
            self.arm.home()
            self.state = State.IDLE
        else:
            print(f"[ROS2] 无法解析: '{raw}'")

    def _publish_status(self, text):
        """发布状态到 /c26/status"""
        if self.cmd_pub:
            try:
                from std_msgs.msg import String
                msg = String()
                msg.data = f"{self.state}: {text}"
                self.cmd_pub.publish(msg)
            except Exception:
                pass

    def step(self):
        """状态机主循环 (一个周期)"""
        self.step_count += 1

        if self.state == State.SEARCH:
            self._step_search()
        elif self.state == State.NAVIGATE:
            self._step_navigate()
        elif self.state == State.APPROACH:
            self._step_approach()
        elif self.state == State.GRASP:
            self._step_grasp()
        elif self.state == State.RETURN:
            self._step_return()
        elif self.state == State.PLACE:
            self._step_place()

    # ---- SEARCH: 多阶段搜索目标 ----

    def _step_search(self):
        """多阶段搜索:
        Phase 1 (step 0-300):   原地慢速旋转搜索
        Phase 2 (step 300-600): 前进一小段 + 旋转搜索
        Phase 3 (step 600-900): 后退 + 换方向旋转
        Phase 4 (step 900+):    原地快速旋转 (最后尝试)
        """

        # 检测 (每 0.5s 一次)
        if self.step_count % 10 == 0 and self.camera and self.detector:
            frame = self.camera.read_frame()
            if frame is not None:
                det = self.detector.detect(frame, self.target_name)
                if det.get("found"):
                    print(f"[SEARCH] 发现 '{self.target_name}'! "
                          f"center={det['center']}, conf={det.get('confidence') or 0.0:.2f}")
                    self.ros2.publish_cmd_vel(0, 0, 0)
                    self.state = State.NAVIGATE
                    self.step_count = 0
                    return

        # 根据阶段选择搜索策略
        if self.step_count < 300:
            # Phase 1: 原地慢速旋转
            omega = 0.3 * self.search_dir
            vx, vy = 0.0, 0.0
            if self.step_count == 0:
                print("[SEARCH] Phase 1: 原地旋转搜索")

        elif self.step_count < 600:
            # Phase 2: 前进 + 旋转
            omega = 0.25 * self.search_dir
            vx = 0.1  # 慢速前进
            vy = 0.0
            if self.step_count == 300:
                print("[SEARCH] Phase 2: 前进 + 旋转搜索")

        elif self.step_count < 900:
            # Phase 3: 后退 + 换方向旋转
            omega = -0.25 * self.search_dir
            vx = -0.08  # 慢速后退
            vy = 0.0
            if self.step_count == 600:
                print("[SEARCH] Phase 3: 后退 + 反向搜索")

        else:
            # Phase 4: 快速旋转 (最后尝试)
            omega = 0.5 * self.search_dir
            vx, vy = 0.0, 0.0
            if self.step_count == 900:
                print("[SEARCH] Phase 4: 快速旋转 (最后尝试)")

        self.ros2.publish_cmd_vel(vx, vy, omega)
        self._update_dead_reckoning(vx, vy, omega)

        # 超时 (约 75 秒)
        if self.step_count > 1500:
            print(f"[SEARCH] 超时, 未找到 '{self.target_name}'")
            print("[SEARCH] 提示: 检查目标是否在工作台范围内, 或尝试更宽的描述词")
            self.ros2.publish_cmd_vel(0, 0, 0)
            self.state = State.FAILED

    # ---- NAVIGATE: 导航模型驱动到目标附近 ----

    def _step_navigate(self):
        # 定期重新检测, 更新目标位置估计
        if self.step_count % 20 == 0 and self.camera and self.detector:
            frame = self.camera.read_frame()
            if frame is not None:
                det = self.detector.detect(frame, self.target_name)
                if det.get("found"):
                    # 用 bbox 大小估算距离, 用中心估算方向
                    center = det["center"]  # [cx, cy] 归一化 [0,1]
                    bbox = det.get("bbox", [0, 0, 1, 1])
                    bbox_area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])

                    # 目标方向偏移 (图像中心 = 正前方)
                    dx_img = center[0] - 0.5  # 右偏为正
                    dy_img = center[1] - 0.5  # 下偏为正

                    # 转换为机器人坐标系偏移 (前方为 x, 左为 y)
                    # 简单近似: 1像素偏移 ≈ 0.005 rad 方向偏差
                    angle_offset = dx_img * 1.0  # rad
                    target_angle = self.robot_yaw + angle_offset

                    # 估算距离: 多因素加权（面积法 + 垂直位置法）
                    bbox_w = bbox[2] - bbox[0]
                    bbox_h = bbox[3] - bbox[1]
                    # 面积法: 物体越近 bbox 越大
                    area_dist = max(0.2, 1.0 / max(bbox_area * 8, 0.3))
                    # 垂直位置法: cy 越大（图像下方）越近
                    vert_dist = 0.3 + (1.0 - center[1]) * 1.2
                    est_dist = 0.6 * area_dist + 0.4 * vert_dist

                    self.nav_target_x = self.robot_x + est_dist * math.cos(target_angle)
                    self.nav_target_y = self.robot_y + est_dist * math.sin(target_angle)
                    print(f"[NAV] 目标更新: ({self.nav_target_x:.2f}, {self.nav_target_y:.2f}), "
                          f"dist≈{est_dist:.2f}m")

        # 如果没有 nav_target, 用默认
        if not hasattr(self, 'nav_target_x'):
            self.nav_target_x = self.robot_x + 1.0 * math.cos(self.robot_yaw)
            self.nav_target_y = self.robot_y + 1.0 * math.sin(self.robot_yaw)

        # 导航模型推理 (有雷达时才用神经网络)
        use_nn = self.nav_session and self.ros2.lidar_ready
        if use_nn:
            obs = self._build_nav_obs(self.nav_target_x, self.nav_target_y)
            obs_batch = obs.reshape(1, -1)
            action = self.nav_session.run(None, {"observation": obs_batch})[0][0]
            action = np.clip(action, -1.0, 1.0)

            vx = float(action[0]) * 0.8
            vy = float(action[1]) * 0.8
            omega = float(action[2]) * 2.0
        else:
            # 无雷达 / 无模型, 简单朝目标前进
            dx = self.nav_target_x - self.robot_x
            dy = self.nav_target_y - self.robot_y
            dist = math.sqrt(dx**2 + dy**2)
            angle = math.atan2(dy, dx)
            yaw_err = angle - self.robot_yaw
            yaw_err = (yaw_err + math.pi) % (2 * math.pi) - math.pi

            vx = min(0.3, dist)
            vy = 0.0
            omega = np.clip(yaw_err * 2.0, -1.0, 1.0)

        self.ros2.publish_cmd_vel(vx, vy, omega)
        self._update_dead_reckoning(vx, vy, omega)

        # 检查是否到达
        dx = self.nav_target_x - self.robot_x
        dy = self.nav_target_y - self.robot_y
        dist = math.sqrt(dx**2 + dy**2)

        if dist < APPROACH_DIST:
            print(f"[NAV] 到达目标附近 ({dist:.2f}m), 切换到视觉接近")
            self.ros2.publish_cmd_vel(0, 0, 0)
            self.state = State.APPROACH
            self.step_count = 0
            return

        # 重新检测确认
        if self.step_count % 40 == 0 and self.camera and self.detector:
            frame = self.camera.read_frame()
            if frame is not None:
                det = self.detector.detect(frame, self.target_name)
                if det.get("found"):
                    center = det["center"]
                    bbox_area = (det["bbox"][2] - det["bbox"][0]) * (det["bbox"][3] - det["bbox"][1])
                    # 如果 bbox 足够大, 直接切换到 APPROACH
                    if bbox_area > self.approach_bbox_area_thresh * 0.3:
                        print(f"[NAV] 视觉确认足够近, 切换到 APPROACH")
                        self.ros2.publish_cmd_vel(0, 0, 0)
                        self.state = State.APPROACH
                        self.step_count = 0

        # 超时
        if self.step_count > 2000:
            print("[NAV] 超时")
            self.ros2.publish_cmd_vel(0, 0, 0)
            self.state = State.FAILED

    # ---- APPROACH: 视觉伺服接近物体 ----

    def _step_approach(self):
        if not self.camera or not self.detector:
            # 无视觉, 直接切到抓取
            self.state = State.GRASP
            self.step_count = 0
            return

        # 连续丢失计数 (降级处理)
        if not hasattr(self, '_approach_lost_count'):
            self._approach_lost_count = 0

        # 每帧都检测
        frame = self.camera.read_frame()
        if frame is None:
            self.ros2.publish_cmd_vel(0, 0, 0)
            return

        det = self.detector.detect(frame, self.target_name)
        if not det.get("found"):
            self._approach_lost_count += 1
            # 丢失目标, 慢速旋转搜索
            self.ros2.publish_cmd_vel(0, 0, 0.2)
            self._update_dead_reckoning(0, 0, 0.2)
            # 连续丢失太久, 降级到抓取 (用最后已知位置)
            if self._approach_lost_count > 100:
                print(f"[APPROACH] 目标丢失过久 ({self._approach_lost_count}帧), 降级到抓取")
                self.ros2.publish_cmd_vel(0, 0, 0)
                if self.obj_pos_arm is None:
                    self.obj_pos_arm = np.array([0.2, 0.0, 0.05])
                self.state = State.GRASP
                self.step_count = 0
            return
        else:
            self._approach_lost_count = 0  # 重置丢失计数

        center = det["center"]
        bbox = det.get("bbox", [0, 0, 1, 1])
        bbox_area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])

        # 视觉伺服: 趋向图像中心, 接近直到 bbox 足够大
        dx_img = center[0] - 0.5   # 右偏为正
        dy_img = center[1] - 0.5   # 下偏为正

        # 前进速度: bbox 越大越慢
        vx = np.clip(0.3 * (1 - bbox_area / self.approach_bbox_area_thresh), 0.05, 0.3)
        # 横移: 对准图像中心
        vy = np.clip(-dx_img * 0.5, -0.2, 0.2)
        # 旋转: 对准
        omega = np.clip(-dx_img * 0.8, -0.5, 0.5)

        self.ros2.publish_cmd_vel(vx, vy, omega)
        self._update_dead_reckoning(vx, vy, omega)

        if self.step_count % 20 == 0:
            print(f"[APPROACH] bbox_area={bbox_area:.3f}, center=({center[0]:.2f},{center[1]:.2f})")

        # bbox 足够大 → 够近了, 切换到抓取
        if bbox_area >= self.approach_bbox_area_thresh:
            print(f"[APPROACH] 够近了! bbox_area={bbox_area:.3f}")
            self.ros2.publish_cmd_vel(0, 0, 0)

            # 用标定把像素坐标转为 arm_base 坐标
            if self.calib:
                h, w = frame.shape[:2]
                pixel_xy = (center[0] * w, center[1] * h)
                self.obj_pos_arm = self.calib.pixel_to_arm(pixel_xy)
                if self.obj_pos_arm is None:
                    self.obj_pos_arm = np.array([0.2, 0.0, 0.05])
                print(f"[APPROACH] 物体 arm_base 坐标: ({self.obj_pos_arm[0]:.3f}, {self.obj_pos_arm[1]:.3f}, {self.obj_pos_arm[2]:.3f})")
            else:
                # 无标定, 用默认位置 (臂前方 0.2m)
                self.obj_pos_arm = np.array([0.2, 0.0, 0.05])
                print(f"[APPROACH] 无标定, 使用默认物体位置: {self.obj_pos_arm}")

            # 切换到抓取前, 先归零臂 (安全位置)
            self.arm.home()
            self.joint_angles = np.zeros(6)
            self.gripper_state = -1.0
            self.prev_action = np.zeros(7)
            self.obj_gripped = False
            if hasattr(self, '_prev_dist_to_obj'):
                del self._prev_dist_to_obj

            self.state = State.GRASP
            self.step_count = 0

        # 超时
        if self.step_count > 500:
            print("[APPROACH] 超时")
            self.ros2.publish_cmd_vel(0, 0, 0)
            self.state = State.FAILED

    # ---- GRASP: 抓取模型控制机械臂 ----

    def _step_grasp(self):
        if self.obj_pos_arm is None:
            self.obj_pos_arm = np.array([0.2, 0.0, 0.05])

        # 构建观测
        obs = build_grasp_obs(
            self.joint_angles, self.gripper_state,
            self.obj_pos_arm, self.target_pos_arm,
            self.obj_gripped, self.prev_action
        )

        # 推理
        try:
            action = self.grasp_ctrl.predict(obs)
        except Exception as e:
            print(f"[GRASP] 推理失败: {e}")
            action = np.zeros(7)
        action = np.clip(action, -1.0, 1.0)

        # 更新关节
        joint_delta = action[:6] * 0.1
        self.joint_angles = np.clip(self.joint_angles + joint_delta, -2.356, 2.356)

        # 更新夹爪
        self.gripper_state = np.clip(self.gripper_state + action[6] * 0.2, -1.0, 1.0)

        # 发送命令 (带错误处理)
        try:
            self.arm.send_joints(self.joint_angles)
            self.arm.send_gripper(self.gripper_state)
        except Exception as e:
            print(f"[GRASP] 串口错误: {e}")
            try:
                self.arm.connect()  # 尝试重连
            except Exception:
                pass

        # 状态判断
        ee_pos = compute_fk(self.joint_angles)
        dist_to_obj = np.linalg.norm(ee_pos - self.obj_pos_arm)

        # 抓取判定
        if not self.obj_gripped and self.gripper_state > GRIP_CLOSE_THRESH and dist_to_obj < GRIP_OBJ_DIST:
            self.obj_gripped = True
            print(f"[GRASP] ✅ 抓住了! step={self.step_count}, dist={dist_to_obj:.3f}m")

        # 搬运判定
        if self.obj_gripped:
            obj_pos_gripped = ee_pos + np.array([0, 0, -0.03])
            dist_to_target = np.linalg.norm(obj_pos_gripped - self.target_pos_arm)
            if dist_to_target < DELIVER_DIST:
                print(f"[GRASP] ✅ 搬运完成! step={self.step_count}")
                self.state = State.RETURN
                self.step_count = 0
                return

        # 日志 (更详细)
        if self.step_count % 15 == 0:
            status = "HOLDING" if self.obj_gripped else "APPROACHING"
            print(f"[GRASP] {status} step={self.step_count}: "
                  f"EE=({ee_pos[0]:.3f},{ee_pos[1]:.3f},{ee_pos[2]:.3f}), "
                  f"obj=({self.obj_pos_arm[0]:.3f},{self.obj_pos_arm[1]:.3f},{self.obj_pos_arm[2]:.3f}), "
                  f"dist={dist_to_obj:.3f}m, grip={self.gripper_state:.2f}")

        # 如果 EE 长时间不动 (卡住了), 尝试微调
        if self.step_count > 50 and not self.obj_gripped:
            if hasattr(self, '_prev_dist_to_obj'):
                if abs(dist_to_obj - self._prev_dist_to_obj) < 0.001 and self.step_count % 50 == 0:
                    # 卡住了, 给一个小的随机扰动
                    jitter = np.random.uniform(-0.05, 0.05, 6)
                    self.joint_angles = np.clip(self.joint_angles + jitter, -2.356, 2.356)
                    print(f"[GRASP] 卡住检测, 添加随机扰动")
            self._prev_dist_to_obj = dist_to_obj

        self.prev_action = action

        # 超时
        if self.step_count > 600:
            print(f"[GRASP] 超时 ({self.step_count} steps), dist={dist_to_obj:.3f}m")
            self.state = State.RETURN
            self.step_count = 0

    # ---- RETURN: 导航回放置区 ----

    def _step_return(self):
        dx = self.dropoff_pos[0] - self.robot_x
        dy = self.dropoff_pos[1] - self.robot_y
        dist = math.sqrt(dx**2 + dy**2)

        if dist < 0.3:
            print(f"[RETURN] 到达放置区 ({dist:.2f}m)")
            self.ros2.publish_cmd_vel(0, 0, 0)
            self.state = State.PLACE
            self.step_count = 0
            return

        # 导航模型或简单导航
        if self.nav_session:
            obs = self._build_nav_obs(self.dropoff_pos[0], self.dropoff_pos[1])
            obs_batch = obs.reshape(1, -1)
            action = self.nav_session.run(None, {"observation": obs_batch})[0][0]
            action = np.clip(action, -1.0, 1.0)
            vx = float(action[0]) * 0.8
            vy = float(action[1]) * 0.8
            omega = float(action[2]) * 2.0
        else:
            angle = math.atan2(dy, dx)
            yaw_err = angle - self.robot_yaw
            yaw_err = (yaw_err + math.pi) % (2 * math.pi) - math.pi
            vx = min(0.3, dist)
            vy = 0.0
            omega = np.clip(yaw_err * 2.0, -1.0, 1.0)

        self.ros2.publish_cmd_vel(vx, vy, omega)
        self._update_dead_reckoning(vx, vy, omega)

        if self.step_count % 40 == 0:
            print(f"[RETURN] dist={dist:.2f}m")

        if self.step_count > 2000:
            print("[RETURN] 超时")
            self.ros2.publish_cmd_vel(0, 0, 0)
            self.state = State.PLACE
            self.step_count = 0

    # ---- PLACE: 松开夹爪 ----

    def _step_place(self):
        """放置物体（#6: 非阻塞计时器）"""
        if not hasattr(self, '_place_start_time'):
            self._place_start_time = time.time()
            self._place_phase = 0

        elapsed = time.time() - self._place_start_time

        if self._place_phase == 0:
            # 打开夹爪
            self.gripper_state = -1.0
            self.arm.send_gripper(self.gripper_state)
            if elapsed >= 0.5:
                self._place_phase = 1
        elif self._place_phase == 1:
            # 收臂
            self.arm.home()
            if elapsed >= 1.5:
                print(f"\n{'=' * 50}")
                print(f"任务完成!")
                print(f"总步数: {self.step_count}")
                print(f"{'=' * 50}")
                del self._place_start_time
                del self._place_phase
                self.state = State.DONE

    # ---- 辅助函数 ----

    def _build_nav_obs(self, goal_x, goal_y):
        """构建 70D 导航观测 (使用共享的 obs 定义，含 heading_err)"""
        dx = goal_x - self.robot_x
        dy = goal_y - self.robot_y
        dist = math.sqrt(dx**2 + dy**2)

        # 计算 heading_err（和训练环境一致）
        goal_yaw = math.atan2(dy, dx)
        heading_err = math.atan2(
            math.sin(goal_yaw - self.robot_yaw),
            math.cos(goal_yaw - self.robot_yaw)
        )

        lidar = self.ros2.lidar if self.ros2.lidar_ready else np.zeros(LIDAR_RAYS)

        # 使用共享的 obs 构建函数（#1）
        obs = build_nav_obs(
            lidar=lidar,
            x=self.robot_x, y=self.robot_y, yaw=self.robot_yaw,
            vx=self.vx, vy=self.vy, wz=self.omega,
            gdx=dx, gdy=dy, gdist=dist,
            heading_err=heading_err
        )
        return obs

    def _update_dead_reckoning(self, vx, vy, omega):
        self.vx = vx
        self.vy = vy
        self.omega = omega
        cos_yaw = math.cos(self.robot_yaw)
        sin_yaw = math.sin(self.robot_yaw)
        self.robot_x += (vx * cos_yaw - vy * sin_yaw) * DT
        self.robot_y += (vx * sin_yaw + vy * cos_yaw) * DT
        self.robot_yaw += omega * DT
        # yaw 归一化（#7）
        self.robot_yaw = math.atan2(math.sin(self.robot_yaw), math.cos(self.robot_yaw))

        # LiDAR 碰撞检测: 前方极近距离说明可能撞墙 (lidar 为原始距离 m)
        if self.ros2.lidar_ready and self.step_count % 20 == 0:
            lidar = self.ros2.lidar
            front_min = min(lidar[0], lidar[-1], lidar[1])
            if front_min < 0.15:
                self._collision_count = getattr(self, '_collision_count', 0) + 1

    def cleanup(self):
        self.ros2.publish_cmd_vel(0, 0, 0)
        self.arm.close()
        if self.camera:
            self.camera.close()
        if self.detector:
            self.detector.close()
        self.ros2.shutdown()


# ============ 标定模式 ============

def run_calibration(args):
    """交互式像素→arm 坐标标定"""
    cam = OpenMVCamera(args.cam_port)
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
        frame = cam.read_frame()
        if frame is None:
            continue

        for i, (px, arm) in enumerate(zip(calib.pixel_points, calib.arm_points)):
            cv2.circle(frame, (int(px[0]), int(px[1])), 8, (0, 255, 0), 2)
            cv2.putText(frame, f"P{i}: ({arm[0]:.2f},{arm[1]:.2f})",
                        (int(px[0]) + 10, int(px[1]) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

        cv2.putText(frame, f"Points: {len(calib.pixel_points)} | Click point {point_idx}",
                    (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        cv2.imshow('Calibration', frame)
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
                print(f"已添加点 {point_idx - 1}")
            except (ValueError, EOFError):
                print("输入无效, 跳过")

    cv2.destroyAllWindows()
    cam.close()

    if calib.compute():
        calib.save(args.calib)
    return calib


# ============ 主函数 ============

WEB_HTML = r"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>C26 Robot</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:-apple-system,sans-serif;background:#0a0a1a;color:#eee;padding:12px;max-width:800px;margin:0 auto}
h1{text-align:center;margin-bottom:10px;font-size:16px;color:#e94560}
h1 small{color:#666;font-size:11px;display:inline;margin-left:8px}
.grid{display:grid;grid-template-columns:1fr 240px;gap:10px}
@media(max-width:700px){.grid{grid-template-columns:1fr}}

.card{background:#12122a;border-radius:8px;padding:10px;margin-bottom:10px}
.card h2{color:#e94560;margin-bottom:8px;font-size:12px;display:flex;align-items:center;gap:6px}
.card h2 .badge{font-size:10px;background:#e94560;color:#fff;padding:1px 6px;border-radius:8px}

/* 摄像头 */
.cam-wrap{position:relative;background:#000;border-radius:6px;overflow:hidden;aspect-ratio:4/3;max-height:200px}
.cam-wrap img{width:100%;height:100%;object-fit:contain}
.cam-overlay{position:absolute;top:4px;left:4px;background:rgba(0,0,0,0.7);padding:3px 8px;border-radius:4px;font-size:11px;pointer-events:none}

/* 输入+按钮 */
input,button,.btn{padding:8px 12px;border:none;border-radius:6px;font-size:13px}
input{width:100%;background:#1a1a3e;color:#eee;margin-bottom:6px;outline:none}
input:focus{border:1px solid #e94560}
.row{display:flex;gap:6px;margin-bottom:6px}
.row>*{flex:1}
.btn{text-align:center;cursor:pointer;font-weight:600;display:inline-flex;align-items:center;justify-content:center;gap:4px}
.btn-go{background:#e94560;color:#fff}
.btn-stop{background:#533483;color:#fff}
.btn-arm{background:#1a1a3e;color:#eee;font-size:11px;padding:6px 10px;width:auto;flex:0}
.slider-row{display:flex;align-items:center;gap:6px;margin-bottom:2px}
.slider-row label{min-width:36px;font-size:11px;color:#888}
.slider-row input[type=range]{flex:1;accent-color:#e94560;height:3px;background:0 0;margin:2px 0}
.slider-row .val{min-width:28px;text-align:right;font-size:11px;color:#e94560;font-family:monospace}

.status{background:#1a1a3e;padding:8px;border-radius:6px;font-family:monospace;font-size:11px;line-height:1.5;min-height:50px}
.status .ok{color:#4caf50}
.status .warn{color:#ff9800}
.status .err{color:#e94560}

.quick-grid{display:flex;flex-wrap:wrap;gap:6px}
.quick-grid .btn{flex:1;min-width:70px;font-size:12px;padding:8px;background:#1a1a3e;color:#ccc}
.quick-grid .btn:active,.quick-grid .btn:hover{background:#e94560;color:#fff}
</style>
</head>
<body>
<h1>C26 Robot <small>搜索 → 导航 → 抓取 → 返回</small></h1>
<div class="grid">

<div><!-- left -->
<div class="card">
  <h2>📷 摄像头</h2>
  <div class="cam-wrap">
    <img id="cam" src="/cam.jpg" alt="camera">
    <div class="cam-overlay" id="det_label"></div>
  </div>
</div>

<div class="card">
  <h2>🎯 目标</h2>
  <input id="cmd" type="text" placeholder="输入要抓取的物品（例：red cup、红杯子）" autofocus>
  <div class="row">
    <button class="btn btn-go" onclick="sendCmd()">开始抓取</button>
    <button class="btn btn-stop" onclick="sendStop()">紧急停止</button>
  </div>
  <div class="quick-grid" style="margin-top:8px">
    <button class="btn" onclick="quick('red cup')">红杯子</button>
    <button class="btn" onclick="quick('blue bottle')">蓝瓶子</button>
    <button class="btn" onclick="quick('green box')">绿盒子</button>
    <button class="btn" onclick="quick('phone')">手机</button>
    <button class="btn" onclick="quick('keys')">钥匙</button>
    <button class="btn" onclick="quick('can')">易拉罐</button>
  </div>
</div>
</div>

<div><!-- right -->
<div class="card">
  <h2>🤖 机械臂 <span class="badge">拖动调节</span></h2>
  <div id="arm_sliders"></div>
</div>

<div class="card">
  <h2>📊 状态</h2>
  <div class="status" id="status">连接中...</div>
</div>
</div>

</div>

<script>
const $ = s => document.querySelector(s);
const $$ = s => document.querySelectorAll(s);
const cmd = $('#cmd');
const statusDiv = $('#status');
const detLabel = $('#det_label');

cmd.addEventListener('keydown', e => { if(e.key=='Enter') sendCmd(); });

function sendCmd(){
  const c = cmd.value.trim(); if(!c) return;
  fetch('/cmd',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({command:c})})
  .then(r=>r.json()).then(d=>{statusDiv.innerHTML='<span class=ok>已发送:</span> '+c+' ('+d.status+')';cmd.value=''})
  .catch(e=>{statusDiv.innerHTML='<span class=err>错误:</span> '+e});
}
function sendStop(){
  fetch('/cmd',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({command:'stop'})})
  .then(()=>statusDiv.innerHTML='<span class=warn>已停止</span>').catch(()=>{});
}
function quick(t){cmd.value=t;sendCmd()}

// 机械臂滑块
let jointCache=[0,0,0,0,0,0];
function buildArmSliders(count){
  const names=['基座','肩','肘','前臂','腕旋','腕俯'];
  const h=$('#arm_sliders');
  h.innerHTML='';
  for(let i=0;i<count;i++){
    const d=document.createElement('div');d.className='slider-row';
    d.innerHTML='<label>'+names[i]+'</label>'+
      '<input type=range min=-1 max=1 step=0.01 value='+jointCache[i]+' data-i='+i+'>'+
      '<span class=val>'+jointCache[i].toFixed(2)+'</span>';
    const inp=d.querySelector('input[type=range]');
    inp.addEventListener('input',()=>{
      const v=parseFloat(inp.value);
      d.querySelector('.val').textContent=v.toFixed(2);
    });
    inp.addEventListener('change',()=>{
      const v=parseFloat(inp.value);
      jointCache[i]=v;
      d.querySelector('.val').textContent=v.toFixed(2);
      sendArm();
    });
    h.appendChild(d);
  }
}
function sendArm(){
  fetch('/arm',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({joints:jointCache})})
  .catch(()=>{});
}
buildArmSliders(6);

// 状态轮询
async function poll(){
  try{
    const [s,j]=await Promise.all([
      fetch('/status').then(r=>r.json()),
      fetch('/joints').then(r=>r.json()).catch(()=>({}))
    ]);
    const stateMap={'IDLE':'空闲','SEARCH':'搜索中…','NAVIGATE':'导航中…','APPROACH':'接近中…','GRASP':'抓取中…','RETURN':'返回中…','PLACE':'放置中…','DONE':'完成','FAILED':'失败'};
    const st=stateMap[s.state]||s.state;
    let html='<div>状态: <b>'+st+'</b></div>';
    html+='<div>目标: '+s.detail+'</div>';
    if(s.pos) html+='<div>位置: ('+s.pos[0].toFixed(2)+', '+s.pos[1].toFixed(2)+')</div>';
    if(s.lidar!==undefined) html+='<div>雷达: '+(s.lidar?'<span class=ok>可用</span>':'<span class=warn>无数据</span>')+'</div>';
    statusDiv.innerHTML=html;

    if(j.joints){
      const sliders=$$('#arm_sliders input[type=range]');
      sliders.forEach((sl,i)=>{
        if(j.joints[i]!==undefined && !sl.matches(':active')){
          sl.value=j.joints[i];jointCache[i]=j.joints[i];
          sl.parentNode.querySelector('.val').textContent=j.joints[i].toFixed(2);
        }
      });
    }
  }catch(e){statusDiv.innerHTML='<span class=err>断连</span>';}
}
setInterval(poll,2000);

// 摄像头刷新
const cam=$('#cam');
cam.addEventListener('error',()=>{cam.src='/cam.jpg?'+Date.now()});
setInterval(()=>{cam.src='/cam.jpg?'+Date.now()},500);
</script>
</body>
</html>"""


def start_web_server(mission, port):
    """启动 Web 控制界面 (后台线程)"""
    from http.server import HTTPServer, BaseHTTPRequestHandler
    import threading, json

    def _get_camera_frame():
        if not mission.camera:
            return None
        frame = mission.camera.read_frame()
        if frame is None:
            return None
        if mission.detector and mission.state == State.SEARCH:
            try:
                det = mission.detector.detect(frame, mission.target_name)
                if det.get("found"):
                    bbox = det.get("bbox", [0, 0, 1, 1])
                    h, w = frame.shape[:2]
                    x1, y1 = int(bbox[0]*w), int(bbox[1]*h)
                    x2, y2 = int(bbox[2]*w), int(bbox[3]*h)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cx, cy = int(det['center'][0]*w), int(det['center'][1]*h)
                    cv2.circle(frame, (cx, cy), 4, (0, 255, 255), -1)
                    label = f"{mission.target_name} {det.get('confidence') or 0:.0%}"
                    cv2.putText(frame, label, (x1, y1-8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
            except Exception:
                pass
        _, jpg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 55])
        return jpg.tobytes()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == '/status':
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                data = {
                    "state": mission.state,
                    "detail": mission.target_name,
                    "pos": [mission.robot_x, mission.robot_y],
                    "lidar": mission.ros2.lidar_ready,
                }
                self.wfile.write(json.dumps(data).encode())
            elif self.path.startswith('/cam.jpg'):
                jpg = _get_camera_frame()
                if jpg:
                    self.send_response(200)
                    self.send_header('Content-Type', 'image/jpeg')
                    self.send_header('Cache-Control', 'no-store, no-cache, must-revalidate')
                    self.end_headers()
                    self.wfile.write(jpg)
                else:
                    self.send_response(503)
                    self.end_headers()
                    self.wfile.write(b'no camera')
            elif self.path == '/joints':
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                j = mission.arm.get_joints() if hasattr(mission, 'arm') else None
                if j:
                    self.wfile.write(json.dumps({"joints": j.tolist()}).encode())
                else:
                    self.wfile.write(json.dumps({"joints": None}).encode())
            else:
                self.send_response(200)
                self.send_header('Content-Type', 'text/html; charset=utf-8')
                self.end_headers()
                self.wfile.write(WEB_HTML.encode())

        def do_POST(self):
            length = int(self.headers.get('Content-Length', 0))
            body = self.rfile.read(length)
            data = json.loads(body)
            resp = {"status": "ok"}

            if self.path == '/cmd':
                raw = data.get('command', '')
                print(f"[WEB] 指令: '{raw}'")
                if raw in ('stop', '停'):
                    mission.ros2.publish_cmd_vel(0, 0, 0)
                    mission.arm.home()
                    mission.state = State.IDLE
                    resp = {"status": "stopped"}
                else:
                    target, dropoff = parse_command(raw)
                    if target:
                        mission.target_name = target
                        if dropoff:
                            mission.dropoff_name = dropoff
                        mission.reset_state()
                        mission.start_mission()
                        resp = {"status": "started", "target": target}
                    else:
                        resp = {"status": "parse_error"}
            elif self.path == '/arm':
                joints = data.get('joints', [])
                if joints and hasattr(mission, 'arm') and len(joints) == 6:
                    mission.arm.set_joints(np.array(joints, dtype=np.float32))
                    resp = {"status": "ok", "joints": joints}

            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps(resp).encode())

        def log_message(self, *args):
            pass

    def run():
        try:
            server = HTTPServer(('0.0.0.0', port), Handler)
            print(f"[WEB] 控制界面: http://0.0.0.0:{port}")
            server.serve_forever()
        except Exception as e:
            print(f"[WEB] 启动失败: {e}")

    t = threading.Thread(target=run, daemon=True)
    t.start()


def parse_command(text):
    """解析自然语言指令

    支持格式:
      "拿 红杯子 放 桌子上"  → ("红杯子", "桌子上")
      "拿红杯子放桌子上"      → ("红杯子", "桌子上")
      "red cup"              → ("red cup", None)
      "拿 red cup"           → ("red cup", None)

    Returns: (target, dropoff) or (None, None)
    """
    import re

    text = text.strip()
    if not text:
        return None, None

    # "拿 X 放 Y" 模式
    m = re.match(r'拿\s*(.+?)\s*放\s*(.+)', text)
    if m:
        return m.group(1).strip(), m.group(2).strip()

    # "拿 X" 模式
    m = re.match(r'拿\s*(.+)', text)
    if m:
        return m.group(1).strip(), None

    # 直接英文目标
    if all(c.isascii() for c in text):
        return text, None

    # 中文直接当目标
    return text, None


def main():
    parser = argparse.ArgumentParser(description='C26 Full Pipeline: Search → Nav → Grasp → Return')

    # 视觉
    parser.add_argument('--server', default=None, help='台式机 LocateAnything 服务器 (host:port)')
    parser.add_argument('--target', default='red cup', help='目标描述 (自然语言)')
    parser.add_argument('--no-vision', action='store_true', help='无视觉模式')
    parser.add_argument('--cam-port', default='/dev/ttyACM1', help='OpenMV 串口')

    # 模型
    parser.add_argument('--nav-model', default='c26_ppo_actor.onnx', help='导航 ONNX 模型（70D 含 heading_err）')
    parser.add_argument('--grasp-model', default='grasp_actor.onnx', help='抓取 ONNX 模型')

    # 机械臂
    parser.add_argument('--arm-port', default=None, help='机械臂串口')
    parser.add_argument('--wheel-port', default=None, help='麦轮 STM32 串口')
    parser.add_argument('--num-joints', type=int, default=6)

    # 标定
    parser.add_argument('--calib', default='grasp_calibration.npz', help='标定文件')
    parser.add_argument('--calibrate', action='store_true', help='进入标定模式')

    # 任务
    parser.add_argument('--dropoff', type=float, nargs=2, default=[0.0, 0.0],
                        help='放置位置 (x y)')
    parser.add_argument('--obj-pos', type=float, nargs=3, default=None,
                        help='固定物体位置 (跳过搜索, 直接抓取)')
    parser.add_argument('--skip-nav', action='store_true', help='跳过导航 (直接抓取)')
    parser.add_argument('--skip-search', action='store_true', help='跳过搜索 (目标已在视野内)')
    parser.add_argument('--web-port', type=int, default=8080, help='Web 控制界面端口')
    parser.add_argument('--no-web', action='store_true', help='不启动 Web 界面')
    parser.add_argument('--web-only', action='store_true', help='仅启动 Web 控制界面')

    args = parser.parse_args()

    # 标定模式
    if args.calibrate:
        run_calibration(args)
        return

    # 仅 Web 控制界面模式
    if args.web_only:
        print(f"\n{'=' * 50}")
        print(f"C26 Web 控制界面 — http://0.0.0.0:{args.web_port}")
        print(f"{'=' * 50}")
        mission = MissionController(args)
        start_web_server(mission, args.web_port)
        import threading
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\n退出")
        return

    # 创建状态机
    mission = MissionController(args)

    if not mission.connect():
        sys.exit(1)

    # 跳过导航模式
    if args.skip_nav:
        if args.obj_pos:
            mission.obj_pos_arm = np.array(args.obj_pos)
        mission.state = State.GRASP
        print(f"[MODE] 跳过导航, 直接抓取")
    elif args.skip_search:
        # 跳过搜索, 直接进入导航 (目标已在视野内)
        mission.start_mission()
        mission.state = State.NAVIGATE
        print(f"[MODE] 跳过搜索, 直接导航")
    else:
        mission.start_mission()

    # 启动 Web 控制界面 (可选)
    if not args.no_web:
        start_web_server(mission, args.web_port)

    # 主循环 (交互式指令)
    print("\n" + "=" * 50)
    print("指令格式:")
    print("  拿 <物体> 放 <位置>    — 例: 拿 红杯子 放 桌子上")
    print("  <物体>                 — 只抓取, 放到默认位置")
    print("  stop / 停              — 停止当前任务")
    print("  retry / 重试            — 重试上次任务")
    print("  quit / 退              — 退出程序")
    print("=" * 50)

    import threading
    import select
    import sys as _sys

    # 非阻塞输入线程
    cmd_queue = []

    def input_reader():
        try:
            while True:
                line = input().strip()
                if line:
                    cmd_queue.append(line)
        except EOFError:
            pass

    reader_thread = threading.Thread(target=input_reader, daemon=True)
    reader_thread.start()

    try:
        while True:
            # 处理指令
            if cmd_queue:
                raw = cmd_queue.pop(0)

                if raw in ('quit', 'exit', '退', '退出'):
                    print("退出程序")
                    break

                if raw in ('stop', '停', '停止'):
                    mission.ros2.publish_cmd_vel(0, 0, 0)
                    mission.arm.home()
                    mission.state = State.IDLE
                    mission.step_count = 0
                    print("[CMD] 已停止")
                    continue

                if raw in ('retry', '重试', 'r'):
                    print(f"[CMD] 重试任务: '{mission.target_name}'")
                    mission.reset_state()
                    mission.start_mission()
                    continue

                # 解析指令: "拿 X 放 Y" 或 "拿X放Y" 或 just "X"
                target, dropoff = parse_command(raw)
                if target:
                    print(f"\n[CMD] 新任务: 搜索 '{target}'" +
                          (f", 放到 '{dropoff}'" if dropoff else ""))
                    mission.target_name = target
                    mission.reset_state()
                    mission.start_mission()
                else:
                    print(f"[CMD] 无法解析: '{raw}'")
                    print("  格式: 拿 <物体> 放 <位置>  或  <物体>")

            # 执行状态机 (带错误处理)
            if mission.state not in (State.IDLE, State.DONE, State.FAILED):
                try:
                    mission.step()
                except Exception as e:
                    print(f"\n[ERROR] 状态机异常: {e}")
                    import traceback
                    traceback.print_exc()
                    # 不崩溃, 继续运行

                if mission.state == State.DONE:
                    print("\n✅ 任务完成!")
                    mission.state = State.IDLE
                elif mission.state == State.FAILED:
                    print("\n❌ 任务失败!")
                    print("  可用命令:")
                    print("    retry / 重试   — 重试当前任务")
                    print("    <物体名>       — 搜索新目标")
                    print("    stop           — 回到空闲")
                    mission.state = State.IDLE

            time.sleep(DT)

    except KeyboardInterrupt:
        print("\n中断")
    finally:
        mission.cleanup()


if __name__ == '__main__':
    main()
