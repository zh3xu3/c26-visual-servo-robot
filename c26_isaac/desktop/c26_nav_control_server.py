#!/usr/bin/env python3
"""
C26 树莓派导航控制服务

在树莓派上运行，接收台式机的控制命令：
- 机械臂姿态调整
- 导航目标接收
- 摄像头画面传输

启动：
  python3 c26_nav_control_server.py --port 8081
"""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from c26_isaac.control_link import open_link
import base64
import json
import socket
import struct
import threading
import time

import cv2
import numpy as np
import serial

# ===== 配置 =====
NUM_RAYS = 60
MAX_RANGE = 10.0


class ArmController:
    """Legacy entry, locked until installation config and explicit handshake."""
    def __init__(self, port=None, baud=115200, servo_config=None):
        self.link = open_link(port, baud=baud, servo_config=servo_config)
        self.ser = self.link.wire

    def request_arm(self):
        return self.link.request_arm()

    def set_servos(self, pwms, time_ms=500):
        return self.link.send_servos(dict(enumerate(pwms)), time_ms)

    def set_single(self, channel, pwm, time_ms=300):
        return self.link.send_servos({channel:pwm}, time_ms)

    def close(self):
        self.link.close()
        self.ser.close()


class NavController:
    """导航控制器"""

    def __init__(self, model_path='c26_ppo_final.onnx'):
        import onnxruntime as ort
        self.sess = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
        self.input_name = self.sess.get_inputs()[0].name
        print(f"[Nav] Model loaded: {model_path}")

        # 导航状态
        self.goal_x = 0.0
        self.goal_y = 0.0
        self.navigating = False
        self.lidar_data = np.zeros(NUM_RAYS, dtype=np.float32)

    def set_goal(self, x, y):
        """设置导航目标"""
        self.goal_x = x
        self.goal_y = y
        self.navigating = True
        print(f"[Nav] Goal set: ({x:.2f}, {y:.2f})")

    def stop(self):
        """停止导航"""
        self.navigating = False
        print("[Nav] Stopped")

    def compute_action(self, robot_x, robot_y, robot_yaw, vx, vy, omega):
        """计算导航动作"""
        if not self.navigating:
            return 0.0, 0.0

        # 计算目标方向
        dx = self.goal_x - robot_x
        dy = self.goal_y - robot_y
        dist = np.sqrt(dx**2 + dy**2)

        # 到达检测
        if dist < 0.3:
            self.navigating = False
            print("[Nav] Goal reached!")
            return 0.0, 0.0

        # 构建观测
        goal_dir_x = dx / dist
        goal_dir_y = dy / dist

        obs = np.zeros(69, dtype=np.float32)
        obs[0:60] = self.lidar_data / MAX_RANGE
        obs[60] = robot_x
        obs[61] = robot_y
        obs[62] = vx
        obs[63] = vy
        obs[64] = omega
        obs[65] = goal_dir_x
        obs[66] = goal_dir_y
        obs[67] = dist

        # 推理
        result = self.sess.run(None, {self.input_name: obs.reshape(1, -1)})
        action = result[0][0]

        v = float(action[0]) * 1.5   # max 1.5 m/s
        w = float(action[1]) * 3.0   # max 3.0 rad/s

        return v, w


class OpenMVCamera:
    """OpenMV 相机读取（USB 串口 JPEG 流）"""

    def __init__(self, port='/dev/ttyACM1', baud=921600):
        self.ser = serial.Serial(port, baud, timeout=0.1)
        self._buf = b''
        time.sleep(0.5)
        self.ser.read(self.ser.in_waiting)
        time.sleep(0.2)
        self._buf = self.ser.read(self.ser.in_waiting)
        print(f"[OpenMV] Connected: {port} @ {baud} baud")

    def read_frame(self):
        """读取一帧 JPEG"""
        if self.ser.in_waiting:
            self._buf += self.ser.read(self.ser.in_waiting)

        for _ in range(100):
            idx = self._buf.find(b'\xaa')
            if idx == -1:
                self._buf = b''
                time.sleep(0.05)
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
                self._buf = self._buf[idx + 1:]
                continue

            length = struct.unpack('<I', self._buf[idx + 1:idx + 5])[0]
            if length < 500 or length > 50000:
                self._buf = self._buf[idx + 1:]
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
                self._buf = self._buf[idx + 1:]
                continue

            jpeg_data = self._buf[idx + 5:frame_end]
            self._buf = self._buf[frame_end:]

            # 解码 JPEG
            np_arr = np.frombuffer(jpeg_data, np.uint8)
            frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if frame is not None:
                return frame

        return None

    def close(self):
        self.ser.close()


class ControlServer:
    """控制服务器"""

    def __init__(self, port, arm_port, nav_model, cam_port):
        self.port = port

        # 机械臂控制（可选）
        self.arm = None
        try:
            self.arm = ArmController(arm_port)
            print(f"[Arm] Connected: {arm_port}")
        except Exception as e:
            print(f"[Arm] Warning: Cannot connect to {arm_port}: {e}")
            print("[Arm] Arm control disabled")

        # 导航控制（可选）
        self.nav = None
        try:
            self.nav = NavController(nav_model)
            print(f"[Nav] Model loaded: {nav_model}")
        except Exception as e:
            print(f"[Nav] Warning: Cannot load model {nav_model}: {e}")
            print("[Nav] Navigation disabled")

        # 摄像头（优先 OpenMV，否则用 USB 摄像头）
        self.camera = None
        self.openmv = None

        if cam_port and cam_port.startswith('/dev/ttyACM'):
            try:
                self.openmv = OpenMVCamera(cam_port)
                print(f"[Camera] Using OpenMV: {cam_port}")
            except Exception as e:
                print(f"[Camera] OpenMV failed: {e}")
                self.openmv = None

        if self.openmv is None:
            # 尝试打开 USB 摄像头
            # 如果 cam_port 是数字，用作设备索引；否则用 0
            try:
                cam_idx = int(cam_port) if cam_port.isdigit() else 0
            except:
                cam_idx = 0
            self.camera = cv2.VideoCapture(cam_idx)
            if not self.camera.isOpened():
                print(f"[Camera] Warning: Cannot open camera {cam_idx}, using test image")
                self.camera = None
            else:
                print(f"[Camera] Using USB camera: /dev/video{cam_idx}")

    def start(self):
        """启动服务器"""
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind(('0.0.0.0', self.port))
        server.listen(5)
        print(f"[Server] Listening on port {self.port}")

        while True:
            client, addr = server.accept()
            print(f"[Server] Client connected: {addr}")
            thread = threading.Thread(target=self._handle_client, args=(client,))
            thread.daemon = True
            thread.start()

    def _handle_client(self, client):
        """处理客户端连接"""
        try:
            while True:
                # 接收命令
                len_bytes = self._recv_exact(client, 4)
                length = struct.unpack('>I', len_bytes)[0]
                data = self._recv_exact(client, length)
                cmd = json.loads(data.decode('utf-8'))

                # 处理命令
                result = self._process_command(cmd)

                # 发送响应
                resp = json.dumps(result).encode('utf-8')
                client.sendall(struct.pack('>I', len(resp)) + resp)
        except Exception as e:
            print(f"[Server] Client error: {e}")
        finally:
            client.close()

    def _process_command(self, cmd):
        """处理命令"""
        cmd_type = cmd.get('type', '')

        if cmd_type == 'arm_preset':
            if self.arm is None:
                return {"success": False, "error": "Arm not connected"}
            pwms = cmd.get('pwms', [])
            try:
                sent = self.arm.set_servos(pwms)
                return {"success": bool(sent), "physical_result": "unknown"}
            except (ValueError, OSError) as exc:
                return {"success": False, "error": str(exc)}

        elif cmd_type == 'arm_pwm':
            if self.arm is None:
                return {"success": False, "error": "Arm not connected"}
            ch = cmd.get('channel')
            pwm = cmd.get('pwm')
            try:
                sent = self.arm.set_single(ch, pwm)
                return {"success": bool(sent), "physical_result": "unknown"}
            except (ValueError, OSError) as exc:
                return {"success": False, "error": str(exc)}

        elif cmd_type == 'navigate':
            if self.nav is None:
                return {"success": False, "error": "Navigation not available"}
            x = cmd.get('goal_x', 0)
            y = cmd.get('goal_y', 0)
            self.nav.set_goal(x, y)
            return {"success": True}

        elif cmd_type == 'stop':
            if self.nav is None:
                return {"success": False, "error": "Navigation not available"}
            self.nav.stop()
            return {"success": True}

        elif cmd_type == 'get_frame':
            frame = self._get_frame()
            if frame is not None:
                _, jpeg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                frame_b64 = base64.b64encode(jpeg.tobytes()).decode('ascii')
                return {"success": True, "frame": frame_b64}
            return {"success": False, "error": "No frame"}

        elif cmd_type == 'get_status':
            if self.nav is None:
                return {
                    "success": True,
                    "navigating": False,
                    "goal": [0.0, 0.0]
                }
            return {
                "success": True,
                "navigating": self.nav.navigating,
                "goal": [self.nav.goal_x, self.nav.goal_y]
            }

        elif cmd_type == 'auto_search':
            target = cmd.get('target', '红色杯子')
            return self._auto_search(target)

        return {"success": False, "error": f"Unknown command: {cmd_type}"}

    def _get_frame(self):
        """获取摄像头画面"""
        # 优先使用 OpenMV
        if self.openmv is not None:
            frame = self.openmv.read_frame()
            if frame is not None:
                return frame

        # 备用 USB 摄像头
        if self.camera is not None:
            ret, frame = self.camera.read()
            if ret:
                return frame

        return self._generate_test_frame()

    def _generate_test_frame(self):
        """生成测试画面"""
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(img, "Camera not available", (180, 240),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (100, 100, 100), 2)
        return img

    def _auto_search(self, target: str):
        """自动旋转搜索目标

        流程：
        1. 小车原地旋转 360°
        2. 每 30° 检测一次目标
        3. 找到目标后计算相对位置
        4. 返回目标坐标，供导航使用
        """
        import socket
        import struct

        # 检测服务器地址（台式机）
        detect_host = "100.120.49.70"  # 台式机 Tailscale IP
        detect_port = 5555

        # 旋转参数
        num_steps = 12  # 12 步 × 30° = 360°
        rotate_time = 0.8  # 每步旋转时间（秒）
        v_rotate = 0.5  # 旋转速度

        print(f"[Search] 开始自动搜索: {target}")

        # 连接检测服务器
        try:
            detect_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            detect_sock.settimeout(5.0)
            detect_sock.connect((detect_host, detect_port))
            print(f"[Search] 已连接检测服务器: {detect_host}:{detect_port}")
        except Exception as e:
            print(f"[Search] 连接检测服务器失败: {e}")
            return {"success": False, "error": f"Cannot connect to detect server: {e}", "found": False}

        # 旋转搜索
        for step in range(num_steps):
            print(f"[Search] 旋转步骤 {step+1}/{num_steps}")

            # 发送旋转命令（原地旋转）
            self.nav.set_goal(0, 0)  # 临时目标
            # TODO: 发送实际旋转命令到底盘

            # 等待旋转
            time.sleep(rotate_time)

            # 获取当前画面
            frame = self._get_frame()
            if frame is None:
                continue

            # 发送到检测服务器
            try:
                _, jpeg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                img_b64 = base64.b64encode(jpeg.tobytes()).decode('ascii')

                req = {"target": target, "image_base64": img_b64}
                data = json.dumps(req).encode('utf-8')
                detect_sock.sendall(struct.pack('>I', len(data)) + data)

                # 接收响应
                len_bytes = self._recv_exact(detect_sock, 4)
                length = struct.unpack('>I', len_bytes)[0]
                resp_bytes = self._recv_exact(detect_sock, length)
                result = json.loads(resp_bytes.decode('utf-8'))

                if result.get("found"):
                    # 找到目标！
                    center = result.get("center", [0.5, 0.5])
                    # 假设摄像头视野 60°，计算相对位置
                    rel_x = (0.5 - center[1]) * 2.0  # 前后
                    rel_y = (0.5 - center[0]) * 2.0  # 左右

                    print(f"[Search] 找到目标！位置: ({rel_x:.2f}m, {rel_y:.2f}m)")

                    detect_sock.close()

                    # 设置导航目标
                    self.nav.set_goal(rel_x, rel_y)

                    return {
                        "success": True,
                        "found": True,
                        "x": rel_x,
                        "y": rel_y,
                        "confidence": result.get("confidence", 0)
                    }

            except Exception as e:
                print(f"[Search] 检测失败: {e}")
                continue

        # 搜索完成，未找到目标
        detect_sock.close()
        print("[Search] 未找到目标")

        return {
            "success": True,
            "found": False,
            "x": 0,
            "y": 0
        }

    def _recv_exact(self, sock, n):
        """接收指定字节数"""
        data = b""
        while len(data) < n:
            chunk = sock.recv(n - len(data))
            if not chunk:
                raise ConnectionError("Socket closed")
            data += chunk
        return data


def main():
    parser = argparse.ArgumentParser(description='C26 Nav Control Server')
    parser.add_argument('--port', type=int, default=8081, help='Server port')
    parser.add_argument('--arm-port', required=True, help='Arm serial port')
    parser.add_argument('--cam-port', default='/dev/ttyACM1', help='Camera serial port (OpenMV)')
    parser.add_argument('--nav-model', default='c26_ppo_final.onnx', help='Nav model path')
    args = parser.parse_args()

    print("============================================")
    print("  C26 Navigation Control Server")
    print("============================================")
    print(f"  Port:      {args.port}")
    print(f"  Arm:       {args.arm_port}")
    print(f"  Camera:    {args.cam_port}")
    print(f"  Nav Model: {args.nav_model}")
    print("============================================")

    server = ControlServer(args.port, args.arm_port, args.nav_model, args.cam_port)
    server.start()


if __name__ == '__main__':
    main()
