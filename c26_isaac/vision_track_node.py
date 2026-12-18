#!/usr/bin/env python3
"""Vision tracking node for C26.

Runs on Raspberry Pi. Reads OpenMV camera frames, sends to desktop VILA server
for object detection, converts bbox to navigation goal, publishes to /nav_goal.

Supports dynamic target switching via:
  - ROS2 topic: /target_name (std_msgs/String)
  - ROS2 service: /set_target (std_srvs/SetBool — not ideal, use topic instead)

Usage:
  ros2 run c26_nav vision_track_node --ros-args \
    -p desktop_ip:=192.168.1.100 \
    -p target:="red cup" \
    -p openmv_port:=/dev/ttyACM1
"""
import argparse
import base64
import io
import json
import os
import socket
import struct
import threading
import time

import cv2
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import String


# ── OpenMV Camera (reused from vision_goal_nav.py) ──────────────────

class OpenMVCamera:
    """Read JPEG frames from OpenMV via USB serial."""

    def __init__(self, port="/dev/ttyACM1", baud=115200):
        import serial
        self.ser = serial.Serial(port, baud, timeout=0.1)
        self.ser.reset_input_buffer()
        self._frame = None
        self._lock = threading.Lock()
        self._running = True
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def _reader(self):
        while self._running:
            try:
                # Look for start byte
                b = self.ser.read(1)
                if len(b) == 0:
                    continue
                if b[0] != 0xAA:
                    continue

                # Read length (4 bytes, little-endian)
                len_bytes = self.ser.read(4)
                if len(len_bytes) < 4:
                    continue
                length = int.from_bytes(len_bytes, 'little')

                if not (100 <= length <= 50000):
                    continue

                # Read JPEG data
                data = self.ser.read(length)
                if len(data) < length:
                    continue

                # Decode
                img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if img is not None:
                    with self._lock:
                        self._frame = img
            except Exception:
                time.sleep(0.01)

    def read(self):
        with self._lock:
            return self._frame.copy() if self._frame is not None else None

    def close(self):
        self._running = False
        self.ser.close()


# ── VILA Client (TCP to desktop) ───────────────────────────────────

class VILAClient:
    """TCP client to communicate with desktop VILA detector server."""

    def __init__(self, host: str, port: int = 5555):
        self.host = host
        self.port = port
        self._sock = None
        self._connect()

    def _connect(self):
        """Connect to VILA server."""
        try:
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self._sock.settimeout(10.0)
            self._sock.connect((self.host, self.port))
            print(f"[VILA Client] Connected to {self.host}:{self.port}")
        except Exception as e:
            print(f"[VILA Client] Connection failed: {e}")
            self._sock = None

    def detect(self, image: np.ndarray, target: str) -> dict:
        """Send image + target to VILA server, get detection result."""
        if self._sock is None:
            self._connect()
            if self._sock is None:
                return {"found": False, "error": "Not connected"}

        try:
            # Encode image as JPEG
            _, jpeg = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 80])
            img_b64 = base64.b64encode(jpeg).decode('ascii')

            # Send request
            req = {"target": target, "image_base64": img_b64}
            data = json.dumps(req).encode('utf-8')
            self._sock.sendall(struct.pack(">I", len(data)) + data)

            # Receive response
            len_bytes = self._recv_exact(4)
            length = struct.unpack(">I", len_bytes)[0]
            resp_bytes = self._recv_exact(length)
            return json.loads(resp_bytes.decode('utf-8'))

        except (ConnectionError, socket.timeout, OSError) as e:
            print(f"[VILA Client] Error: {e}")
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


# ── Pixel to Goal conversion ───────────────────────────────────────

def pixel_to_goal(cx_norm: float, cy_norm: float, base_dist: float = 1.5):
    """Convert normalized bbox center to navigation goal.

    Args:
        cx_norm: normalized x (0=left, 1=right) → convert to [-1, 1]
        cy_norm: normalized y (0=top, 1=bottom) → convert to [-1, 1]
        base_dist: base forward distance in meters

    Returns:
        (goal_x, goal_y) in robot frame
    """
    # Normalize to [-1, 1]
    nx = cx_norm * 2 - 1   # -1(left) ~ +1(right)
    ny = cy_norm * 2 - 1   # -1(top) ~ +1(bottom)

    # Goal: forward distance reduced if target is near edges
    goal_x = base_dist * (1.0 - abs(ny) * 0.3)
    # Lateral offset (sign inverted: left in image = positive y)
    goal_y = -nx * base_dist * 0.5

    return goal_x, goal_y


# ── ROS2 Node ──────────────────────────────────────────────────────

class VisionTrackNode(Node):
    def __init__(self):
        super().__init__('vision_tracker')

        # Parameters
        self.declare_parameter('desktop_ip', '192.168.1.100')
        self.declare_parameter('desktop_port', 5555)
        self.declare_parameter('target', 'red cup')
        self.declare_parameter('openmv_port', '/dev/ttyACM1')
        self.declare_parameter('base_dist', 1.5)
        self.declare_parameter('track_hz', 2.0)

        desktop_ip = self.get_parameter('desktop_ip').value
        desktop_port = self.get_parameter('desktop_port').value
        self.target = self.get_parameter('target').value
        openmv_port = self.get_parameter('openmv_port').value
        self.base_dist = self.get_parameter('base_dist').value
        track_hz = self.get_parameter('track_hz').value

        # OpenMV camera
        self.get_logger().info(f'Opening OpenMV on {openmv_port}')
        self.cam = OpenMVCamera(openmv_port)

        # VILA client
        self.get_logger().info(f'Connecting to VILA server at {desktop_ip}:{desktop_port}')
        self.vila = VILAClient(desktop_ip, desktop_port)

        # Publisher
        self.goal_pub = self.create_publisher(PoseStamped, '/nav_goal', 10)

        # Subscriber for dynamic target switching
        self.create_subscription(String, '/target_name', self._target_cb, 10)

        # Tracking timer
        period = 1.0 / track_hz
        self.timer = self.create_timer(period, self._track_loop)

        self.get_logger().info(
            f'Vision tracker started. Target="{self.target}", '
            f'base_dist={self.base_dist}m, rate={track_hz}Hz')

    def _target_cb(self, msg: String):
        """Dynamic target switching via ROS2 topic."""
        new_target = msg.data.strip()
        if new_target:
            self.target = new_target
            self.get_logger().info(f'Target changed to: "{self.target}"')

    def _track_loop(self):
        """Main tracking loop: capture → detect → publish goal."""
        # Capture frame
        img = self.cam.read()
        if img is None:
            return

        # Send to VILA
        result = self.vila.detect(img, self.target)

        if not result.get("found"):
            self.get_logger().debug(f'Target "{self.target}" not found')
            return

        center = result.get("center")
        if center is None or len(center) < 2:
            return

        cx_norm, cy_norm = center[0], center[1]

        # Convert to navigation goal
        goal_x, goal_y = pixel_to_goal(cx_norm, cy_norm, self.base_dist)

        # Publish PoseStamped
        pose = PoseStamped()
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.header.frame_id = "base_link"
        pose.pose.position.x = goal_x
        pose.pose.position.y = goal_y
        pose.pose.position.z = 0.0
        pose.pose.orientation.w = 1.0

        self.goal_pub.publish(pose)
        self.get_logger().info(
            f'Target "{self.target}" at pixel({cx_norm:.2f},{cy_norm:.2f}) '
            f'→ goal({goal_x:.2f},{goal_y:.2f})')

    def destroy_node(self):
        self.cam.close()
        self.vila.close()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = VisionTrackNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
