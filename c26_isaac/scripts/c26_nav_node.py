#!/usr/bin/env python3
"""C26 Navigation Node (ROS2) — Worker-only, ONNX baked normalization.

ONNX input (70D), raw sensor values, normalization baked in:
  [0:60]   lidar — raw 0-10m
  [60:62]  robot_x, robot_y — raw meters
  [62]     yaw — raw radians
  [63:65]  vx, vy — raw m/s
  [65]     omega — raw rad/s
  [66:68]  gdx, gdy, gdist — raw meters
  [69]     heading_err — raw radians

Subscribes: /scan (sensor_msgs/LaserScan)
Publishes:  /cmd_vel (geometry_msgs/Twist)
"""
import math
import numpy as np
import onnxruntime as ort

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from std_msgs.msg import Float32MultiArray

from navigation_optimization.pose_guard import PoseJumpGuard


class C26NavNode(Node):
    NUM_RAYS = 60
    MAX_RANGE = 10.0
    OBS_DIM = 70
    # 动作缩放与训练 env 一致 (train_ppo.py: linear_scale=0.8, angular_scale=2.0)
    ACTION_SCALE_V = 0.8
    ACTION_SCALE_W = 2.0
    WAYPOINT_DIST = 0.4
    ARRIVAL_THRESH = 0.25
    CONTROL_HZ = 20

    def __init__(self):
        super().__init__("c26_nav")

        model_path = self.declare_parameter("model_path", "c26_ppo_final.onnx").value
        self.session = ort.InferenceSession(model_path)
        input_meta = self.session.get_inputs()[0]
        self.get_logger().info(f"Model loaded: {model_path}, input: {input_meta.name} {input_meta.shape}")

        self.goal_x = self.declare_parameter("goal_x", 2.0).value
        self.goal_y = self.declare_parameter("goal_y", 0.0).value
        self.get_logger().info(f"Goal: ({self.goal_x}, {self.goal_y})")

        self.lidar = np.zeros(self.NUM_RAYS, dtype=np.float32)
        self.robot_x = 0.0
        self.robot_y = 0.0
        self.robot_yaw = 0.0
        self.vx = 0.0
        self.vy = 0.0
        self.omega = 0.0
        self.lidar_ready = False

        self.waypoints = []
        self.current_wp_idx = 0
        self.wp_steps = 0
        self.max_wp_steps = 400
        self.goal_reached = False
        self.pose_guard = PoseJumpGuard()
        self.pose_fault = None
        self.odom_received = False

        self.create_subscription(LaserScan, "/scan", self._scan_cb, 10)
        self.create_subscription(Odometry, "/odom", self._odom_cb, 10)
        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.debug_pub = self.create_publisher(Float32MultiArray, "/nav_debug", 10)
        self.timer = self.create_timer(1.0 / self.CONTROL_HZ, self._control_loop)
        self.get_logger().info("C26 Nav Node started (70D obs, ONNX baked normalization)")

    def _scan_cb(self, msg: LaserScan):
        """Store raw LiDAR (0-10m). Normalization is baked into ONNX."""
        ranges = np.array(msg.ranges, dtype=np.float32)
        ranges = np.nan_to_num(ranges, nan=self.MAX_RANGE, posinf=self.MAX_RANGE, neginf=0.0)
        ranges = np.clip(ranges, 0.0, self.MAX_RANGE)
        if len(ranges) != self.NUM_RAYS:
            indices = np.linspace(0, len(ranges) - 1, self.NUM_RAYS, dtype=int)
            ranges = ranges[indices]
        self.lidar = ranges
        self.lidar_ready = True

    def _odom_cb(self, msg: Odometry):
        px = msg.pose.pose.position.x
        py = msg.pose.pose.position.y
        hdr = getattr(msg, "header", None)
        if hdr is not None and hasattr(hdr, "stamp"):
            stamp_s = float(hdr.stamp.sec) + float(hdr.stamp.nanosec) * 1e-9
        else:
            stamp_s = self.get_clock().now().nanoseconds / 1e9
        ok, reason = self.pose_guard.check(px, py, stamp_s)
        if not ok:
            self.pose_fault = reason
            self.stop()
            self.get_logger().error(f"Localization jump latched stop: {reason}")
            return
        self.robot_x = px
        self.robot_y = py
        q = msg.pose.pose.orientation
        self.robot_yaw = math.atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z),
        )
        self.odom_received = True

    def build_obs(self, goal_x: float, goal_y: float) -> np.ndarray:
        """Build 70D observation with raw (un-normalized) values."""
        dx = goal_x - self.robot_x
        dy = goal_y - self.robot_y
        dist = math.sqrt(dx**2 + dy**2)
        goal_yaw = math.atan2(dy, dx)
        heading_err = math.atan2(
            math.sin(goal_yaw - self.robot_yaw),
            math.cos(goal_yaw - self.robot_yaw)
        )
        obs = np.zeros(self.OBS_DIM, dtype=np.float32)
        obs[0:60] = self.lidar
        obs[60] = self.robot_x
        obs[61] = self.robot_y
        obs[62] = self.robot_yaw
        obs[63] = self.vx
        obs[64] = self.vy
        obs[65] = self.omega
        obs[66] = dx
        obs[67] = dy
        obs[68] = dist
        obs[69] = heading_err
        return obs

    def predict(self, obs: np.ndarray) -> np.ndarray:
        obs_batch = obs.reshape(1, -1)
        result = self.session.run(None, {"observation": obs_batch})
        return np.clip(result[0][0], -1.0, 1.0)

    def set_goal(self, x: float, y: float):
        self.goal_x = x
        self.goal_y = y
        self.goal_reached = False
        self._generate_waypoints()

    def stop(self):
        self.cmd_pub.publish(Twist())

    def _generate_waypoints(self):
        dx = self.goal_x - self.robot_x
        dy = self.goal_y - self.robot_y
        dist = math.sqrt(dx**2 + dy**2)
        if dist < self.ARRIVAL_THRESH:
            self.waypoints = []
            self.goal_reached = True
            return
        num_wps = max(1, int(dist / self.WAYPOINT_DIST))
        self.waypoints = []
        for i in range(1, num_wps + 1):
            t = min(i * self.WAYPOINT_DIST, dist) / dist
            wx = self.robot_x + t * dx
            wy = self.robot_y + t * dy
            self.waypoints.append((wx, wy))
        self.current_wp_idx = 0
        self.wp_steps = 0
        self.get_logger().info(f"Generated {len(self.waypoints)} waypoints to ({self.goal_x:.2f}, {self.goal_y:.2f})")

    def _control_loop(self):
        if self.pose_guard.latched:
            self.stop()
            return
        if not self.lidar_ready:
            return
        if not self.waypoints and not self.goal_reached:
            self._generate_waypoints()
            if not self.waypoints:
                self.cmd_pub.publish(Twist())
                self.goal_reached = True
                return
        if self.goal_reached or not self.waypoints:
            return

        wp = self.waypoints[self.current_wp_idx]
        obs = self.build_obs(wp[0], wp[1])
        action = self.predict(obs)

        cmd = Twist()
        cmd.linear.x = float(action[0]) * self.ACTION_SCALE_V
        cmd.linear.y = float(action[1]) * self.ACTION_SCALE_V
        cmd.angular.z = float(action[2]) * self.ACTION_SCALE_W
        self.cmd_pub.publish(cmd)

        self.vx = cmd.linear.x
        self.vy = cmd.linear.y
        self.omega = cmd.angular.z
        dt = 1.0 / self.CONTROL_HZ
        cos_yaw = math.cos(self.robot_yaw)
        sin_yaw = math.sin(self.robot_yaw)
        self.robot_x += (self.vx * cos_yaw - self.vy * sin_yaw) * dt
        self.robot_y += (self.vx * sin_yaw + self.vy * cos_yaw) * dt
        self.robot_yaw += self.omega * dt

        wp_dist = math.sqrt((self.robot_x - wp[0])**2 + (self.robot_y - wp[1])**2)
        self.wp_steps += 1
        if wp_dist < self.ARRIVAL_THRESH or self.wp_steps > self.max_wp_steps:
            self.current_wp_idx += 1
            self.wp_steps = 0
            if self.current_wp_idx >= len(self.waypoints):
                self.get_logger().info("Goal reached!")
                self.cmd_pub.publish(Twist())
                self.waypoints = []
                self.goal_reached = True
                return
            self.get_logger().info(f"Waypoint {self.current_wp_idx}/{len(self.waypoints)}")

        dbg = Float32MultiArray()
        dbg.data = [float(self.robot_x), float(self.robot_y), float(self.robot_yaw),
                     float(action[0]), float(action[1]), float(action[2])]
        self.debug_pub.publish(dbg)

    def get_robot_pos(self) -> tuple:
        return self.robot_x, self.robot_y, self.robot_yaw


def main():
    rclpy.init()
    node = C26NavNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
