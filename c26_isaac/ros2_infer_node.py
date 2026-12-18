#!/usr/bin/env python3
"""ROS2 inference node: LiDAR navigation with trained PPO model.

Subscribes: /scan (sensor_msgs/LaserScan), /nav_goal (geometry_msgs/PoseStamped)
Publishes:  /cmd_vel (geometry_msgs/Twist)
"""
import math
import os
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import PoseStamped, Twist

import onnxruntime as ort


class NavInferNode(Node):
    def __init__(self):
        super().__init__('nav_infer')

        # Parameters
        self.declare_parameter('model_path', os.path.expanduser('~/models/c26_ppo_actor.onnx'))
        self.declare_parameter('goal_x', 2.0)
        self.declare_parameter('goal_y', 0.0)
        self.declare_parameter('max_linear_vel', 0.5)
        self.declare_parameter('max_angular_vel', 1.0)
        self.declare_parameter('arrive_dist', 0.3)
        self.declare_parameter('num_rays', 60)
        self.declare_parameter('dynamic_goal', True)

        model_path = self.get_parameter('model_path').value
        self.goal_x = self.get_parameter('goal_x').value
        self.goal_y = self.get_parameter('goal_y').value
        self.max_v = self.get_parameter('max_linear_vel').value
        self.max_w = self.get_parameter('max_angular_vel').value
        self.arrive_dist = self.get_parameter('arrive_dist').value
        self.num_rays = self.get_parameter('num_rays').value
        self.dynamic_goal = self.get_parameter('dynamic_goal').value

        # Goal arrived state
        self.arrived = False

        # Load ONNX model
        self.sess = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
        self.input_name = self.sess.get_inputs()[0].name
        self.get_logger().info(f'Model loaded: {model_path}')

        # Load preprocessor stats
        stats_dir = os.path.dirname(model_path)
        mean_path = os.path.join(stats_dir, 'obs_mean.npy')
        var_path = os.path.join(stats_dir, 'obs_var.npy')
        if os.path.exists(mean_path) and os.path.exists(var_path):
            self.obs_mean = np.load(mean_path).astype(np.float32)
            self.obs_var = np.load(var_path).astype(np.float32)
            self.get_logger().info('Loaded preprocessor stats')
        else:
            self.obs_mean = np.zeros(69, dtype=np.float32)
            self.obs_var = np.ones(69, dtype=np.float32)
            self.get_logger().warn('No preprocessor stats found, using raw obs')

        # Robot state (dead reckoning)
        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0
        self.vx = 0.0
        self.vy = 0.0
        self.wz = 0.0
        self.last_time = self.get_clock().now()

        # LiDAR scan
        self.latest_scan = None

        # Subscribers
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT,
                         durability=DurabilityPolicy.VOLATILE)
        self.create_subscription(LaserScan, '/scan', self._scan_cb, qos)
        if self.dynamic_goal:
            self.create_subscription(PoseStamped, '/nav_goal', self._goal_cb, 10)

        # Publisher
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)

        # Control timer (20Hz)
        self.timer = self.create_timer(0.05, self._control_loop)
        self.get_logger().info(
            f'Nav infer started. Goal=({self.goal_x:.1f}, {self.goal_y:.1f}), '
            f'num_rays={self.num_rays}, dynamic_goal={self.dynamic_goal}')

    def _scan_cb(self, msg: LaserScan):
        self.latest_scan = msg

    def _goal_cb(self, msg: PoseStamped):
        """Update goal from /nav_goal topic (dynamic goal)."""
        self.goal_x = msg.pose.position.x
        self.goal_y = msg.pose.position.y
        self.arrived = False
        self.get_logger().info(
            f'New goal: ({self.goal_x:.2f}, {self.goal_y:.2f})')

    def _resample_lidar(self, msg):
        """Resample LaserScan to fixed num_rays."""
        ranges = np.array(msg.ranges, dtype=np.float32)
        # Replace inf/nan with max_range
        ranges[np.isinf(ranges) | np.isnan(ranges)] = 10.0
        ranges = np.clip(ranges, 0.0, 10.0)

        n = len(ranges)
        if n == self.num_rays:
            return ranges
        # Linear resample
        indices = np.linspace(0, n - 1, self.num_rays).astype(int)
        return ranges[indices]

    def _get_obs(self):
        """Build observation vector: [lidar(60), x, y, yaw, vx, vy, wz, gdx, gdy, gdist]."""
        if self.latest_scan is None:
            return None

        lidar = self._resample_lidar(self.latest_scan)

        # Goal relative (in world frame for now; ideally robot frame)
        gdx = self.goal_x - self.x
        gdy = self.goal_y - self.y
        gdist = math.sqrt(gdx**2 + gdy**2)

        proprio = np.array([
            self.x, self.y, self.yaw,
            self.vx, self.vy, self.wz,
            gdx, gdy, gdist,
        ], dtype=np.float32)

        obs = np.concatenate([lidar, proprio])

        # Normalize with preprocessor stats
        obs_norm = (obs - self.obs_mean) / (np.sqrt(self.obs_var) + 1e-8)
        return obs_norm

    def _control_loop(self):
        now = self.get_clock().now()
        dt = (now - self.last_time).nanoseconds / 1e9
        self.last_time = now
        if dt <= 0 or dt > 1.0:
            return

        # Dead reckoning update
        self.x += self.vx * math.cos(self.yaw) * dt
        self.y += self.vx * math.sin(self.yaw) * dt
        self.yaw += self.wz * dt

        # Check arrival
        gdist = math.sqrt((self.goal_x - self.x)**2 + (self.goal_y - self.y)**2)
        if gdist < self.arrive_dist:
            if not self.arrived:
                cmd = Twist()
                self.cmd_pub.publish(cmd)
                self.arrived = True
                self.get_logger().info(f'Arrived! dist={gdist:.2f}m')
            return

        # Get observation
        obs = self._get_obs()
        if obs is None:
            return

        # Run model
        obs_batch = obs.reshape(1, -1).astype(np.float32)
        action = self.sess.run(None, {self.input_name: obs_batch})[0]
        act = action.flatten()

        # Map action to cmd_vel
        # action[0] -> vx, action[1] -> vy (differential drive ignores vy), action[2] -> wz
        cmd = Twist()
        cmd.linear.x = float(np.clip(act[0], -1.0, 1.0)) * self.max_v
        cmd.angular.z = float(np.clip(act[2], -1.0, 1.0)) * self.max_w
        self.cmd_pub.publish(cmd)

        self.vx = cmd.linear.x
        self.wz = cmd.angular.z

        self.get_logger().debug(
            f'dist={gdist:.2f} act=[{act[0]:.2f},{act[1]:.2f},{act[2]:.2f}] '
            f'cmd=({cmd.linear.x:.2f}, {cmd.angular.z:.2f})')


def main(args=None):
    rclpy.init(args=args)
    node = NavInferNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        # Stop on exit
        cmd = Twist()
        node.cmd_pub.publish(cmd)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
