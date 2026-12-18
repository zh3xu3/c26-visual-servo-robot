#!/usr/bin/env python3
"""ROS2 hierarchical navigation node: Manager (GRU) + Worker.

Manager outputs subgoal every K steps; Worker executes toward subgoal.

Subscribes: /scan (LaserScan), /nav_goal (PoseStamped), /odom (Odometry)
Publishes:  /cmd_vel (Twist), /nav_arrived (Bool)
"""
import math
import os
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry
from std_msgs.msg import Bool

import onnxruntime as ort

from navigation_optimization.pose_guard import PoseJumpGuard


class HierarchicalNavNode(Node):
    def __init__(self):
        super().__init__('hierarchical_nav')

        self.declare_parameter('manager_model', os.path.expanduser('~/models/manager_ppo_actor.onnx'))
        self.declare_parameter('worker_model', os.path.expanduser('~/models/c26_ppo_actor.onnx'))
        self.declare_parameter('goal_x', 2.0)
        self.declare_parameter('goal_y', 0.0)
        # 速度上限与训练 env 一致 (train_ppo.py: linear_scale=0.8, angular_scale=2.0)
        self.declare_parameter('max_linear_vel', 0.8)
        self.declare_parameter('max_angular_vel', 2.0)
        self.declare_parameter('arrive_dist', 0.3)
        self.declare_parameter('dynamic_goal', True)
        self.declare_parameter('subgoal_interval', 35)
        self.declare_parameter('subgoal_scale', 0.4)
        self.declare_parameter('num_rays', 60)

        manager_path = self.get_parameter('manager_model').value
        worker_path = self.get_parameter('worker_model').value
        self.goal_x = self.get_parameter('goal_x').value
        self.goal_y = self.get_parameter('goal_y').value
        self.max_v = self.get_parameter('max_linear_vel').value
        self.max_w = self.get_parameter('max_angular_vel').value
        self.arrive_dist = self.get_parameter('arrive_dist').value
        self.dynamic_goal = self.get_parameter('dynamic_goal').value
        self.K = self.get_parameter('subgoal_interval').value
        self.subgoal_scale = self.get_parameter('subgoal_scale').value
        self.num_rays = self.get_parameter('num_rays').value

        self.arrived = False

        # Constants
        self.proprio_dim = 6
        self.goal_dim = 12
        self.obs_dim = 78
        self.obs_dim_worker = 70
        self.gru_hidden = 128

        # Load ONNX models
        self.mgr_sess = ort.InferenceSession(manager_path, providers=['CPUExecutionProvider'])
        self.wkr_sess = ort.InferenceSession(worker_path, providers=['CPUExecutionProvider'])
        self.get_logger().info(f'Manager loaded: {manager_path}')
        self.get_logger().info(f'Worker loaded: {worker_path}')

        # GRU hidden state (Manager is recurrent)
        self.hidden = np.zeros((1, 1, self.gru_hidden), dtype=np.float32)

        # Subgoal state
        self.subgoal_abs = None
        self.subgoal_steps = 0
        self.goal_abs = np.array([self.goal_x, self.goal_y], dtype=np.float32)

        # Robot state (from /odom or dead reckoning fallback)
        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0
        self.vx = 0.0
        self.vy = 0.0
        self.wz = 0.0
        self.last_time = self.get_clock().now()
        self.odom_received = False
        self.pose_guard = PoseJumpGuard()
        self.pose_fault = None

        # LiDAR
        self.latest_scan = None

        # Subscribers
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT,
                         durability=DurabilityPolicy.VOLATILE)
        self.create_subscription(LaserScan, '/scan', self._scan_cb, qos)
        self.create_subscription(Odometry, '/odom', self._odom_cb, qos)
        if self.dynamic_goal:
            self.create_subscription(PoseStamped, '/nav_goal', self._goal_cb, 10)

        # Publishers
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.arrived_pub = self.create_publisher(Bool, '/nav_arrived', 10)

        # Control timer (20Hz)
        self.timer = self.create_timer(0.05, self._control_loop)
        self.get_logger().info(
            f'Hierarchical nav started. Goal=({self.goal_x:.1f}, {self.goal_y:.1f}), '
            f'K={self.K}, scale={self.subgoal_scale}m')

    def _scan_cb(self, msg: LaserScan):
        self.latest_scan = msg

    def _odom_cb(self, msg: Odometry):
        px = msg.pose.pose.position.x
        py = msg.pose.pose.position.y
        hdr = getattr(msg, 'header', None)
        if hdr is not None and hasattr(hdr, 'stamp'):
            stamp_s = float(hdr.stamp.sec) + float(hdr.stamp.nanosec) * 1e-9
        else:
            stamp_s = self.get_clock().now().nanoseconds / 1e9
        ok, reason = self.pose_guard.check(px, py, stamp_s)
        if not ok:
            self.pose_fault = reason
            self.cmd_pub.publish(Twist())
            self.get_logger().error(f'Localization jump latched stop: {reason}')
            return
        self.x = px
        self.y = py
        q = msg.pose.pose.orientation
        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        self.yaw = math.atan2(siny_cosp, cosy_cosp)
        self.vx = msg.twist.twist.linear.x
        self.vy = msg.twist.twist.linear.y
        self.wz = msg.twist.twist.angular.z
        self.odom_received = True

    def _goal_cb(self, msg: PoseStamped):
        self.goal_x = msg.pose.position.x
        self.goal_y = msg.pose.position.y
        self.goal_abs = np.array([self.goal_x, self.goal_y], dtype=np.float32)
        self.arrived = False
        self.subgoal_abs = None
        self.subgoal_steps = 0
        self.hidden = np.zeros((1, 1, self.gru_hidden), dtype=np.float32)
        self.get_logger().info(f'New goal: ({self.goal_x:.2f}, {self.goal_y:.2f})')

    def _resample_lidar(self, msg):
        ranges = np.array(msg.ranges, dtype=np.float32)
        ranges[np.isinf(ranges) | np.isnan(ranges)] = 10.0
        ranges = np.clip(ranges, 0.0, 10.0)
        n = len(ranges)
        if n == self.num_rays:
            return ranges
        indices = np.linspace(0, n - 1, self.num_rays).astype(int)
        return ranges[indices]

    def _build_manager_obs(self, lidar, goal_rel):
        """Build Manager observation (78 dims).
        Normalization matches hierarchical_nav_env._append_goal_dist + env._normalize_obs:
          0-59:  lidar /10*2-1 (env norm, [-1,1])
          60-61: x,y /5.0      (env norm, pos)
          62:    yaw /pi       (env norm)
          63-64: vx,vy /1.5    (env norm, vel)
          65:    wz /3.0       (env norm, ang_vel)
          66-68: gdx,gdy,gdist /5.0 (env norm, goal)
          69:    heading_err   (raw, NOT normalized by env)
          70:    goal_dist /10.0
          71-72: goal_dir (unit vector)
          73:    subgoal_dist /10.0
          74-75: subgoal_dir (unit vector)
          76-77: waypoint (dx,dy /5.0, fallback=goal_rel/5.0)
        """
        gdist = float(np.linalg.norm(goal_rel))
        if gdist < 1e-6:
            goal_dir = np.array([1.0, 0.0], dtype=np.float32)
        else:
            goal_dir = (goal_rel / gdist).astype(np.float32)

        # Subgoal info: use goal as fallback if no subgoal yet
        if self.subgoal_abs is not None:
            subgoal_rel = self.subgoal_abs - np.array([self.x, self.y])
            subgoal_dist = float(np.linalg.norm(subgoal_rel))
            if subgoal_dist < 1e-6:
                subgoal_dir = goal_dir.copy()
            else:
                subgoal_dir = (subgoal_rel / subgoal_dist).astype(np.float32)
        else:
            subgoal_rel = goal_rel.copy()
            subgoal_dist = gdist
            subgoal_dir = goal_dir.copy()

        goal_yaw = math.atan2(goal_rel[1], goal_rel[0])
        heading_err = math.atan2(
            math.sin(goal_yaw - self.yaw),
            math.cos(goal_yaw - self.yaw)
        )

        obs = np.zeros(self.obs_dim, dtype=np.float32)
        obs[0:60] = lidar / 10.0 * 2.0 - 1.0                 # lidar → [-1,1]
        obs[60:62] = np.array([self.x, self.y]) / 5.0         # pos
        obs[62] = self.yaw / 3.14159265                       # yaw
        obs[63:65] = np.array([self.vx, self.vy]) / 1.5       # vel
        obs[65] = self.wz / 3.0                                # ang_vel
        obs[66:68] = (goal_rel / 5.0).astype(np.float32)       # gdx, gdy
        obs[68] = gdist / 5.0                                  # gdist (env norm)
        obs[69] = heading_err                                  # heading_err (raw, NOT normalized)
        obs[70] = gdist / 10.0                                 # goal_dist_norm
        obs[71:73] = goal_dir                                  # goal_dir
        obs[73] = subgoal_dist / 10.0                          # subgoal_dist_norm
        obs[74:76] = subgoal_dir                               # subgoal_dir
        obs[76:78] = (goal_rel / 5.0).astype(np.float32)       # waypoint fallback
        return obs

    def _build_worker_obs(self, lidar, target_rel):
        """Build Worker observation (70 dims) — RAW values, ONNX has baked norm."""
        gdist = float(np.linalg.norm(target_rel))
        goal_yaw = math.atan2(target_rel[1], target_rel[0])
        heading_err = math.atan2(
            math.sin(goal_yaw - self.yaw),
            math.cos(goal_yaw - self.yaw)
        )
        obs = np.zeros(self.obs_dim_worker, dtype=np.float32)
        obs[0:60] = lidar
        obs[60:62] = np.array([self.x, self.y])
        obs[62] = self.yaw
        obs[63:65] = np.array([self.vx, self.vy])
        obs[65] = self.wz
        obs[66:68] = target_rel.astype(np.float32)
        obs[68] = gdist
        obs[69] = heading_err
        return obs

    def _control_loop(self):
        if self.pose_guard.latched:
            self.cmd_pub.publish(Twist())
            return
        now = self.get_clock().now()
        dt = (now - self.last_time).nanoseconds / 1e9
        self.last_time = now
        if dt <= 0 or dt > 1.0:
            return

        # Dead reckoning fallback (if /odom not available)
        if not self.odom_received:
            self.x += (self.vx * math.cos(self.yaw) - self.vy * math.sin(self.yaw)) * dt
            self.y += (self.vx * math.sin(self.yaw) + self.vy * math.cos(self.yaw)) * dt
            self.yaw += self.wz * dt
            self.yaw = math.atan2(math.sin(self.yaw), math.cos(self.yaw))

        # Check arrival at final goal
        goal_rel = np.array([self.goal_x - self.x, self.goal_y - self.y], dtype=np.float32)
        gdist = float(np.linalg.norm(goal_rel))
        if gdist < self.arrive_dist:
            if not self.arrived:
                cmd = Twist()
                self.cmd_pub.publish(cmd)
                self.arrived = True
                msg = Bool()
                msg.data = True
                self.arrived_pub.publish(msg)
                self.get_logger().info(f'Arrived at goal! dist={gdist:.2f}m')
            return

        if self.latest_scan is None:
            return

        lidar = self._resample_lidar(self.latest_scan)

        # === Manager: update subgoal every K steps ===
        self.subgoal_steps += 1
        if self.subgoal_abs is None or self.subgoal_steps >= self.K:
            obs_mgr = self._build_manager_obs(lidar, goal_rel).reshape(1, -1).astype(np.float32)
            mgr_out = self.mgr_sess.run(
                ['action', 'hidden_out'],
                {'obs': obs_mgr, 'hidden_in': self.hidden}
            )
            action_mgr = mgr_out[0][0]
            self.hidden = mgr_out[1]

            # Convert Manager action to absolute subgoal (matches hier_env step logic)
            goal_unit = goal_rel / (gdist + 1e-6)
            action_norm = float(np.linalg.norm(action_mgr)) + 1e-6
            action_unit = action_mgr / action_norm
            blended_dir = 0.3 * action_unit + 0.7 * goal_unit
            blended_dir = blended_dir / (np.linalg.norm(blended_dir) + 1e-6)

            action_delta = action_mgr * self.subgoal_scale
            action_dist = float(np.linalg.norm(action_delta))
            subgoal_dist = np.clip(action_dist, 0.35, gdist * 0.8)
            subgoal_delta = blended_dir * subgoal_dist

            self.subgoal_abs = np.array([self.x, self.y], dtype=np.float32) + subgoal_delta
            self.subgoal_steps = 0

        # === Worker: execute toward subgoal ===
        if self.subgoal_abs is None:
            return

        subgoal_rel = self.subgoal_abs - np.array([self.x, self.y], dtype=np.float32)
        obs_wkr = self._build_worker_obs(lidar, subgoal_rel).reshape(1, -1).astype(np.float32)
        action_wkr = self.wkr_sess.run(None, {'obs': obs_wkr})[0][0]

        cmd = Twist()
        cmd.linear.x = float(np.clip(action_wkr[0], -1.0, 1.0)) * self.max_v
        cmd.linear.y = float(np.clip(action_wkr[1], -1.0, 1.0)) * self.max_v
        cmd.angular.z = float(np.clip(action_wkr[2], -1.0, 1.0)) * self.max_w
        self.cmd_pub.publish(cmd)

        self.vx = cmd.linear.x
        self.vy = cmd.linear.y
        self.wz = cmd.angular.z

        self.get_logger().debug(
            f'dist={gdist:.2f} subgoal=({self.subgoal_abs[0]:.2f},{self.subgoal_abs[1]:.2f}) '
            f'act=[{action_wkr[0]:.2f},{action_wkr[1]:.2f},{action_wkr[2]:.2f}]')


def main(args=None):
    rclpy.init(args=args)
    node = HierarchicalNavNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        cmd = Twist()
        node.cmd_pub.publish(cmd)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
