#!/usr/bin/env python3
"""Waypoint navigation node for long-distance goals (100 sqm area).

Splits a long-distance goal into waypoints spaced ~0.5-0.8m apart,
then follows each waypoint using the trained RL model.

Subscribes: /scan (sensor_msgs/LaserScan), /nav_goal (geometry_msgs/PoseStamped)
Publishes:  /cmd_vel (geometry_msgs/Twist), /waypoints (visualization_msgs/MarkerArray)
"""
import math
import os
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import PoseStamped, Twist
from visualization_msgs.msg import Marker, MarkerArray

import onnxruntime as ort


class WaypointNavNode(Node):
    def __init__(self):
        super().__init__('waypoint_nav')

        # Parameters
        self.declare_parameter('model_path', os.path.expanduser('~/models/c26_ppo_actor.onnx'))
        self.declare_parameter('goal_x', 5.0)
        self.declare_parameter('goal_y', 5.0)
        # 速度上限与训练 env 一致 (train_ppo.py: linear_scale=0.8, angular_scale=2.0)
        self.declare_parameter('max_linear_vel', 0.8)
        self.declare_parameter('max_angular_vel', 2.0)
        self.declare_parameter('arrive_dist', 0.3)
        self.declare_parameter('num_rays', 60)
        self.declare_parameter('waypoint_spacing', 0.6)  # meters between waypoints
        self.declare_parameter('waypoint_arrive_dist', 0.35)  # switch to next waypoint

        model_path = self.get_parameter('model_path').value
        self.final_goal_x = self.get_parameter('goal_x').value
        self.final_goal_y = self.get_parameter('goal_y').value
        self.max_v = self.get_parameter('max_linear_vel').value
        self.max_w = self.get_parameter('max_angular_vel').value
        self.arrive_dist = self.get_parameter('arrive_dist').value
        self.num_rays = self.get_parameter('num_rays').value
        self.wp_spacing = self.get_parameter('waypoint_spacing').value
        self.wp_arrive_dist = self.get_parameter('waypoint_arrive_dist').value

        # Load ONNX model
        self.sess = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
        self.input_name = self.sess.get_inputs()[0].name
        self.get_logger().info(f'Model loaded: {model_path}')

        # ONNX 模型已内嵌归一化
        self.get_logger().info(f'Model loaded: {model_path} (normalization baked in)')

        # Robot state (dead reckoning)
        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0
        self.vx = 0.0
        self.vy = 0.0
        self.wz = 0.0
        self.last_time = self.get_clock().now()

        # Waypoints
        self.waypoints = []
        self.current_wp_idx = 0
        self.arrived_final = False

        # LiDAR
        self.latest_scan = None

        # Subscribers
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT,
                         durability=DurabilityPolicy.VOLATILE)
        self.create_subscription(LaserScan, '/scan', self._scan_cb, qos)
        self.create_subscription(PoseStamped, '/nav_goal', self._goal_cb, 10)

        # Publishers
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.wp_pub = self.create_publisher(MarkerArray, '/waypoints', 10)

        # Generate initial waypoints
        self._generate_waypoints()

        # Control timer (20Hz)
        self.timer = self.create_timer(0.05, self._control_loop)
        self.get_logger().info(
            f'Waypoint nav started. Final goal=({self.final_goal_x:.1f}, {self.final_goal_y:.1f}), '
            f'{len(self.waypoints)} waypoints')

    def _generate_waypoints(self):
        """Generate waypoints from current position to final goal."""
        dx = self.final_goal_x - self.x
        dy = self.final_goal_y - self.y
        total_dist = math.sqrt(dx**2 + dy**2)

        if total_dist < self.wp_spacing:
            self.waypoints = [(self.final_goal_x, self.final_goal_y)]
        else:
            n_wp = max(2, int(total_dist / self.wp_spacing) + 1)
            self.waypoints = []
            for i in range(1, n_wp + 1):
                t = min(1.0, i / n_wp)
                wx = self.x + dx * t
                wy = self.y + dy * t
                self.waypoints.append((wx, wy))
            # Ensure last waypoint is exactly the goal
            self.waypoints[-1] = (self.final_goal_x, self.final_goal_y)

        self.current_wp_idx = 0
        self.arrived_final = False
        self._publish_waypoints()

    def _publish_waypoints(self):
        """Publish waypoints as markers for RViz."""
        markers = MarkerArray()
        for i, (wx, wy) in enumerate(self.waypoints):
            m = Marker()
            m.header.frame_id = 'map'
            m.header.stamp = self.get_clock().now().to_msg()
            m.ns = 'waypoints'
            m.id = i
            m.type = Marker.SPHERE
            m.action = Marker.ADD
            m.pose.position.x = wx
            m.pose.position.y = wy
            m.pose.position.z = 0.1
            m.scale.x = 0.15
            m.scale.y = 0.15
            m.scale.z = 0.15
            m.color.a = 1.0
            if i == len(self.waypoints) - 1:
                m.color.r = 1.0  # final goal = red
            else:
                m.color.g = 1.0  # intermediate = green
            markers.markers.append(m)

        # Delete extra markers
        for i in range(len(self.waypoints), 50):
            m = Marker()
            m.header.frame_id = 'map'
            m.ns = 'waypoints'
            m.id = i
            m.action = Marker.DELETE
            markers.markers.append(m)

        self.wp_pub.publish(markers)

    def _goal_cb(self, msg: PoseStamped):
        """Update final goal and regenerate waypoints."""
        self.final_goal_x = msg.pose.position.x
        self.final_goal_y = msg.pose.position.y
        self._generate_waypoints()
        self.get_logger().info(
            f'New goal: ({self.final_goal_x:.2f}, {self.final_goal_y:.2f}), '
            f'{len(self.waypoints)} waypoints')

    def _scan_cb(self, msg: LaserScan):
        self.latest_scan = msg

    def _resample_lidar(self, msg):
        ranges = np.array(msg.ranges, dtype=np.float32)
        ranges[np.isinf(ranges) | np.isnan(ranges)] = 10.0
        ranges = np.clip(ranges, 0.0, 10.0)
        n = len(ranges)
        if n == self.num_rays:
            return ranges
        indices = np.linspace(0, n - 1, self.num_rays).astype(int)
        return ranges[indices]

    def _get_obs(self, goal_x, goal_y):
        """Build observation for a specific waypoint goal."""
        if self.latest_scan is None:
            return None

        lidar = self._resample_lidar(self.latest_scan)
        gdx = goal_x - self.x
        gdy = goal_y - self.y
        gdist = math.sqrt(gdx**2 + gdy**2)

        # heading_err（和训练环境一致）
        goal_yaw = math.atan2(gdy, gdx)
        heading_err = math.atan2(
            math.sin(goal_yaw - self.yaw),
            math.cos(goal_yaw - self.yaw)
        )

        proprio = np.array([
            self.x, self.y, self.yaw,
            self.vx, self.vy, self.wz,
            gdx, gdy, gdist,
            heading_err,
        ], dtype=np.float32)

        obs = np.concatenate([lidar, proprio])
        # ONNX 模型已内嵌归一化，直接返回原始 obs
        return obs

    def _control_loop(self):
        now = self.get_clock().now()
        dt = (now - self.last_time).nanoseconds / 1e9
        self.last_time = now
        if dt <= 0 or dt > 1.0:
            return

        # Dead reckoning
        self.x += self.vx * math.cos(self.yaw) * dt
        self.y += self.vx * math.sin(self.yaw) * dt
        self.yaw += self.wz * dt

        # Check final arrival
        final_dist = math.sqrt((self.final_goal_x - self.x)**2 +
                               (self.final_goal_y - self.y)**2)
        if final_dist < self.arrive_dist:
            if not self.arrived_final:
                cmd = Twist()
                self.cmd_pub.publish(cmd)
                self.arrived_final = True
                self.get_logger().info(f'Final goal reached! dist={final_dist:.2f}m')
            return

        # Get current waypoint
        if self.current_wp_idx >= len(self.waypoints):
            self.current_wp_idx = len(self.waypoints) - 1

        wp_x, wp_y = self.waypoints[self.current_wp_idx]
        wp_dist = math.sqrt((wp_x - self.x)**2 + (wp_y - self.y)**2)

        # Advance to next waypoint if close enough
        if wp_dist < self.wp_arrive_dist and self.current_wp_idx < len(self.waypoints) - 1:
            self.current_wp_idx += 1
            wp_x, wp_y = self.waypoints[self.current_wp_idx]
            wp_dist = math.sqrt((wp_x - self.x)**2 + (wp_y - self.y)**2)
            self.get_logger().info(
                f'Waypoint {self.current_wp_idx}/{len(self.waypoints)-1}: '
                f'({wp_x:.2f}, {wp_y:.2f}), dist={wp_dist:.2f}m')

        # Get observation and run model
        obs = self._get_obs(wp_x, wp_y)
        if obs is None:
            return

        obs_batch = obs.reshape(1, -1).astype(np.float32)
        action = self.sess.run(None, {self.input_name: obs_batch})[0]
        act = action.flatten()

        cmd = Twist()
        cmd.linear.x = float(np.clip(act[0], -1.0, 1.0)) * self.max_v
        cmd.angular.z = float(np.clip(act[2], -1.0, 1.0)) * self.max_w
        self.cmd_pub.publish(cmd)

        self.vx = cmd.linear.x
        self.wz = cmd.angular.z


def main(args=None):
    rclpy.init(args=args)
    node = WaypointNavNode()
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
