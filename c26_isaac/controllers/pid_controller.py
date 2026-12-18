#!/usr/bin/env python3
"""PID controller for robot navigation."""
import numpy as np
import math


class PIDController:
    """PID controller for steering and speed control."""

    def __init__(self, kp=2.0, ki=0.0, kd=0.5, max_output=1.0, min_output=-1.0):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.max_output = max_output
        self.min_output = min_output

        self.prev_error = 0.0
        self.integral = 0.0
        self.integral_limit = 10.0  # anti-windup

    def compute(self, error, dt=0.05):
        """Compute PID output."""
        # Proportional
        p_term = self.kp * error

        # Integral with anti-windup
        self.integral += error * dt
        self.integral = np.clip(self.integral, -self.integral_limit, self.integral_limit)
        i_term = self.ki * self.integral

        # Derivative
        if dt > 0:
            derivative = (error - self.prev_error) / dt
        else:
            derivative = 0.0
        d_term = self.kd * derivative

        # Total output
        output = p_term + i_term + d_term

        # Clamp output
        output = np.clip(output, self.min_output, self.max_output)

        # Store previous error
        self.prev_error = error

        return output

    def reset(self):
        """Reset PID state."""
        self.prev_error = 0.0
        self.integral = 0.0


class NavigationController:
    """Navigation controller using PID for path following."""

    def __init__(self):
        # Steering PID (heading control) - more aggressive
        self.steering_pid = PIDController(kp=3.0, ki=0.2, kd=0.8,
                                          max_output=1.0, min_output=-1.0)

        # Speed PID (distance control) - more aggressive
        self.speed_pid = PIDController(kp=2.0, ki=0.1, kd=0.5,
                                       max_output=1.0, min_output=0.0)

        # Parameters
        self.max_speed = 1.0  # max speed (action space is [-1, 1])
        self.min_speed = 0.05  # min speed (reduced for precise stopping)
        self.arrival_threshold = 0.20  # success if within 20cm
        self.stop_target = 0.10       # ideal stop distance
        self.slowdown_distance = 0.5  # start slowing down when closer

    def compute_action(self, robot_pos, robot_yaw, goal_pos, dt=0.05):
        """Compute action to reach goal.

        Args:
            robot_pos: (x, y) position of robot
            robot_yaw: yaw angle of robot (radians)
            goal_pos: (x, y) position of goal
            dt: time step

        Returns:
            action: (vx, vy, omega) in [-1, 1]
        """
        # Compute distance to goal
        dx = goal_pos[0] - robot_pos[0]
        dy = goal_pos[1] - robot_pos[1]
        distance = math.sqrt(dx**2 + dy**2)

        # Check if arrived (within 20cm of goal)
        if distance < self.arrival_threshold:
            return np.array([0.0, 0.0, 0.0])  # stop

        # Compute goal heading
        goal_yaw = math.atan2(dy, dx)

        # Compute heading error (wrapped to [-pi, pi])
        heading_error = goal_yaw - robot_yaw
        heading_error = math.atan2(math.sin(heading_error), math.cos(heading_error))

        # Steering control (angular velocity)
        omega = self.steering_pid.compute(heading_error, dt)

        # Speed control (forward velocity)
        # More aggressive: don't slow down as much
        speed_factor = min(1.0, distance / self.slowdown_distance)
        turn_factor = max(0.5, 1.0 - abs(heading_error) / math.pi)  # less slowdown when turning
        target_speed = self.max_speed * speed_factor * turn_factor
        target_speed = max(self.min_speed, target_speed)  # always maintain minimum speed

        # Compute speed error
        speed_error = target_speed  # we want to reach target_speed
        speed_output = self.speed_pid.compute(speed_error, dt)

        # Convert to action space
        # vx, vy in robot frame (forward direction)
        vx = speed_output * math.cos(heading_error)
        vy = speed_output * math.sin(heading_error)

        # Clip to action space
        action = np.array([vx, vy, omega])
        action = np.clip(action, -1.0, 1.0)

        return action

    def reset(self):
        """Reset controller state."""
        self.steering_pid.reset()
        self.speed_pid.reset()


class WaypointFollower:
    """Follow a sequence of waypoints using PID control."""

    def __init__(self, waypoints=None):
        self.controller = NavigationController()
        self.waypoints = waypoints or []
        self.current_waypoint_idx = 0
        self.waypoint_threshold = 0.3  # distance to switch to next waypoint

    def set_waypoints(self, waypoints):
        """Set waypoints to follow."""
        self.waypoints = waypoints
        self.current_waypoint_idx = 0

    def compute_action(self, robot_pos, robot_yaw, dt=0.05):
        """Compute action to follow waypoints."""
        if not self.waypoints:
            return np.array([0.0, 0.0, 0.0])

        # Get current waypoint
        current_waypoint = self.waypoints[self.current_waypoint_idx]

        # Compute action to reach current waypoint
        action = self.controller.compute_action(robot_pos, robot_yaw, current_waypoint, dt)

        # Check if reached current waypoint
        dx = current_waypoint[0] - robot_pos[0]
        dy = current_waypoint[1] - robot_pos[1]
        distance = math.sqrt(dx**2 + dy**2)

        if distance < self.waypoint_threshold:
            # Move to next waypoint
            self.current_waypoint_idx += 1
            if self.current_waypoint_idx >= len(self.waypoints):
                # Reached all waypoints, stop
                return np.array([0.0, 0.0, 0.0])

        return action

    def is_finished(self):
        """Check if all waypoints have been reached."""
        return self.current_waypoint_idx >= len(self.waypoints)

    def reset(self):
        """Reset follower state."""
        self.controller.reset()
        self.current_waypoint_idx = 0


def compute_path(start, goal, obstacles=None, num_waypoints=5):
    """Compute a simple path from start to goal.

    For now, just create straight-line waypoints.
    Can be extended with A* or RRT for obstacle avoidance.
    """
    waypoints = []

    # Simple straight-line path
    for i in range(num_waypoints + 1):
        t = i / num_waypoints
        x = start[0] + t * (goal[0] - start[0])
        y = start[1] + t * (goal[1] - start[1])
        waypoints.append((x, y))

    return waypoints
