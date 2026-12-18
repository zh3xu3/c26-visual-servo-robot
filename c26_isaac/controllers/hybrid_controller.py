#!/usr/bin/env python3
"""Hybrid controller: RL for decision making, PID for execution."""
import numpy as np
import math
from controllers.pid_controller import NavigationController, WaypointFollower, compute_path


class HybridController:
    """Hybrid controller combining RL decisions with PID execution.

    Architecture:
    - RL policy selects high-level behavior (go_to_goal, avoid_obstacle, explore)
    - PID controller executes the selected behavior
    """

    def __init__(self, rl_policy=None, device='cpu'):
        self.rl_policy = rl_policy
        self.device = device

        # PID controllers for different behaviors
        self.nav_controller = NavigationController()
        self.waypoint_follower = WaypointFollower()

        # State
        self.current_behavior = 'go_to_goal'
        self.behavior_timeout = 0
        self.max_behavior_steps = 50

    def set_rl_policy(self, rl_policy):
        """Set the RL policy for high-level decisions."""
        self.rl_policy = rl_policy

    def compute_action(self, obs, num_rays=60, dt=0.05):
        """Compute action using hybrid approach.

        Args:
            obs: observation tensor (num_rays + proprio_dim)
            num_rays: number of LiDAR rays
            dt: time step

        Returns:
            action: (vx, vy, omega) in [-1, 1]
        """
        # Parse observation
        lidar = obs[:num_rays].cpu().numpy()
        pos = obs[num_rays:num_rays+2].cpu().numpy()
        yaw = obs[num_rays+2].cpu().numpy()
        vel = obs[num_rays+3:num_rays+5].cpu().numpy()
        goal_dx = obs[num_rays+6].cpu().numpy()
        goal_dy = obs[num_rays+7].cpu().numpy()
        goal_dist = obs[num_rays+8].cpu().numpy()

        goal_pos = (pos[0] + goal_dx, pos[1] + goal_dy)

        # Use RL policy for high-level decision if available
        if self.rl_policy is not None:
            obs_tensor = obs.unsqueeze(0).to(self.device)
            with torch.no_grad():
                rl_action = self.rl_policy(obs_tensor)[0].cpu().numpy()[0]

            # Use RL action as high-level decision
            # RL output: [forward_speed, lateral_speed, turn_rate]
            # We'll use this to modify PID behavior
            behavior = self._interpret_rl_action(rl_action, lidar, goal_dist)
        else:
            # Default behavior: go to goal
            behavior = 'go_to_goal'

        # Execute behavior using PID
        if behavior == 'go_to_goal':
            action = self.nav_controller.compute_action(pos, yaw, goal_pos, dt)
        elif behavior == 'avoid_obstacle':
            action = self._avoid_obstacle(pos, yaw, lidar, num_rays, dt)
        elif behavior == 'slow_down':
            action = self._slow_down(pos, yaw, goal_pos, dt)
        else:
            action = self.nav_controller.compute_action(pos, yaw, goal_pos, dt)

        return action

    def _interpret_rl_action(self, rl_action, lidar, goal_dist):
        """Interpret RL action to select behavior."""
        # Check for obstacles
        min_lidar = np.min(lidar)
        if min_lidar < 0.3:  # obstacle close
            return 'avoid_obstacle'

        # Check if close to goal
        if goal_dist < 0.5:  # close to goal
            return 'slow_down'

        # Default: go to goal
        return 'go_to_goal'

    def _avoid_obstacle(self, robot_pos, robot_yaw, lidar, num_rays, dt):
        """Avoid obstacle using LiDAR data."""
        # Find the direction with most space
        # Split lidar into sectors
        sector_size = num_rays // 8
        sectors = []
        for i in range(8):
            start_idx = i * sector_size
            end_idx = start_idx + sector_size
            sector_mean = np.mean(lidar[start_idx:end_idx])
            sectors.append(sector_mean)

        # Find best sector (most space)
        best_sector = np.argmax(sectors)
        best_angle = (best_sector + 0.5) * (2 * np.pi / 8) - np.pi

        # Compute action to turn toward best sector
        heading_error = best_angle - robot_yaw
        heading_error = math.atan2(math.sin(heading_error), math.cos(heading_error))

        # Simple proportional control
        omega = 2.0 * heading_error
        omega = np.clip(omega, -1.0, 1.0)

        # Slow down while turning
        speed = 0.3 * max(0, 1.0 - abs(heading_error) / math.pi)

        return np.array([speed, 0.0, omega])

    def _slow_down(self, robot_pos, robot_yaw, goal_pos, dt):
        """Slow down when close to goal."""
        # Compute distance to goal
        dx = goal_pos[0] - robot_pos[0]
        dy = goal_pos[1] - robot_pos[1]
        distance = math.sqrt(dx**2 + dy**2)

        # Compute heading to goal
        goal_yaw = math.atan2(dy, dx)
        heading_error = goal_yaw - robot_yaw
        heading_error = math.atan2(math.sin(heading_error), math.cos(heading_error))

        # Slow speed proportional to distance
        speed = 0.5 * min(1.0, distance / 0.5)
        omega = 1.5 * heading_error

        return np.array([speed, 0.0, np.clip(omega, -1.0, 1.0)])

    def reset(self):
        """Reset controller state."""
        self.nav_controller.reset()
        self.waypoint_follower.reset()
        self.current_behavior = 'go_to_goal'
        self.behavior_timeout = 0


class SimpleHybridController:
    """Simple hybrid controller without RL - just PID navigation."""

    def __init__(self):
        self.nav_controller = NavigationController()

    def compute_action(self, obs, num_rays=60, dt=0.05):
        """Compute action using PID only."""
        # Parse observation
        pos = obs[num_rays:num_rays+2].cpu().numpy()
        yaw = obs[num_rays+2].cpu().numpy()
        goal_dx = obs[num_rays+6].cpu().numpy()
        goal_dy = obs[num_rays+7].cpu().numpy()

        goal_pos = (pos[0] + goal_dx, pos[1] + goal_dy)

        # Use PID controller
        action = self.nav_controller.compute_action(pos, yaw, goal_pos, dt)

        return action

    def reset(self):
        """Reset controller state."""
        self.nav_controller.reset()
