"""
Global Navigator: A* planning + Waypoint tracking + Worker execution.

Supports 100㎡ (10m x 10m) navigation by breaking long paths into
short segments that the trained Worker can handle.
"""

import os
import sys
import math
import numpy as np
import torch
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from navigation.astar_planner import AStarPlanner
from navigation.waypoint_tracker import WaypointTracker, AdaptiveWaypointTracker, WaypointStatus


@dataclass
class NavigationResult:
    """Result of a navigation attempt."""
    success: bool
    total_steps: int
    final_position: Tuple[float, float]
    final_distance: float
    path_length: float
    waypoints_reached: int
    total_waypoints: int


class GlobalNavigator:
    """
    Global navigation system for large environments.

    Architecture:
    1. A* planner generates global path
    2. Waypoint tracker manages path following
    3. Worker policy handles local navigation (0.3-1.5m)
    """

    def __init__(self, worker_ckpt_path: str,
                 map_size: Tuple[float, float] = (10.0, 10.0),
                 map_resolution: float = 0.05,
                 obstacle_radius: float = 0.2,
                 waypoint_interval: float = 0.5,
                 worker_range: float = 1.0,
                 device: str = 'cuda'):
        """
        Args:
            worker_ckpt_path: path to trained Worker checkpoint
            map_size: (width, height) in meters
            map_resolution: grid cell size in meters
            obstacle_radius: inflation radius for obstacles
            waypoint_interval: spacing between waypoints
            worker_range: max distance Worker can handle
            device: computation device
        """
        self.device = device
        self.map_size = map_size
        self.waypoint_interval = waypoint_interval
        self.worker_range = worker_range

        # Initialize A* planner
        self.planner = AStarPlanner(
            map_size=map_size,
            resolution=map_resolution,
            obstacle_radius=obstacle_radius
        )

        # Initialize waypoint tracker
        self.tracker = AdaptiveWaypointTracker(
            arrival_threshold=0.3,
            stuck_threshold=0.05,
            stuck_timeout=50
        )

        # Load Worker policy
        self.worker = self._load_worker(worker_ckpt_path)

        # Navigation state
        self.current_path = None
        self.current_waypoints = None
        self.navigation_active = False

    def _load_worker(self, ckpt_path: str):
        """Load trained Worker policy."""
        from models.lidar_nav_models import LidarNavActor
        from gymnasium import spaces

        # Create model
        obs_space = spaces.Box(low=-np.inf, high=np.inf, shape=(70,), dtype=np.float32)
        act_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)

        worker_model = LidarNavActor(
            obs_space, act_space, device=self.device,
            num_rays=60, proprio_dim=10
        )

        # Load checkpoint
        ckpt = torch.load(ckpt_path, map_location=self.device)
        if isinstance(ckpt, dict) and 'policy' in ckpt:
            worker_model.load_state_dict(ckpt['policy'])
        else:
            worker_model.load_state_dict(ckpt)

        worker_model.eval()
        return worker_model

    def set_obstacles(self, obstacles: List[Tuple[float, float, float]]):
        """
        Set static obstacles on the map.

        Args:
            obstacles: list of (x, y, radius) tuples
        """
        self.planner.set_obstacles(obstacles)

    def set_obstacle_map(self, obstacle_map: np.ndarray):
        """
        Set obstacles from a binary map.

        Args:
            obstacle_map: binary array with 1 = obstacle
        """
        self.planner.set_obstacle_map(obstacle_map)

    def plan_path(self, start: Tuple[float, float],
                  goal: Tuple[float, float]) -> Optional[List[Tuple[float, float]]]:
        """
        Plan a global path from start to goal.

        Args:
            start: (x, y) current position
            goal: (x, y) target position

        Returns:
            List of waypoints, or None if no path found
        """
        # Check if goal is within map
        if not (0 <= goal[0] <= self.map_size[0] and
                0 <= goal[1] <= self.map_size[1]):
            print(f"Goal {goal} is outside map bounds {self.map_size}")
            return None

        # Plan path using A*
        raw_path = self.planner.plan(start, goal)
        if raw_path is None:
            return None

        # Resample to desired interval
        waypoints = self.planner.resample_path(raw_path, self.waypoint_interval)

        # Set waypoints in tracker
        self.tracker.set_waypoints(waypoints)
        self.current_path = raw_path
        self.current_waypoints = waypoints
        self.navigation_active = True

        return waypoints

    def get_worker_action(self, observation: np.ndarray,
                          subgoal: Tuple[float, float],
                          current_pos: Tuple[float, float]) -> np.ndarray:
        """
        Get action from Worker policy for local navigation.

        Args:
            observation: raw observation from environment (70-dim)
            subgoal: (x, y) subgoal position
            current_pos: (x, y) current robot position

        Returns:
            action (3,): [vx, vy, omega]
        """
        # Modify observation to point to subgoal instead of final goal
        modified_obs = observation.copy()

        # Calculate subgoal-relative values
        dx = subgoal[0] - current_pos[0]
        dy = subgoal[1] - current_pos[1]
        dist = np.sqrt(dx**2 + dy**2)
        heading = np.arctan2(dy, dx)

        # Update goal fields in observation (indices 66-69)
        # Assuming: obs[66]=goal_dx, obs[67]=goal_dy, obs[68]=goal_dist, obs[69]=heading_err
        modified_obs[66] = dx / 2.0  # normalized
        modified_obs[67] = dy / 2.0
        modified_obs[68] = dist / 2.0
        modified_obs[69] = heading / np.pi

        # Run Worker
        obs_tensor = torch.tensor(modified_obs, dtype=torch.float32,
                                  device=self.device).unsqueeze(0)
        with torch.no_grad():
            action = self.worker.act(obs_tensor, role='policy')[0]

        return action.cpu().numpy().flatten()

    def navigate_step(self, observation: np.ndarray,
                      current_pos: Tuple[float, float],
                      lidar_scan: np.ndarray) -> Tuple[np.ndarray, WaypointStatus]:
        """
        Execute one navigation step.

        Args:
            observation: raw observation from environment
            current_pos: (x, y) current robot position
            lidar_scan: LiDAR readings (60-dim)

        Returns:
            (action, status): action for robot and tracking status
        """
        if not self.navigation_active:
            return np.array([0.0, 0.0, 0.0]), None

        # Update waypoint tracker
        status = self.tracker.update(current_pos)

        # Check if stuck
        if self.tracker.is_stuck:
            print("Robot stuck, skipping waypoint")
            self.tracker.skip_waypoint()
            status = self.tracker.update(current_pos)

        # Get subgoal (look-ahead for smoother path)
        if status.is_final_waypoint:
            subgoal = status.current_waypoint
        else:
            subgoal = self.tracker.get_look_ahead_waypoint(
                current_pos, look_ahead_dist=self.worker_range
            )

        # Get Worker action
        action = self.get_worker_action(observation, subgoal, current_pos)

        # Check if navigation complete
        if status.is_final_waypoint and status.distance_to_waypoint < 0.3:
            self.navigation_active = False

        return action, status

    def get_navigation_status(self) -> Dict:
        """Get current navigation status."""
        if not self.navigation_active:
            return {'active': False}

        return {
            'active': True,
            'waypoint_index': self.tracker.current_index,
            'total_waypoints': len(self.tracker.waypoints),
            'progress': self.tracker.get_progress(),
            'is_stuck': self.tracker.is_stuck,
            'remaining_waypoints': len(self.tracker.get_remaining_waypoints())
        }

    def cancel_navigation(self):
        """Cancel current navigation."""
        self.navigation_active = False
        self.current_path = None
        self.current_waypoints = None

    def replan(self, current_pos: Tuple[float, float],
               goal: Tuple[float, float]) -> Optional[List[Tuple[float, float]]]:
        """
        Replan path from current position to goal.

        Args:
            current_pos: (x, y) current position
            goal: (x, y) target position

        Returns:
            New waypoints or None
        """
        return self.plan_path(current_pos, goal)


class MultiGoalNavigator:
    """Navigate through multiple goals sequentially."""

    def __init__(self, navigator: GlobalNavigator):
        self.navigator = navigator
        self.goals: List[Tuple[float, float]] = []
        self.current_goal_index: int = 0
        self.results: List[NavigationResult] = []

    def set_goals(self, goals: List[Tuple[float, float]]):
        """Set sequence of goals to visit."""
        self.goals = list(goals)
        self.current_goal_index = 0
        self.results = []

    def navigate_to_next(self, start_pos: Tuple[float, float],
                         observation: np.ndarray,
                         max_steps: int = 1000) -> NavigationResult:
        """
        Navigate to next goal in sequence.

        Args:
            start_pos: (x, y) starting position
            observation: initial observation
            max_steps: maximum steps per goal

        Returns:
            NavigationResult
        """
        if self.current_goal_index >= len(self.goals):
            return NavigationResult(
                success=True, total_steps=0,
                final_position=start_pos, final_distance=0.0,
                path_length=0.0, waypoints_reached=0, total_waypoints=0
            )

        goal = self.goals[self.current_goal_index]

        # Plan path
        waypoints = self.navigator.plan_path(start_pos, goal)
        if waypoints is None:
            return NavigationResult(
                success=False, total_steps=0,
                final_position=start_pos, final_distance=float('inf'),
                path_length=0.0, waypoints_reached=0, total_waypoints=0
            )

        # Navigate
        current_pos = start_pos
        total_steps = 0
        waypoints_reached = 0

        for step in range(max_steps):
            action, status = self.navigator.navigate_step(
                observation, current_pos, observation[:60]  # lidar
            )

            if status is None:
                break

            total_steps += 1
            waypoints_reached = status.waypoint_index

            # Update position (would need env.step in real usage)
            # current_pos = new_position
            # observation = new_observation

        # Calculate final distance
        final_dist = np.sqrt(
            (current_pos[0] - goal[0])**2 +
            (current_pos[1] - goal[1])**2
        )

        result = NavigationResult(
            success=final_dist < 0.3,
            total_steps=total_steps,
            final_position=current_pos,
            final_distance=final_dist,
            path_length=self.navigator.tracker.distance_traveled,
            waypoints_reached=waypoints_reached,
            total_waypoints=len(waypoints)
        )

        self.results.append(result)
        self.current_goal_index += 1

        return result

    def get_overall_progress(self) -> Dict:
        """Get progress through all goals."""
        completed = len(self.results)
        successes = sum(1 for r in self.results if r.success)

        return {
            'completed': completed,
            'total': len(self.goals),
            'successes': successes,
            'current_goal': self.current_goal_index,
            'success_rate': successes / max(1, completed)
        }


if __name__ == "__main__":
    # Test global navigator
    print("Testing Global Navigator...")

    # Create planner
    planner = AStarPlanner(map_size=(10.0, 10.0), resolution=0.05)

    # Add obstacles
    obstacles = [
        (3.0, 3.0, 0.5),
        (5.0, 5.0, 0.3),
        (7.0, 2.0, 0.4),
    ]
    planner.set_obstacles(obstacles)

    # Plan path
    start = (1.0, 1.0)
    goal = (8.0, 8.0)

    path = planner.plan(start, goal)
    if path:
        print(f"✓ Path found: {len(path)} points")

        # Resample
        waypoints = planner.resample_path(path, interval=0.5)
        print(f"✓ Resampled: {len(waypoints)} waypoints")

        # Test tracker
        tracker = WaypointTracker(arrival_threshold=0.3)
        tracker.set_waypoints(waypoints)

        # Simulate
        pos = start
        for i in range(100):
            status = tracker.update(pos)
            if status.is_final_waypoint and status.distance_to_waypoint < 0.3:
                print(f"✓ Goal reached at step {i}")
                break

            # Move toward waypoint (simple simulation)
            dx = status.current_waypoint[0] - pos[0]
            dy = status.current_waypoint[1] - pos[1]
            dist = np.sqrt(dx**2 + dy**2)
            if dist > 0:
                pos = (pos[0] + dx/dist * 0.1, pos[1] + dy/dist * 0.1)

        print(f"✓ Final position: {pos}")
        print(f"✓ Distance to goal: {np.sqrt((pos[0]-goal[0])**2 + (pos[1]-goal[1])**2):.2f}")
    else:
        print("✗ No path found")
