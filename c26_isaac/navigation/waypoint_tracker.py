"""
Waypoint Tracker for path following.

Manages a sequence of waypoints and determines when to advance
to the next waypoint based on robot position.
"""

import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class WaypointStatus:
    """Status of waypoint tracking."""
    current_waypoint: Tuple[float, float]
    waypoint_index: int
    distance_to_waypoint: float
    distance_to_goal: float
    is_final_waypoint: bool
    progress: float  # 0.0 to 1.0


class WaypointTracker:
    """Track progress along a sequence of waypoints."""

    def __init__(self, arrival_threshold: float = 0.3,
                 look_ahead: int = 2):
        """
        Args:
            arrival_threshold: distance to consider waypoint reached
            look_ahead: number of waypoints ahead to check
        """
        self.arrival_threshold = arrival_threshold
        self.look_ahead = look_ahead

        self.waypoints: List[Tuple[float, float]] = []
        self.current_index: int = 0
        self.total_distance: float = 0.0
        self.distance_traveled: float = 0.0
        self.last_position: Optional[Tuple[float, float]] = None

    def set_waypoints(self, waypoints: List[Tuple[float, float]]):
        """Set a new sequence of waypoints."""
        self.waypoints = list(waypoints)
        self.current_index = 0
        self.distance_traveled = 0.0
        self.last_position = None

        # Calculate total path distance
        self.total_distance = 0.0
        for i in range(1, len(waypoints)):
            dx = waypoints[i][0] - waypoints[i-1][0]
            dy = waypoints[i][1] - waypoints[i-1][1]
            self.total_distance += np.sqrt(dx**2 + dy**2)

    def update(self, current_position: Tuple[float, float]) -> WaypointStatus:
        """
        Update tracker with current robot position.

        Args:
            current_position: (x, y) of robot

        Returns:
            WaypointStatus with current tracking info
        """
        if not self.waypoints:
            raise ValueError("No waypoints set")

        # Track distance traveled
        if self.last_position is not None:
            dx = current_position[0] - self.last_position[0]
            dy = current_position[1] - self.last_position[1]
            self.distance_traveled += np.sqrt(dx**2 + dy**2)
        self.last_position = current_position

        # Check if we've reached the current waypoint
        while self.current_index < len(self.waypoints) - 1:
            wp = self.waypoints[self.current_index]
            dist = self._distance(current_position, wp)

            if dist < self.arrival_threshold:
                self.current_index += 1
            else:
                break

        # Get current target waypoint
        current_wp = self.waypoints[self.current_index]
        dist_to_wp = self._distance(current_position, current_wp)

        # Distance to final goal
        final_goal = self.waypoints[-1]
        dist_to_goal = self._distance(current_position, final_goal)

        # Progress along path
        progress = min(1.0, self.distance_traveled / max(0.01, self.total_distance))

        return WaypointStatus(
            current_waypoint=current_wp,
            waypoint_index=self.current_index,
            distance_to_waypoint=dist_to_wp,
            distance_to_goal=dist_to_goal,
            is_final_waypoint=(self.current_index == len(self.waypoints) - 1),
            progress=progress
        )

    def get_look_ahead_waypoint(self, current_position: Tuple[float, float],
                                 look_ahead_dist: float = 1.0) -> Tuple[float, float]:
        """
        Get a waypoint further along the path for smoother tracking.

        Args:
            current_position: (x, y) of robot
            look_ahead_dist: how far ahead to look

        Returns:
            (x, y) of look-ahead waypoint
        """
        if not self.waypoints:
            return current_position

        # Find the furthest waypoint within look_ahead_dist
        best_wp = self.waypoints[self.current_index]
        accumulated_dist = 0.0

        for i in range(self.current_index, len(self.waypoints) - 1):
            wp = self.waypoints[i]
            next_wp = self.waypoints[i + 1]
            segment_dist = self._distance(wp, next_wp)

            if accumulated_dist + segment_dist > look_ahead_dist:
                # Interpolate along this segment
                remaining = look_ahead_dist - accumulated_dist
                t = remaining / segment_dist
                x = wp[0] + t * (next_wp[0] - wp[0])
                y = wp[1] + t * (next_wp[1] - wp[1])
                return (x, y)

            accumulated_dist += segment_dist
            best_wp = next_wp

        return best_wp

    def is_complete(self) -> bool:
        """Check if all waypoints have been reached."""
        return self.current_index >= len(self.waypoints) - 1

    def get_remaining_waypoints(self) -> List[Tuple[float, float]]:
        """Get list of remaining waypoints."""
        return self.waypoints[self.current_index:]

    def get_progress(self) -> float:
        """Get overall progress (0.0 to 1.0)."""
        if not self.waypoints:
            return 0.0
        return self.current_index / max(1, len(self.waypoints) - 1)

    def _distance(self, a: Tuple[float, float], b: Tuple[float, float]) -> float:
        """Euclidean distance between two points."""
        return np.sqrt((a[0] - b[0])**2 + (a[1] - b[1])**2)


class AdaptiveWaypointTracker(WaypointTracker):
    """Extended tracker with adaptive behavior."""

    def __init__(self, arrival_threshold: float = 0.3,
                 stuck_threshold: float = 0.05,
                 stuck_timeout: int = 50):
        """
        Args:
            arrival_threshold: distance to consider waypoint reached
            stuck_threshold: minimum progress to not be considered stuck
            stuck_timeout: steps before declaring stuck
        """
        super().__init__(arrival_threshold)
        self.stuck_threshold = stuck_threshold
        self.stuck_timeout = stuck_timeout

        self.stuck_counter: int = 0
        self.last_closest_dist: float = float('inf')
        self.is_stuck: bool = False

    def update(self, current_position: Tuple[float, float]) -> WaypointStatus:
        """Update with stuck detection."""
        status = super().update(current_position)

        # Check if making progress toward current waypoint
        if status.distance_to_waypoint < self.last_closest_dist - self.stuck_threshold:
            self.stuck_counter = 0
            self.last_closest_dist = status.distance_to_waypoint
        else:
            self.stuck_counter += 1

        self.is_stuck = self.stuck_counter >= self.stuck_timeout

        return status

    def reset_stuck(self):
        """Reset stuck counter."""
        self.stuck_counter = 0
        self.is_stuck = False
        self.last_closest_dist = float('inf')

    def skip_waypoint(self):
        """Skip current waypoint (e.g., if blocked)."""
        if self.current_index < len(self.waypoints) - 1:
            self.current_index += 1
            self.reset_stuck()


if __name__ == "__main__":
    # Test waypoint tracker
    waypoints = [
        (0.0, 0.0),
        (1.0, 0.0),
        (2.0, 0.0),
        (2.0, 1.0),
        (2.0, 2.0),
    ]

    tracker = WaypointTracker(arrival_threshold=0.3)
    tracker.set_waypoints(waypoints)

    # Simulate robot movement
    robot_pos = (0.0, 0.0)
    positions = [
        (0.0, 0.0),
        (0.5, 0.0),
        (0.9, 0.0),  # reaches wp 1
        (1.5, 0.0),
        (1.9, 0.0),  # reaches wp 2
        (2.0, 0.5),
        (2.0, 0.9),  # reaches wp 3
        (2.0, 1.5),
        (2.0, 1.9),  # reaches wp 4
    ]

    for pos in positions:
        status = tracker.update(pos)
        print(f"Pos: {pos} -> WP[{status.waypoint_index}] {status.current_waypoint}, "
              f"dist={status.distance_to_waypoint:.2f}, progress={status.progress:.2f}")
