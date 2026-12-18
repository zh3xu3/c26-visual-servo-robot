"""
Navigation module for C26 robot.

Provides:
- A* path planning
- Waypoint tracking
- Global navigation with Worker execution
"""

from .astar_planner import AStarPlanner
from .waypoint_tracker import WaypointTracker, AdaptiveWaypointTracker
from .global_navigator import GlobalNavigator, MultiGoalNavigator
