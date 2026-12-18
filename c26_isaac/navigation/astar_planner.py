"""
A* Path Planner for global navigation.

Supports:
- 2D grid map with configurable resolution
- Obstacle inflation for safety margin
- Path smoothing
- Dynamic replanning
"""

import heapq
import math
import numpy as np
from typing import List, Tuple, Optional


class AStarPlanner:
    """A* path planner on a 2D occupancy grid."""

    def __init__(self, map_size: Tuple[float, float] = (10.0, 10.0),
                 resolution: float = 0.05,
                 obstacle_radius: float = 0.2):
        """
        Args:
            map_size: (width, height) in meters
            resolution: grid cell size in meters
            obstacle_radius: inflation radius around obstacles
        """
        self.map_width = map_size[0]
        self.map_height = map_size[1]
        self.resolution = resolution
        self.obstacle_radius = obstacle_radius

        # Grid dimensions
        self.grid_width = int(self.map_width / resolution)
        self.grid_height = int(self.map_height / resolution)

        # Occupancy grid: 0 = free, 1 = obstacle
        self.grid = np.zeros((self.grid_height, self.grid_width), dtype=np.uint8)

        # 8-connected grid movements
        self.movements = [
            (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),  # cardinal
            (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414)  # diagonal
        ]

    def world_to_grid(self, x: float, y: float) -> Tuple[int, int]:
        """Convert world coordinates to grid indices."""
        gx = int(x / self.resolution)
        gy = int(y / self.resolution)
        return (np.clip(gx, 0, self.grid_width - 1),
                np.clip(gy, 0, self.grid_height - 1))

    def grid_to_world(self, gx: int, gy: int) -> Tuple[float, float]:
        """Convert grid indices to world coordinates (cell center)."""
        x = (gx + 0.5) * self.resolution
        y = (gy + 0.5) * self.resolution
        return (x, y)

    def set_obstacles(self, obstacles: List[Tuple[float, float, float]]):
        """
        Set obstacles on the map.

        Args:
            obstacles: list of (x, y, radius) tuples
        """
        self.grid[:] = 0
        for ox, oy, radius in obstacles:
            self._add_obstacle(ox, oy, radius + self.obstacle_radius)

    def set_obstacle_map(self, obstacle_map: np.ndarray):
        """
        Set obstacles from a binary map.

        Args:
            obstacle_map: binary array same size as grid
        """
        assert obstacle_map.shape == self.grid.shape
        self.grid = obstacle_map.copy()
        self._inflate_obstacles()

    def _add_obstacle(self, x: float, y: float, radius: float):
        """Add a circular obstacle."""
        gx, gy = self.world_to_grid(x, y)
        r_cells = int(radius / self.resolution) + 1

        for dx in range(-r_cells, r_cells + 1):
            for dy in range(-r_cells, r_cells + 1):
                nx, ny = gx + dx, gy + dy
                if 0 <= nx < self.grid_width and 0 <= ny < self.grid_height:
                    # Check if within radius
                    world_x, world_y = self.grid_to_world(nx, ny)
                    dist = np.sqrt((world_x - x)**2 + (world_y - y)**2)
                    if dist <= radius:
                        self.grid[ny, nx] = 1

    def _inflate_obstacles(self):
        """Inflate existing obstacles by obstacle_radius."""
        r_cells = int(self.obstacle_radius / self.resolution) + 1
        inflated = self.grid.copy()

        for y in range(self.grid_height):
            for x in range(self.grid_width):
                if self.grid[y, x] == 1:
                    for dx in range(-r_cells, r_cells + 1):
                        for dy in range(-r_cells, r_cells + 1):
                            nx, ny = x + dx, y + dy
                            if 0 <= nx < self.grid_width and 0 <= ny < self.grid_height:
                                dist = np.sqrt(dx**2 + dy**2) * self.resolution
                                if dist <= self.obstacle_radius:
                                    inflated[ny, nx] = 1

        self.grid = inflated

    def is_valid(self, gx: int, gy: int) -> bool:
        """Check if grid cell is valid and free."""
        if 0 <= gx < self.grid_width and 0 <= gy < self.grid_height:
            return self.grid[gy, gx] == 0
        return False

    def heuristic(self, a: Tuple[int, int], b: Tuple[int, int]) -> float:
        """Euclidean distance heuristic."""
        return np.sqrt((a[0] - b[0])**2 + (a[1] - b[1])**2) * self.resolution

    def plan(self, start: Tuple[float, float],
             goal: Tuple[float, float]) -> Optional[List[Tuple[float, float]]]:
        """
        Plan a path from start to goal using A*.

        Args:
            start: (x, y) in world coordinates
            goal: (x, y) in world coordinates

        Returns:
            List of (x, y) waypoints, or None if no path found
        """
        start_grid = self.world_to_grid(*start)
        goal_grid = self.world_to_grid(*goal)

        # Check if start and goal are valid
        if not self.is_valid(*start_grid):
            print(f"Start {start} is in obstacle")
            return None
        if not self.is_valid(*goal_grid):
            print(f"Goal {goal} is in obstacle")
            return None

        # A* algorithm
        open_set = []
        heapq.heappush(open_set, (0, start_grid))

        came_from = {}
        g_score = {start_grid: 0}
        f_score = {start_grid: self.heuristic(start_grid, goal_grid)}

        while open_set:
            current = heapq.heappop(open_set)[1]

            if current == goal_grid:
                # Reconstruct path
                path = []
                while current in came_from:
                    path.append(self.grid_to_world(*current))
                    current = came_from[current]
                path.append(self.grid_to_world(*start_grid))
                path.reverse()
                return self._smooth_path(path)

            for dx, dy, cost in self.movements:
                neighbor = (current[0] + dx, current[1] + dy)

                if not self.is_valid(*neighbor):
                    continue

                tentative_g = g_score[current] + cost * self.resolution

                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    f_score[neighbor] = tentative_g + self.heuristic(neighbor, goal_grid)
                    heapq.heappush(open_set, (f_score[neighbor], neighbor))

        print("No path found")
        return None

    def plan_checked(self, start, goal, is_clear):
        """Plan with continuous validation on every searched and returned edge."""
        self.checked_validation_failed=False
        def point(value):
            try:
                raw = np.asarray(value, dtype=object)
                if raw.shape != (2,) or any(isinstance(v, (bool, np.bool_)) for v in raw):
                    return None
                p = np.asarray(value, dtype=float)
                if not np.isfinite(p).all(): return None
                if np.any(p < 0) or np.any(p >= [self.map_width, self.map_height]): return None
                return p
            except (TypeError, ValueError, OverflowError): return None
        s, g = point(start), point(goal)
        if s is None or g is None or not callable(is_clear): return None
        try:
            def clear(a, b):
                if self.checked_validation_failed:return False
                try:result=is_clear(tuple(a),tuple(b))
                except Exception:
                    self.checked_validation_failed=True
                    return False
                if type(result) is not bool:self.checked_validation_failed=True
                return result is True
            if not clear(s, s) or not clear(g, g): return None
            sg, gg = tuple(map(int, self.world_to_grid(*s))), tuple(map(int, self.world_to_grid(*g)))
            if not self.is_valid(*sg) or not self.is_valid(*gg): return None
            centres = {sg: s, gg: g}
            def coord(cell):
                if cell in centres: return centres[cell]
                return np.asarray(self.grid_to_world(*cell), dtype=float)
            opened = [(0.0, sg)]; came = {}; scores = {sg: 0.0}; closed = set()
            while opened:
                _, cur = heapq.heappop(opened)
                if cur in closed: continue
                if cur == gg:
                    cells = [cur]
                    while cells[-1] in came: cells.append(came[cells[-1]])
                    cells.reverse(); raw = [tuple(coord(c)) for c in cells]
                    raw[0], raw[-1] = tuple(s), tuple(g)
                    if len(raw) == 1: raw = [tuple(s), tuple(g)]
                    smooth = self._smooth_path(raw)
                    try:
                        if (all(clear(point, point) for point in smooth)
                                and all(clear(a, b) for a, b in zip(smooth, smooth[1:]))):
                            return smooth
                    except Exception:
                        self.checked_validation_failed=True
                    if self.checked_validation_failed:return None
                    return (raw if (all(clear(point, point) for point in raw)
                                    and all(clear(a, b) for a, b in zip(raw, raw[1:])))
                            else None)
                closed.add(cur)
                for dx,dy,cost in self.movements:
                    nxt=(cur[0]+dx,cur[1]+dy)
                    if nxt in closed or not self.is_valid(*nxt): continue
                    a,b=coord(cur),coord(nxt)
                    if not clear(a,b): continue
                    # Prefer clearance without changing occupancy or accepted edges.
                    penalty=0.
                    for extent,weight in ((1,4.),(2,2.),(3,1.)):
                        x,y=nxt
                        if np.any(self.grid[max(0,y-extent):min(self.grid_height,y+extent+1),
                                            max(0,x-extent):min(self.grid_width,x+extent+1)]):
                            penalty=weight;break
                    ng=scores[cur]+float(np.linalg.norm(b-a))*(1.+penalty)
                    if ng < scores.get(nxt, math.inf):
                        came[nxt]=cur; scores[nxt]=ng
                        heapq.heappush(opened,(ng+float(np.linalg.norm(b-g)),nxt))
        except Exception:
            self.checked_validation_failed=True
            return None
        return None

    def _smooth_path(self, path: List[Tuple[float, float]],
                     weight: float = 0.5) -> List[Tuple[float, float]]:
        """Smooth path using weighted average filter."""
        if len(path) <= 2:
            return path

        smoothed = [path[0]]
        for i in range(1, len(path) - 1):
            prev = path[i - 1]
            curr = path[i]
            next_pt = path[i + 1]
            smoothed.append((
                curr[0] * (1 - weight) + (prev[0] + next_pt[0]) / 2 * weight,
                curr[1] * (1 - weight) + (prev[1] + next_pt[1]) / 2 * weight
            ))
        smoothed.append(path[-1])
        return smoothed

    def resample_path(self, path: List[Tuple[float, float]],
                      interval: float = 0.5) -> List[Tuple[float, float]]:
        """
        Resample path to have evenly spaced waypoints.

        Args:
            path: original path points
            interval: desired spacing between waypoints

        Returns:
            resampled path
        """
        if len(path) <= 1:
            return path

        # Calculate cumulative distances
        distances = [0.0]
        for i in range(1, len(path)):
            dx = path[i][0] - path[i-1][0]
            dy = path[i][1] - path[i-1][1]
            distances.append(distances[-1] + np.sqrt(dx**2 + dy**2))

        total_dist = distances[-1]
        if total_dist < interval:
            return path

        # Generate new points at regular intervals
        resampled = [path[0]]
        target_dist = interval

        for i in range(1, len(path)):
            while target_dist <= distances[i]:
                # Interpolate between path[i-1] and path[i]
                t = (target_dist - distances[i-1]) / (distances[i] - distances[i-1])
                x = path[i-1][0] + t * (path[i][0] - path[i-1][0])
                y = path[i-1][1] + t * (path[i][1] - path[i-1][1])
                resampled.append((x, y))
                target_dist += interval

        # Always include the final point
        if resampled[-1] != path[-1]:
            resampled.append(path[-1])

        return resampled


class DynamicObstacleTracker:
    """Track dynamic obstacles and update map."""

    def __init__(self, planner: AStarPlanner):
        self.planner = planner
        self.static_obstacles = []
        self.dynamic_obstacles = []

    def set_static_obstacles(self, obstacles: List[Tuple[float, float, float]]):
        """Set static obstacles (walls, furniture, etc.)."""
        self.static_obstacles = obstacles
        self._update_map()

    def update_dynamic_obstacles(self, obstacles: List[Tuple[float, float, float]]):
        """Update dynamic obstacles (people, moving objects)."""
        self.dynamic_obstacles = obstacles
        self._update_map()

    def _update_map(self):
        """Rebuild map with all obstacles."""
        all_obstacles = self.static_obstacles + self.dynamic_obstacles
        self.planner.set_obstacles(all_obstacles)


if __name__ == "__main__":
    # Test the planner
    planner = AStarPlanner(map_size=(10.0, 10.0), resolution=0.05)

    # Add some obstacles
    obstacles = [
        (3.0, 3.0, 0.5),  # circle at (3,3) radius 0.5
        (5.0, 5.0, 0.3),  # circle at (5,5) radius 0.3
        (7.0, 2.0, 0.4),  # circle at (7,2) radius 0.4
    ]
    planner.set_obstacles(obstacles)

    # Plan a path
    start = (1.0, 1.0)
    goal = (8.0, 8.0)

    path = planner.plan(start, goal)
    if path:
        print(f"Path found with {len(path)} points")
        print(f"Start: {path[0]}")
        print(f"End: {path[-1]}")

        # Resample
        waypoints = planner.resample_path(path, interval=0.5)
        print(f"Resampled to {len(waypoints)} waypoints")
    else:
        print("No path found")
