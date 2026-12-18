"""Bounded local search for a reachable goal-region grid centre."""
import math

import numpy as np

from navigation_optimization.planner_guidance import PlannerBlocked,PlannerValidationFailed


def _point(value, name, reject_bool=False):
    if reject_bool:
        try:
            raw = np.asarray(value, dtype=object)
            if raw.shape != (2,) or any(isinstance(item, (bool, np.bool_)) for item in raw):
                raise ValueError(f"{name} must be a finite 2D point")
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{name} must be a finite 2D point") from exc
    try:
        point = np.asarray(value, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite 2D point") from exc
    if point.shape != (2,) or not np.isfinite(point).all():
        raise ValueError(f"{name} must be a finite 2D point")
    return point


def region_path(planner, start, goal, radius, is_clear, *, map_origin=None, plan_path=None, strict_queries=False):
    """Return the first reachable clear path to a free grid centre inside radius."""
    start = _point(start, "start")
    goal = _point(goal, "goal")
    try:
        radius = float(radius)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("radius must be finite and in (0, .25]") from exc
    if not math.isfinite(radius) or not 0 < radius <= .25:
        raise ValueError("radius must be finite and in (0, .25]")
    try:
        resolution = float(planner.resolution)
        width, height = int(planner.grid_width), int(planner.grid_height)
        world_to_grid, grid_to_world, is_valid, plan = (planner.world_to_grid,
            planner.grid_to_world, planner.is_valid, planner.plan)
    except (AttributeError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("planner must provide a finite-resolution grid and planning methods") from exc
    if plan_path is not None and not callable(plan_path):
        raise ValueError("plan_path must be callable")
    if not math.isfinite(resolution) or not .01 <= resolution <= .1 or width <= 0 or height <= 0:
        raise ValueError("planner resolution must be in [.01, .1] with positive map dimensions")

    try:
        map_origin = _point(planner.origin if map_origin is None else map_origin,
                            "map origin", reject_bool=True)
    except (AttributeError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("planner must provide a finite map origin") from exc
    map_max = map_origin + np.array([width, height], dtype=float) * resolution
    if (np.any(start < map_origin) or np.any(start >= map_max)
            or np.any(goal < map_origin) or np.any(goal >= map_max)):
        raise PlannerBlocked("start or goal outside planned map")

    try:
        gx, gy = world_to_grid(*goal)
        if not (0 <= gx < width and 0 <= gy < height):
            raise PlannerBlocked("goal outside planned map")
        snapped_goal = _point(grid_to_world(gx, gy), "goal grid centre")
        if float(np.linalg.norm(snapped_goal - goal)) > resolution * math.sqrt(2):
            raise PlannerBlocked("goal outside planned map")
        sx, sy = world_to_grid(*start)
        if not (0 <= sx < width and 0 <= sy < height):
            raise PlannerBlocked("start outside planned map")
    except PlannerBlocked:
        raise
    except (TypeError, ValueError, OverflowError, IndexError) as exc:
        raise ValueError("planner grid conversion failed") from exc

    # The radius bounds the search itself; candidate count is capped by the grid
    # and no map-wide exploration is performed.
    extent = int(math.ceil(radius / resolution)) + 1
    candidates = []
    for x in range(max(0, gx - extent), min(width, gx + extent + 1)):
        for y in range(max(0, gy - extent), min(height, gy + extent + 1)):
            try:
                centre = _point(grid_to_world(x, y), "grid centre")
                distance = float(np.linalg.norm(centre - goal))
                if distance < radius and is_valid(x, y):
                    candidates.append((distance, x, y, centre))
            except (TypeError, ValueError, OverflowError, IndexError) as exc:
                if strict_queries:raise PlannerValidationFailed('candidate map validation unavailable') from exc
                continue
    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    for _, x, y, endpoint in candidates:
        try:
            path = (plan_path if plan_path is not None else plan)(tuple(start), tuple(endpoint))
            if path is None:
                continue
            points = np.asarray(path, dtype=float)
            if points.ndim != 2 or points.shape[1] != 2 or len(points) == 0 or not np.isfinite(points).all():
                continue
            if float(np.linalg.norm(points[-1] - endpoint)) > 1e-6:
                continue
            if float(np.linalg.norm(points[-1] - goal)) >= radius:
                continue
            # Validate every segment, starting at the actual measured position.
            full_path = [start, *points]
            if all(is_clear(a.copy(), b.copy()) for a, b in zip(full_path, full_path[1:])):
                return [tuple(point) for point in points]
        except (TypeError, ValueError, OverflowError, IndexError):
            continue
    raise PlannerBlocked("no reachable clear grid centre in goal region")
