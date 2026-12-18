"""CPU-only path lookahead and continuous circle-clearance helpers."""

import math

import numpy as np


def _finite_vector(value, shape, name):
    try:
        vector = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain finite numbers") from exc
    if vector.shape != shape or not np.isfinite(vector).all():
        raise ValueError(f"{name} must have shape {shape} and finite values")
    return vector


def segment_clear(start, end, obstacles, clearance):
    """Return whether a segment stays strictly outside all expanded circles."""
    start = _finite_vector(start, (2,), "start")
    end = _finite_vector(end, (2,), "end")
    try:
        clearance = float(clearance)
    except (TypeError, ValueError) as exc:
        raise ValueError("clearance must be finite and nonnegative") from exc
    if not math.isfinite(clearance) or clearance < 0:
        raise ValueError("clearance must be finite and nonnegative")

    direction = end - start
    length_sq = float(np.dot(direction, direction))
    try:
        circles = list(obstacles)
    except TypeError as exc:
        raise ValueError("obstacles must be iterable circles") from exc
    for circle in circles:
        try:
            values = np.asarray(circle, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("each obstacle must be a finite (x, y, radius) circle") from exc
        if values.shape != (3,) or not np.isfinite(values).all() or values[2] < 0:
            raise ValueError("each obstacle must be a finite (x, y, radius) circle")
        center = values[:2]
        if length_sq == 0:
            closest = start
        else:
            t = float(np.dot(center - start, direction) / length_sq)
            closest = start + min(1.0, max(0.0, t)) * direction
        radius = float(values[2]) + clearance
        if float(np.dot(closest - center, closest - center)) <= radius * radius:
            return False
    return True


def _segment_box_distance(start, end, low, high):
    direction = end-start
    enter, leave = 0., 1.
    intersects = True
    for axis in range(2):
        if abs(direction[axis]) < 1e-15:
            if start[axis] < low[axis] or start[axis] > high[axis]:
                intersects = False
                break
        else:
            a = (low[axis]-start[axis])/direction[axis]
            b = (high[axis]-start[axis])/direction[axis]
            enter, leave = max(enter,min(a,b)), min(leave,max(a,b))
            if enter > leave:
                intersects = False
                break
    if intersects:
        return 0.
    distance = min(float(np.linalg.norm(p-np.clip(p,low,high))) for p in (start,end))
    length_sq = float(np.dot(direction,direction))
    for x in (low[0],high[0]):
        for y in (low[1],high[1]):
            corner = np.array([x,y])
            t = np.clip(np.dot(corner-start,direction)/max(length_sq,1e-30),0.,1.)
            distance = min(distance,float(np.linalg.norm(corner-start-t*direction)))
    return distance


def grid_sweep_clear(grid, start, end, bound, resolution, origin=(0.,0.)):
    """Check the complete closed uncertainty capsule against occupied cell boxes."""
    start = _finite_vector(start,(2,),"start")
    end = _finite_vector(end,(2,),"end")
    origin = _finite_vector(origin,(2,),"origin")
    bound, resolution = float(bound), float(resolution)
    grid = np.asarray(grid)
    if (grid.ndim != 2 or min(grid.shape) <= 0 or not math.isfinite(bound)
            or bound < 0 or not math.isfinite(resolution) or resolution <= 0):
        raise ValueError("finite nonnegative uncertainty and positive grid geometry required")
    lower, upper = np.minimum(start,end)-bound, np.maximum(start,end)+bound
    high = origin+np.array([grid.shape[1],grid.shape[0]])*resolution
    if np.any(lower < origin) or np.any(upper >= high):
        return False
    first_float = (lower-origin)/resolution
    first = np.floor(first_float).astype(int)
    first -= np.isclose(first_float,np.round(first_float),rtol=0.,atol=1e-12).astype(int)
    last = np.floor((upper-origin)/resolution).astype(int)
    for y in range(max(0,first[1]),min(grid.shape[0]-1,last[1])+1):
        for x in range(max(0,first[0]),min(grid.shape[1]-1,last[0])+1):
            if grid[y,x] == 0:
                continue
            low = origin+np.array([x,y])*resolution
            if _segment_box_distance(start,end,low,low+resolution) <= bound+1e-12:
                return False
    return True


def lookahead_delta(path, position, cap, is_clear):
    """Find the furthest visible path prefix within ``cap`` and return its delta."""
    try:
        points = np.asarray(path, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("path must be a nonempty finite Nx2 sequence") from exc
    if points.ndim != 2 or points.shape[0] == 0 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("path must be a nonempty finite Nx2 sequence")
    position = _finite_vector(position, (2,), "position")
    try:
        cap = float(cap)
    except (TypeError, ValueError) as exc:
        raise ValueError("cap must be finite and in (0, 0.8]") from exc
    if not math.isfinite(cap) or not 0 < cap <= 0.8:
        raise ValueError("cap must be finite and in (0, 0.8]")

    last_safe = np.zeros(2, dtype=float)
    for waypoint in points:
        displacement = waypoint - position
        distance = float(np.linalg.norm(displacement))
        if distance == 0:
            continue
        candidate = position + displacement * (min(distance, cap) / distance)
        if not is_clear(position.copy(), candidate.copy()):
            break
        last_safe = candidate - position
        if distance >= cap:
            break
    return last_safe.astype(float, copy=True)
