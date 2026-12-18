"""Shared measured-pose continuity / localization-jump guard.

Rejects non-finite coordinates, timestamp regression, zero-dt teleports, and
single-step jumps exceeding ``max_speed_mps`` (default 1.5 m/s). Latches
stopped on fault until explicitly reset by the caller.
"""
import math

MAX_MEASURED_SPEED_MPS = 1.5


class PoseJumpGuard:
    """Fail-closed pose continuity guard for both offline preview and ROS2 nodes."""

    def __init__(self, *, max_speed_mps=MAX_MEASURED_SPEED_MPS):
        if (type(max_speed_mps) not in (int, float)
                or not math.isfinite(max_speed_mps) or max_speed_mps <= 0.0):
            raise ValueError('max_speed_mps must be a positive finite number')
        self.max_speed_mps = float(max_speed_mps)
        self._last_xy = None
        self._last_stamp = None
        self.latched = False
        self.fault_reason = None

    def reset(self):
        self._last_xy = None
        self._last_stamp = None
        self.latched = False
        self.fault_reason = None

    def _trip(self, reason):
        self.latched = True
        self.fault_reason = reason
        return False, reason

    def check(self, x, y, stamp_s):
        """Validate a measured ``(x, y)`` pose at measurement time ``stamp_s``."""
        if self.latched:
            return False, self.fault_reason
        try:
            fx, fy, ts = float(x), float(y), float(stamp_s)
        except (TypeError, ValueError):
            return self._trip('invalid_measured_pose')
        if not (math.isfinite(fx) and math.isfinite(fy) and math.isfinite(ts)):
            return self._trip('invalid_measured_pose')
        if self._last_xy is not None:
            elapsed = ts - self._last_stamp
            moved = math.hypot(fx - self._last_xy[0], fy - self._last_xy[1])
            if elapsed < 0.0:
                return self._trip('pose_timestamp_regressed')
            if elapsed == 0.0:
                if moved > 0.0:
                    return self._trip('pose_changed_without_time_advancing')
            elif moved > self.max_speed_mps * elapsed:
                return self._trip(
                    f'implausible_pose_jump:{moved:.3f}m_in_{elapsed:.3f}s')
        self._last_xy = (fx, fy)
        self._last_stamp = ts
        return True, None
