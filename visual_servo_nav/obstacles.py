"""P0 obstacle protection wired to the real dual-mode motion CLI.

A single front-only LiDAR range cannot clear sideways strafing, reversing, or a
search rotation. This module evaluates the swept sector each planned motion
needs and refuses that motion when the sector is blocked or uncovered.

"Uncovered" is treated like "blocked": no evidence of clearance is not
permission to move.
"""
import math

# Directions the chassis can be asked to move in this project.
FORWARD, BACKWARD, LEFT, RIGHT, SPIN = 'forward', 'backward', 'left', 'right', 'spin'

# Sector (degrees either side of the action axis) each action must have cleared.
ACTION_HALF_WIDTH_DEG = {
    FORWARD: 30.,
    BACKWARD: 30.,
    LEFT: 35.,
    RIGHT: 35.,
    SPIN: 180.,
}


def plan_actions(vx, vy, omega, *, spin_epsilon=0.01):
    """Map a twist to the axis-aligned actions it actually contains."""
    if not all(type(v) in (int, float) and math.isfinite(v) for v in (vx, vy, omega)):
        raise ValueError('finite twist required')
    actions = []
    if abs(omega) > spin_epsilon:
        actions.append(SPIN)
    if vx > spin_epsilon:
        actions.append(FORWARD)
    elif vx < -spin_epsilon:
        actions.append(BACKWARD)
    if vy > spin_epsilon:
        actions.append(LEFT)
    elif vy < -spin_epsilon:
        actions.append(RIGHT)
    return actions


class ObstacleGuard:
    """Sector-coverage obstacle gate over a 360-degree scan."""

    def __init__(self, *, min_clearance_m=0.15, margin_deg=8.0,
                 max_age_s=0.5, require_full_coverage=True):
        for name, value in (('min_clearance_m', min_clearance_m), ('margin_deg', margin_deg),
                            ('max_age_s', max_age_s)):
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f'{name} must be a finite non-negative number')
        if type(require_full_coverage) is not bool:
            raise ValueError('require_full_coverage must be a boolean')
        self.min_clearance_m = float(min_clearance_m)
        self.margin_deg = float(margin_deg)
        self.max_age_s = float(max_age_s)
        self.require_full_coverage = require_full_coverage

    # --- notation helpers ------------------------------------------------
    @staticmethod
    def _typed(value, name):
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f'{name} must be a finite number')
        return float(value)

    def check(self, action, scan):
        """Return ``(allowed, reason)`` for one planned action.

        ``scan`` is ``{ranges, angle_min, angle_increment, mount_yaw, age_s}``.
        Unknown samples inside the needed sector are treated as blocking.
        """
        if action not in ACTION_HALF_WIDTH_DEG:
            raise ValueError(f'unknown action: {action}')
        if not isinstance(scan, dict):
            raise ValueError('scan object required')
        ranges = scan.get('ranges')
        if not isinstance(ranges, (list, tuple)) or len(ranges) < 60:
            return False, 'no_scan'
        angle_min = self._typed(scan.get('angle_min'), 'angle_min')
        angle_increment = self._typed(scan.get('angle_increment'), 'angle_increment')
        mount_yaw = self._typed(scan.get('mount_yaw', 0.0), 'mount_yaw')
        age = scan.get('age_s', 0.0)
        if type(age) not in (int, float) or not math.isfinite(age) or age < 0:
            return False, 'feedback_missing'
        if age > self.max_age_s:
            return False, 'scan_stale'

        half = ACTION_HALF_WIDTH_DEG[action] + self.margin_deg
        if action == FORWARD:
            centre = 0.0
        elif action == BACKWARD:
            centre = math.pi
        elif action == LEFT:
            centre = math.pi / 2.
        elif action == RIGHT:
            centre = -math.pi / 2.
        else:
            centre = 0.0

        if action == SPIN and self.require_full_coverage:
            half = 180.0

        covered = 0
        needed = 0
        for index, raw in enumerate(ranges):
            angle = angle_min + index * angle_increment + mount_yaw
            delta = math.atan2(math.sin(angle - centre), math.cos(angle - centre))
            if abs(math.degrees(delta)) > half:
                continue
            needed += 1
            if type(raw) not in (int, float) or not math.isfinite(raw) or raw < 0:
                continue
            covered += 1
            if raw < self.min_clearance_m:
                return False, 'obstacle_in_path'

        if needed == 0:
            return False, 'no_coverage'
        if covered < needed:
            return False, 'incomplete_coverage'
        return True, 'clear'

    def gate(self, vx, vy, omega, scan):
        """Check every action a twist implies; refuse the whole twist if any fails."""
        actions = plan_actions(vx, vy, omega)
        for action in actions:
            allowed, reason = self.check(action, scan)
            if not allowed:
                return False, action, reason
        return True, (actions[0] if actions else 'idle'), 'clear'
