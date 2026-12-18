"""Closed-loop navigation adapter for the MissionOrchestrator NAV legs.

Replaces the blind open-loop stubs (a constant 0.10 m/s forward twist with no goal,
no pose and a single scalar range) with a real closed loop:

  * a goal (x, y, yaw) in metres/radians;
  * a measured pose sample per tick;
  * navigation_optimization.pose_guard.PoseJumpGuard on every sample, so a
    localization jump can never be interpreted as arrival;
  * a 360-degree obstacle gate on every commanded twist, where "no scan" counts as
    "not permitted" rather than "clear".

Everything is injected (pose source, scan source, clock), so the whole loop runs
offline. Nothing here writes to a transport.
"""
import math

from navigation_optimization.pose_guard import PoseJumpGuard
from visual_servo_nav.obstacles import ObstacleGuard

FRONT_HALF_WIDTH_DEG = 30.0


class NavAdapter:
    """Goal-seeking navigator exposing one plan step per measured pose sample."""

    def __init__(self, pose_source, *, scan_source=None, pose_guard=None,
                 obstacle_guard=None, goal_tolerance_m=0.03, yaw_tolerance_deg=5.0,
                 max_vx=0.12, max_vy=0.08, max_omega=0.25, kp=1.0, kp_yaw=1.0,
                 timeout_s=20.0, clock=None):
        if not callable(pose_source):
            raise ValueError('a callable pose_source is required')
        if scan_source is not None and not callable(scan_source):
            raise ValueError('scan_source must be callable when provided')
        for name, value in (('goal_tolerance_m', goal_tolerance_m),
                            ('yaw_tolerance_deg', yaw_tolerance_deg),
                            ('max_vx', max_vx), ('max_vy', max_vy),
                            ('max_omega', max_omega), ('timeout_s', timeout_s),
                            ('kp', kp), ('kp_yaw', kp_yaw)):
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be a positive finite number')
        for name, value in (('max_vx', max_vx), ('max_vy', max_vy), ('max_omega', max_omega)):
            if value > 0.25:
                raise ValueError(f'{name} exceeds the first-time-on-hardware cap 0.25')
        self.pose_source = pose_source
        self.scan_source = scan_source
        self.pose_guard = pose_guard if pose_guard is not None else PoseJumpGuard()
        self.obstacle_guard = (obstacle_guard if obstacle_guard is not None
                               else ObstacleGuard())
        self.goal_tolerance_m = float(goal_tolerance_m)
        self.yaw_tolerance_deg = float(yaw_tolerance_deg)
        self.max_vx, self.max_vy, self.max_omega = float(max_vx), float(max_vy), float(max_omega)
        self.kp, self.kp_yaw = float(kp), float(kp_yaw)
        self.timeout_s = float(timeout_s)
        self._clock = clock or _monotonic
        self.goal = None
        self.latched = False
        self.fault_reason = None
        self._started_at = None
        self._leg_timeout_s = float(timeout_s)
        self.steps = 0

    # --- lifecycle --------------------------------------------------------
    def begin(self, goal, *, timeout_s=None):
        """Start one navigation leg towards (x, y, yaw) in metres/radians."""
        if (not isinstance(goal, (list, tuple)) or len(goal) != 3
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in goal)):
            raise ValueError('goal must be three finite numbers (x, y, yaw)')
        self.goal = (float(goal[0]), float(goal[1]), float(goal[2]))
        self._started_at = float(self._clock())
        self._leg_timeout_s = float(timeout_s) if timeout_s is not None else self.timeout_s
        self.pose_guard.reset()
        return {'goal': self.goal, 'timeout_s': self._leg_timeout_s}

    def _trip(self, reason):
        if not self.latched:
            self.latched = True
            self.fault_reason = reason
        return self.fault_reason

    # --- guard helpers ----------------------------------------------------
    @staticmethod
    def _normalize_pose(sample):
        if not isinstance(sample, dict):
            return None
        try:
            x = float(sample['x'])
            y = float(sample['y'])
            yaw = float(sample.get('yaw', 0.0))
            stamp = float(sample['captured_at'])
        except (KeyError, TypeError, ValueError):
            return None
        if not all(math.isfinite(v) for v in (x, y, yaw, stamp)):
            return None
        return x, y, yaw, stamp

    @staticmethod
    def _front_range(scan):
        ranges = scan.get('ranges')
        try:
            angle_min = float(scan.get('angle_min'))
            increment = float(scan.get('angle_increment'))
            mount_yaw = float(scan.get('mount_yaw', 0.0))
        except (TypeError, ValueError):
            return None
        if not isinstance(ranges, (list, tuple)) or not ranges:
            return None
        best = None
        for index, raw in enumerate(ranges):
            angle = angle_min + index * increment + mount_yaw
            delta = math.atan2(math.sin(angle), math.cos(angle))
            if abs(math.degrees(delta)) > FRONT_HALF_WIDTH_DEG:
                continue
            if type(raw) not in (int, float) or not math.isfinite(raw) or raw < 0:
                continue
            best = raw if best is None else min(best, raw)
        return None if best is None else float(best)

    def _step(self, now, twist, lidar, pose, *, arrived=False, blocked=False,
              fault=None, reason=''):
        return {'now': now, 'twist': twist, 'lidar_front_m': lidar, 'pose': pose,
                'arrived': bool(arrived), 'blocked': bool(blocked),
                'fault': fault, 'reason': reason}

    # --- one tick ---------------------------------------------------------
    def next(self):
        """Return one plan step: twist plus the evidence it was gated on."""
        now = float(self._clock())
        zero = (0.0, 0.0, 0.0)
        if self.goal is None:
            return self._step(now, zero, None, None, blocked=True, fault='not_started',
                              reason='begin() was never called')
        if self.latched:
            return self._step(now, zero, None, None, blocked=True,
                              fault=self.fault_reason, reason=self.fault_reason)
        if now - self._started_at > self._leg_timeout_s:
            self._trip('nav_timeout')
            return self._step(now, zero, None, None, blocked=True, fault='nav_timeout',
                              reason='navigation leg exceeded its timeout')
        sample = self.pose_source()
        pose = self._normalize_pose(sample)
        if pose is None:
            return self._step(now, zero, None, None, blocked=True,
                              reason='pose_missing')
        x, y, yaw, stamp = pose
        ok, reason = self.pose_guard.check(x, y, stamp)
        if not ok:
            self._trip('pose_jump')
            return self._step(now, zero, None, (x, y, yaw), blocked=True,
                              fault='pose_jump', reason=str(reason))
        scan = self.scan_source() if self.scan_source is not None else None
        if not isinstance(scan, dict):
            return self._step(now, zero, None, (x, y, yaw), blocked=True,
                              reason='no_scan')
        goal_x, goal_y, goal_yaw = self.goal
        dx, dy = goal_x - x, goal_y - y
        distance = math.hypot(dx, dy)
        cos_yaw, sin_yaw = math.cos(yaw), math.sin(yaw)
        err_x = cos_yaw * dx + sin_yaw * dy
        err_y = -sin_yaw * dx + cos_yaw * dy
        err_yaw = math.atan2(math.sin(goal_yaw - yaw), math.cos(goal_yaw - yaw))
        arrived = (distance <= self.goal_tolerance_m
                   and abs(math.degrees(err_yaw)) <= self.yaw_tolerance_deg)
        if arrived:
            twist = zero
        else:
            twist = (
                _clamp(self.kp * err_x, self.max_vx),
                _clamp(self.kp * err_y, self.max_vy),
                _clamp(self.kp_yaw * err_yaw, self.max_omega),
            )
        allowed, _action, gate_reason = self.obstacle_guard.gate(*twist, scan)
        if not allowed:
            reason = gate_reason if str(gate_reason).startswith('obstacle') else 'scan_' + str(gate_reason)
            return self._step(now, zero, self._front_range(scan), (x, y, yaw),
                              blocked=True, reason=reason)
        self.steps += 1
        return self._step(now, twist, self._front_range(scan), (x, y, yaw),
                          arrived=arrived, reason='clear' if not arrived else 'arrived')

    def report(self):
        return {
            'goal': None if self.goal is None else list(self.goal),
            'steps': self.steps,
            'latched': bool(self.latched),
            'fault_reason': self.fault_reason,
            'motion_enabled': False,
            'hardware_qualified': False,
        }


def _clamp(value, limit):
    limit = abs(float(limit))
    return max(-limit, min(limit, float(value)))


def _monotonic():
    import time
    return time.monotonic()
