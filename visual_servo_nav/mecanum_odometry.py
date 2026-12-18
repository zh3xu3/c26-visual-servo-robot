"""Mecanum wheel-encoder dead-reckoning odometry from STM32 build5 $C26DIAG! telemetry.

In C26 STM32 build5 (``app_motor.c``), left-side motors A (FL) and C (RL) are mounted
180 deg mirrored relative to right-side motors B (FR) and D (RR), so ``$C26DIAG!``
reports negated encoder speeds on channels 0 and 2 when driving forward:
    tg_mmps = [+100, +100, +100, +100]  ->  rt_mmps ≈ [-100, +100, -100, +100]

This module applies the verified per-wheel sign convention ``(-1, +1, -1, +1)``,
computes exact inverse mecanum kinematics ``(vx, vy, omega)``, and integrates SE(2)
pose ``(x, y, yaw)`` with midpoint (RK2) integration while rejecting stale/regressing
timestamps so it plugs directly into ``NavAdapter`` and ``PoseJumpGuard``.
"""
from __future__ import annotations

import math

DEFAULT_WHEEL_BASE_M = 0.225
DEFAULT_TRACK_WIDTH_M = 0.205
# Verified on real STM32 build5: left wheels A(0), C(2) report negated rt_mmps.
DEFAULT_ENCODER_SIGNS = (-1, 1, -1, 1)


def _is_finite(val):
    return type(val) in (int, float) and not isinstance(val, bool) and math.isfinite(float(val))


def _wrap_angle(rad: float) -> float:
    return math.atan2(math.sin(rad), math.cos(rad))


def wheels_to_body_twist(
    wheel_speeds_mps,
    *,
    wheel_base_m: float = DEFAULT_WHEEL_BASE_M,
    track_width_m: float = DEFAULT_TRACK_WIDTH_M,
    encoder_signs=DEFAULT_ENCODER_SIGNS,
):
    """Inverse mecanum kinematics: 4 signed wheel speeds (m/s) -> ``(vx, vy, omega)``.

    Matches ``c26_isaac.control_link.wheel_speeds``:
        vA = vx - vy - omega * L
        vB = vx + vy + omega * L
        vC = vx + vy - omega * L
        vD = vx - vy + omega * L
    where ``L = (wheel_base_m + track_width_m) / 2``.
    """
    if not isinstance(wheel_speeds_mps, (list, tuple)) or len(wheel_speeds_mps) != 4:
        raise ValueError('expected 4 wheel speeds [A, B, C, D] in m/s')
    if not isinstance(encoder_signs, (list, tuple)) or len(encoder_signs) != 4:
        raise ValueError('encoder_signs must be a 4-tuple of +1/-1')
    if any(s not in (-1, 1) for s in encoder_signs):
        raise ValueError('encoder_signs entries must be +1 or -1')
    if not (_is_finite(wheel_base_m) and _is_finite(track_width_m)) or wheel_base_m <= 0 or track_width_m <= 0:
        raise ValueError('positive finite wheel_base_m and track_width_m required')
    if any(not _is_finite(v) for v in wheel_speeds_mps):
        raise ValueError('all wheel speeds must be finite numbers')

    vA, vB, vC, vD = [float(v) * int(s) for v, s in zip(wheel_speeds_mps, encoder_signs)]
    half_sum = 0.5 * (float(wheel_base_m) + float(track_width_m))
    vx = 0.25 * (vA + vB + vC + vD)
    vy = 0.25 * (-vA + vB + vC - vD)
    omega = 0.25 * (-vA + vB - vC + vD) / half_sum
    return float(vx), float(vy), float(omega)


class MecanumOdometry:
    """SE(2) dead-reckoning odometry fed by live ``$C26DIAG!`` wheel speeds."""

    def __init__(
        self,
        *,
        wheel_base_m: float = DEFAULT_WHEEL_BASE_M,
        track_width_m: float = DEFAULT_TRACK_WIDTH_M,
        encoder_signs=DEFAULT_ENCODER_SIGNS,
        max_dt_s: float = 0.5,
        initial_pose=(0.0, 0.0, 0.0),
    ):
        if not (_is_finite(max_dt_s) and float(max_dt_s) > 0.0):
            raise ValueError('max_dt_s must be a positive finite number')
        if not (isinstance(initial_pose, (list, tuple)) and len(initial_pose) == 3
                and all(_is_finite(v) for v in initial_pose)):
            raise ValueError('initial_pose must be 3 finite numbers (x, y, yaw)')
        # Validate geometry & signs eagerly.
        wheels_to_body_twist([0.0, 0.0, 0.0, 0.0], wheel_base_m=wheel_base_m,
                             track_width_m=track_width_m, encoder_signs=encoder_signs)
        self.wheel_base_m = float(wheel_base_m)
        self.track_width_m = float(track_width_m)
        self.encoder_signs = tuple(int(s) for s in encoder_signs)
        self.max_dt_s = float(max_dt_s)

        self.x = float(initial_pose[0])
        self.y = float(initial_pose[1])
        self.yaw = _wrap_angle(float(initial_pose[2]))
        self.vx = 0.0
        self.vy = 0.0
        self.omega = 0.0
        self.last_t: float | None = None
        self.last_seq: int | None = None
        self.source = 'init'
        self.updates = 0
        self.dropped_gaps = 0

    def reset(self, *, x=0.0, y=0.0, yaw=0.0, now=None):
        self.x = float(x)
        self.y = float(y)
        self.yaw = _wrap_angle(float(yaw))
        self.vx = self.vy = self.omega = 0.0
        self.last_t = None if now is None else float(now)
        self.last_seq = None
        self.source = 'reset'
        return self.pose()

    def _integrate(self, vx: float, vy: float, omega: float, now: float, source: str):
        if not _is_finite(now):
            raise ValueError('timestamp must be finite')
        t = float(now)
        if self.last_t is None:
            self.last_t = t
            self.vx, self.vy, self.omega = float(vx), float(vy), float(omega)
            self.source = source
            return self.pose()
        dt = t - self.last_t
        if dt < 0.0:
            # Regressing clock: never integrate backward.
            return self.pose()
        if dt > self.max_dt_s:
            # Large gap: re-anchor clock without teleporting pose.
            self.dropped_gaps += 1
            self.last_t = t
            self.vx, self.vy, self.omega = float(vx), float(vy), float(omega)
            self.source = source
            return self.pose()
        if dt > 0.0:
            # Midpoint RK2 integration using average velocity over the interval.
            vx_m = 0.5 * (self.vx + float(vx))
            vy_m = 0.5 * (self.vy + float(vy))
            om_m = 0.5 * (self.omega + float(omega))
            yaw_mid = self.yaw + 0.5 * om_m * dt
            c, s = math.cos(yaw_mid), math.sin(yaw_mid)
            self.x += (c * vx_m - s * vy_m) * dt
            self.y += (s * vx_m + c * vy_m) * dt
            self.yaw = _wrap_angle(self.yaw + om_m * dt)
            self.updates += 1
        self.last_t = t
        self.vx, self.vy, self.omega = float(vx), float(vy), float(omega)
        self.source = source
        return self.pose()

    def update_from_wheels(self, wheel_speeds_mps, now: float, *, seq=None):
        """Update odometry from measured ``rt_mps`` (4 wheel speeds in m/s)."""
        if seq is not None and self.last_seq is not None and int(seq) == self.last_seq:
            return self.pose()
        vx, vy, omega = wheels_to_body_twist(
            wheel_speeds_mps,
            wheel_base_m=self.wheel_base_m,
            track_width_m=self.track_width_m,
            encoder_signs=self.encoder_signs,
        )
        if seq is not None:
            self.last_seq = int(seq)
        return self._integrate(vx, vy, omega, now, 'c26diag')

    def update_from_feedback(self, feedback: dict, *, fallback_now: float | None = None):
        """Consume ``MotionLink.wheel_feedback()`` dict directly."""
        if not isinstance(feedback, dict):
            return self.pose()
        speeds = feedback.get('wheel_speeds')
        if speeds is None:
            return self.pose()
        t = feedback.get('captured_at', fallback_now)
        if t is None:
            return self.pose()
        return self.update_from_wheels(speeds, float(t), seq=feedback.get('seq'))

    def update_from_twist(self, vx: float, vy: float, omega: float, now: float):
        """Fallback commanded-twist integration (used in dry-run or before diag)."""
        if not all(_is_finite(v) for v in (vx, vy, omega)):
            raise ValueError('finite twist required')
        return self._integrate(float(vx), float(vy), float(omega), float(now), 'commanded')

    def pose(self):
        """Pose dict directly compatible with ``NavAdapter`` and ``PoseJumpGuard``."""
        return {
            'x': round(self.x, 5),
            'y': round(self.y, 5),
            'yaw': round(self.yaw, 5),
            'yaw_deg': round(math.degrees(self.yaw), 2),
            'vx': round(self.vx, 4),
            'vy': round(self.vy, 4),
            'omega': round(self.omega, 4),
            'captured_at': 0.0 if self.last_t is None else float(self.last_t),
            'source': self.source,
            'updates': int(self.updates),
        }
