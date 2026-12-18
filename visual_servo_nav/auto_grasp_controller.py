"""Integrated C26 autonomous search -> approach -> Scheme-3 orbit -> 4-axis grasp controller.

Composes the verified C26 building blocks into one runnable, testable, fail-closed loop:

    IDLE -> ARM_TO_SEARCH -> SCAN_NEAR -> SCAN_FAR -> SEARCH_SPIN -> APPROACH_FAR
         -> BRAKE_AND_PITCH_DOWN -> FINE_ALIGN_AND_ORBIT -> STOP_AND_PLAN
         -> GRASP_EXEC -> VISUAL_VERIFY -> DONE
    terminal latches: FAULT_STOP, ESTOP_LOCKED

Three supervised run modes:
  * ``dry_run``    — zero serial/hardware writes; computes live perception, state,
                     planned twists, and 4-axis grasp plans for operator inspection.
  * ``align_only`` — drives the real robot through search, far approach, pitch-down,
                     Scheme-3 mecanum orbit, and metric PBVS arrival at
                     ``(X=170 mm, Y=0 mm, |theta|<=15 deg)``, then stops cleanly
                     without executing the arm descent.
  * ``full_grasp`` — completes the full autonomous search, Scheme-3 orbit alignment,
                     90 deg vertical-priority 4-axis grasp with axial fingertip
                     compensation, lift, and visual grasp verification (bounded retry).

Safety contract (fail closed):
  * Real motion (``mode != 'dry_run'``) requires ``chassis_calibrated=True``, an
    armed persistent ``MotionLink``, and an ``ArmExecutor``; ``full_grasp`` also
    requires a persisted gripper calibration unless explicitly overridden in dry-run.
  * Broken wrist-roll channel ``ID 4`` is structurally excluded everywhere.
  * Every servo wait feeds zero-wheel keepalive at <= 0.10 s cadence so STM32's
    500 ms watchdog and MotionLink's 300 ms expiry stay satisfied while checking
    E-stop within 50 ms.
  * Any E-stop, obstacle breach, frame staleness, target-loss timeout, IK failure,
    or serial error immediately sends zero wheels + ``$DST!`` and latches terminal.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import inspect
import math
import threading
import time
import cv2
import numpy as np

from visual_servo_nav.cube_yaw_estimator import (
    ALIGN_POSE_PWMS,
    DEFAULT_DETECTOR_URL,
    SEARCH_POSE_PWMS,
    analyze_cube_scene,
    base_plane_to_pixel,
    normalize_theta_deg,
)
from visual_servo_nav.mecanum_odometry import MecanumOdometry, _wrap_angle
from visual_servo_nav.obstacles import ObstacleGuard

DISABLED_CHANNEL = 4
GRIPPER_CHANNEL = 5
ADAPTIVE_MIN_STEP_MS = 450
ADAPTIVE_MAX_STEP_MS = 3000
LIFT_STREAMLINE_SLACK_PWM = 60
THETA_WRAP_DEG = 90.0
SUPPORTED_MODES = ('dry_run', 'align_only', 'full_grasp')
# ``onnx_4dof`` is the accepted v1 policy (target[1,5], millimetres); ``onnx_4dof_v2``
# is the accepted 180 deg vertical-priority + axial tip-offset policy
# (target[1,6], metres + two stage flags + tip offset).  ``analytic_ik`` is unchanged.
SUPPORTED_SOLVERS = ('analytic_ik', 'onnx_4dof', 'onnx_4dof_v2', 'onnx_4dof_v3')
SUPPORTED_COLORS = ('red', 'blue', 'any')


class AutoGraspState(str, Enum):
    IDLE = 'IDLE'
    ARM_TO_SEARCH = 'ARM_TO_SEARCH'
    SCAN_NEAR = 'SCAN_NEAR'
    SCAN_FAR = 'SCAN_FAR'
    SEARCH_SPIN = 'SEARCH_SPIN'
    APPROACH_FAR = 'APPROACH_FAR'
    BRAKE_AND_PITCH_DOWN = 'BRAKE_AND_PITCH_DOWN'
    FINE_ALIGN_AND_ORBIT = 'FINE_ALIGN_AND_ORBIT'
    STOP_AND_PLAN = 'STOP_AND_PLAN'
    GRASP_EXEC = 'GRASP_EXEC'
    VISUAL_VERIFY = 'VISUAL_VERIFY'
    RETURN_TO_DROP = 'RETURN_TO_DROP'
    RELEASE_AT_DROP = 'RELEASE_AT_DROP'
    RETURN_TO_SEARCH = 'RETURN_TO_SEARCH'
    DONE = 'DONE'
    FAULT_STOP = 'FAULT_STOP'
    ESTOP_LOCKED = 'ESTOP_LOCKED'


TERMINAL_STATES = (
    AutoGraspState.DONE,
    AutoGraspState.FAULT_STOP,
    AutoGraspState.ESTOP_LOCKED,
)


def _clamp(val, lo, hi):
    return max(lo, min(hi, float(val)))


def _is_finite_num(val):
    return type(val) in (int, float) and not isinstance(val, bool) and math.isfinite(float(val))


class TwistSlewLimiter:
    """Per-axis chassis twist slew-rate limiter with immediate zero-twist bypass.

    Safety contract: a zero twist (0, 0, 0) -- including braking and E-stop
    commands -- always bypasses the ramp and returns exact zeros immediately.
    When no elapsed time is available (``dt_s`` is None or <= 0) the limiter has
    no time base to bound a rate and passes the target through unchanged.
    """

    def __init__(self, max_dvx_per_s=0.35, max_dvy_per_s=0.30,
                 max_domega_per_s=0.90):
        for name, val in (
            ('max_dvx_per_s', max_dvx_per_s),
            ('max_dvy_per_s', max_dvy_per_s),
            ('max_domega_per_s', max_domega_per_s),
        ):
            if not _is_finite_num(val) or float(val) <= 0.0:
                raise ValueError(f'{name} must be a positive finite number')
        self.max_dvx_per_s = float(max_dvx_per_s)
        self.max_dvy_per_s = float(max_dvy_per_s)
        self.max_domega_per_s = float(max_domega_per_s)
        self._last = (0.0, 0.0, 0.0)

    @property
    def current(self):
        return self._last

    def reset(self):
        self._last = (0.0, 0.0, 0.0)

    def limit(self, twist, dt_s=None):
        if not (isinstance(twist, (list, tuple)) and len(twist) >= 3):
            raise ValueError('twist must be a 3-tuple (vx, vy, omega)')
        vals = []
        for raw in twist[:3]:
            if not _is_finite_num(raw):
                raise ValueError('twist components must be finite numbers')
            vals.append(float(raw))
        target = (vals[0], vals[1], vals[2])
        if all(abs(v) <= 1e-9 for v in target):
            self._last = (0.0, 0.0, 0.0)
            return (0.0, 0.0, 0.0)
        if dt_s is None or not _is_finite_num(dt_s) or float(dt_s) <= 0.0:
            self._last = target
            return target
        dt = float(dt_s)
        limits = (
            self.max_dvx_per_s * dt,
            self.max_dvy_per_s * dt,
            self.max_domega_per_s * dt,
        )
        out = []
        for prev, tgt, max_step in zip(self._last, target, limits):
            delta = tgt - prev
            if abs(delta) <= max_step:
                out.append(tgt)
            else:
                out.append(prev + math.copysign(max_step, delta))
        self._last = (out[0], out[1], out[2])
        return self._last

    def apply(self, twist, dt_s=None):
        return self.limit(twist, dt_s)

    def update(self, twist, dt_s=None):
        return self.limit(twist, dt_s)


@dataclass(frozen=True)
class AutoGraspConfig:
    """Validated tuning and safety caps for the integrated search-and-grasp loop."""

    color: str = 'any'
    mode: str = 'dry_run'
    solver: str = 'analytic_ik'
    preferred_pitch_deg: float = 180.0
    object_height_mm: float = 30.0
    grasp_waist_offset_mm: float = 15.0
    grasp_x_offset_mm: float = 0.0
    grasp_y_offset_mm: float = 0.0
    target_grasp_x_mm: float = 170.0
    target_grasp_y_mm: float = 0.0
    align_tol_x_mm: float = 6.0
    align_tol_y_mm: float = 6.0
    orbit_trigger_deg: float = 10.0
    orbit_exit_deg: float = 7.0
    far_switch_v_px: float = 380.0
    far_switch_x_mm: float = 340.0
    max_vx_far: float = 0.12
    max_vx_near: float = 0.07
    max_vy_near: float = 0.06
    max_omega_search: float = 0.22
    max_omega_near: float = 0.22
    kp_cx_omega: float = 0.0012
    kp_x_near: float = 0.75
    kp_y_near: float = 0.75
    kp_orbit_omega: float = 0.008
    cx_deadband_px: float = 18.0
    search_confirm_frames: int = 2
    align_confirm_frames: int = 3
    stillstand_max_mps: float = 0.015
    stillstand_samples: int = 2
    brake_timeout_s: float = 2.0
    task_timeout_s: float = 60.0
    near_loss_timeout_s: float = 1.5
    frame_max_age_s: float = 0.75
    obstacle_stop_m: float = 0.18
    verify_absent_radius_mm: float = 45.0
    max_grasp_retries: int = 1
    servo_settle_s: float = 0.9
    grasp_step_duration_ms: int = 1200
    close_gripper_duration_ms: int = 1000
    pregrasp_clearance_mm: float = 55.0
    allow_hsv_fallback: bool = False
    allow_no_lidar: bool = False
    require_gripper_calibrated: bool = True
    loop_period_s: float = 0.08
    search_spin_direction: int = 1  # +1 CCW, -1 CW
    return_to_drop: bool = False
    drop_zone_xy_m: tuple = (0.0, 0.0)
    drop_zone_yaw_rad: float = 0.0
    drop_tolerance_m: float = 0.05
    drop_yaw_tol_deg: float = 10.0
    target_cubes: int = 1
    release_backup_m: float = 0.12
    # Near-to-far smart search: SCAN_NEAR (ALIGN_POSE) -> SCAN_FAR (SEARCH_POSE + base
    # yaw sweep) -> SEARCH_SPIN (segmented chassis turn with periodic re-check pause).
    smart_search: bool = True
    scan_near_min_mm: float = 120.0
    scan_near_max_mm: float = 350.0
    scan_near_scan_frames: int = 4
    base_yaw_center_pwm: int = 1500
    base_yaw_left_pwm: int = 1720
    base_yaw_right_pwm: int = 1280
    scan_far_dwell_frames: int = 4
    search_spin_segment_ticks: int = 12
    search_spin_pause_ticks: int = 4
    far_side_reacquire_s: float = 1.0
    # Smooth grasp execution: adaptive per-step timing and lift -> verify streamline.
    streamline_lift_to_verify: bool = True
    adaptive_step_duration: bool = True
    min_step_duration_ms: int = 450
    step_duration_ms_per_pwm: float = 4.5
    # Adaptive dual-model perception: SCAN_FAR uses search640 at long range with
    # automatic graceful fallback to the fast grasp320 model.
    use_search640_far: bool = True
    # Multi-cube target lock: nearest-neighbor radius around the last locked base (X, Y).
    target_lock_radius_mm: float = 70.0
    # Chassis twist slew-rate limiter and gentle near-field PD derivative damping.
    enable_slew_limiter: bool = True
    max_dvx_per_s: float = 0.35
    max_dvy_per_s: float = 0.30
    max_domega_per_s: float = 0.90
    kd_x_near: float = 0.06
    kd_y_near: float = 0.06

    def __post_init__(self):
        if self.color not in SUPPORTED_COLORS:
            raise ValueError(f'color must be one of {SUPPORTED_COLORS}')
        if self.mode not in SUPPORTED_MODES:
            raise ValueError(f'mode must be one of {SUPPORTED_MODES}')
        if self.solver not in SUPPORTED_SOLVERS:
            raise ValueError(f'solver must be one of {SUPPORTED_SOLVERS}')
        if not _is_finite_num(self.preferred_pitch_deg) or not (115.0 <= self.preferred_pitch_deg <= 185.0):
            raise ValueError('preferred_pitch_deg must be in [115, 185]')
        for name in (
            'object_height_mm', 'target_grasp_x_mm', 'align_tol_x_mm', 'align_tol_y_mm',
            'orbit_trigger_deg', 'orbit_exit_deg', 'far_switch_v_px', 'far_switch_x_mm',
            'max_vx_far', 'max_vx_near', 'max_vy_near', 'max_omega_search', 'max_omega_near',
            'kp_cx_omega', 'kp_x_near', 'kp_y_near', 'kp_orbit_omega', 'stillstand_max_mps',
            'brake_timeout_s', 'task_timeout_s', 'near_loss_timeout_s', 'frame_max_age_s',
            'obstacle_stop_m', 'verify_absent_radius_mm', 'loop_period_s', 'pregrasp_clearance_mm',
            'scan_near_min_mm', 'scan_near_max_mm', 'far_side_reacquire_s',
            'target_lock_radius_mm', 'max_dvx_per_s', 'max_dvy_per_s', 'max_domega_per_s',
        ):
            val = getattr(self, name)
            if not _is_finite_num(val) or float(val) <= 0.0:
                raise ValueError(f'{name} must be a positive finite number')
        if self.scan_near_min_mm >= self.scan_near_max_mm:
            raise ValueError('scan_near_max_mm must be > scan_near_min_mm')
        if not _is_finite_num(self.step_duration_ms_per_pwm) \
                or not (0.5 <= float(self.step_duration_ms_per_pwm) <= 20.0):
            raise ValueError('step_duration_ms_per_pwm must be in [0.5, 20]')
        for flag_name in ('smart_search', 'streamline_lift_to_verify', 'adaptive_step_duration',
                          'use_search640_far', 'enable_slew_limiter'):
            if type(getattr(self, flag_name)) is not bool:
                raise ValueError(f'{flag_name} must be a boolean')
        for name in ('kd_x_near', 'kd_y_near'):
            val = getattr(self, name)
            if not _is_finite_num(val) or not (0.0 <= float(val) <= 0.5):
                raise ValueError(f'{name} must be in [0, 0.5]')
        for pwm_name in ('base_yaw_center_pwm', 'base_yaw_left_pwm', 'base_yaw_right_pwm'):
            val = getattr(self, pwm_name)
            if type(val) is not int or not (900 <= val <= 2100):
                raise ValueError(f'{pwm_name} must be an integer in [900, 2100]')
        if self.base_yaw_left_pwm == self.base_yaw_right_pwm:
            raise ValueError('base_yaw_left_pwm and base_yaw_right_pwm must differ')
        if not _is_finite_num(self.grasp_waist_offset_mm) or self.grasp_waist_offset_mm < 0.0:
            raise ValueError('grasp_waist_offset_mm must be >= 0')
        if not _is_finite_num(self.grasp_x_offset_mm) or not (-60.0 <= float(self.grasp_x_offset_mm) <= 60.0):
            raise ValueError('grasp_x_offset_mm must be in [-60, 60]')
        if not _is_finite_num(self.grasp_y_offset_mm) or not (-40.0 <= float(self.grasp_y_offset_mm) <= 40.0):
            raise ValueError('grasp_y_offset_mm must be in [-40, 40]')
        if not _is_finite_num(self.servo_settle_s) or self.servo_settle_s < 0.0:
            raise ValueError('servo_settle_s must be >= 0')
        if self.orbit_exit_deg > self.orbit_trigger_deg:
            raise ValueError('orbit_exit_deg must be <= orbit_trigger_deg')
        if self.max_vx_far > 0.20 or self.max_vx_near > 0.15 or self.max_vy_near > 0.12:
            raise ValueError('linear speed cap exceeds supervised lab safety limit')
        if self.max_omega_search > 0.35 or self.max_omega_near > 0.35:
            raise ValueError('angular speed cap exceeds supervised lab safety limit')
        if self.search_spin_direction not in (-1, 1):
            raise ValueError('search_spin_direction must be +1 or -1')
        for name, lo, hi in (
            ('search_confirm_frames', 1, 10),
            ('align_confirm_frames', 1, 10),
            ('stillstand_samples', 1, 10),
            ('max_grasp_retries', 0, 3),
            ('grasp_step_duration_ms', ADAPTIVE_MIN_STEP_MS, ADAPTIVE_MAX_STEP_MS),
            ('close_gripper_duration_ms', 500, 3000),
            ('target_cubes', 1, 5),
            ('scan_near_scan_frames', 1, 30),
            ('scan_far_dwell_frames', 1, 30),
            ('search_spin_segment_ticks', 1, 100),
            ('search_spin_pause_ticks', 1, 50),
            ('min_step_duration_ms', ADAPTIVE_MIN_STEP_MS, ADAPTIVE_MAX_STEP_MS),
        ):
            val = getattr(self, name)
            if type(val) is not int or not (lo <= val <= hi):
                raise ValueError(f'{name} must be an integer in [{lo}, {hi}]')
        if self.min_step_duration_ms > self.grasp_step_duration_ms:
            raise ValueError('min_step_duration_ms must be <= grasp_step_duration_ms')
        if not (isinstance(self.drop_zone_xy_m, (list, tuple)) and len(self.drop_zone_xy_m) == 2
                and all(_is_finite_num(v) for v in self.drop_zone_xy_m)):
            raise ValueError('drop_zone_xy_m must be two finite metres (x, y)')
        if not _is_finite_num(self.drop_zone_yaw_rad):
            raise ValueError('drop_zone_yaw_rad must be finite')
        if not (_is_finite_num(self.drop_tolerance_m) and self.drop_tolerance_m > 0.0):
            raise ValueError('drop_tolerance_m must be positive finite')
        if not (_is_finite_num(self.drop_yaw_tol_deg) and 0.0 < self.drop_yaw_tol_deg <= 45.0):
            raise ValueError('drop_yaw_tol_deg must be in (0, 45]')
        if not (_is_finite_num(self.release_backup_m) and 0.0 <= self.release_backup_m <= 0.5):
            raise ValueError('release_backup_m must be in [0, 0.5] m')


# ---------------------------------------------------------------------------
# Pure control laws (deterministic, directly unit-testable)
# ---------------------------------------------------------------------------
def compute_far_approach_twist(detection, base_xyz_mm, cfg: AutoGraspConfig,
                               image_width=640.0):
    """Compute far-stage chassis twist (vx, 0, omega) and switch-to-align trigger.

    During SEARCH_POSE the arm stays fixed with ID 0 = 0 deg so chassis steering
    never fights base_yaw.
    """
    cx = float(detection['cx'])
    cy = float(detection['cy'])
    err_cx = cx - (float(image_width) / 2.0)
    if abs(err_cx) <= cfg.cx_deadband_px:
        omega = 0.0
    else:
        omega = _clamp(-cfg.kp_cx_omega * err_cx, -cfg.max_omega_search, cfg.max_omega_search)

    # Slow down forward drive when target is far off-center so we turn onto it first.
    vx_scale = 1.0 if abs(err_cx) <= 120.0 else 0.35
    vx = _clamp(cfg.max_vx_far * vx_scale, 0.0, cfg.max_vx_far)

    dist_x = None if base_xyz_mm is None else float(base_xyz_mm[0])
    ready_to_switch = bool(
        cy >= cfg.far_switch_v_px
        or (dist_x is not None and math.isfinite(dist_x) and dist_x <= cfg.far_switch_x_mm)
    )
    if ready_to_switch:
        return (0.0, 0.0, 0.0), True, f'switch_ready(cy={cy:.1f}, x_mm={dist_x})'
    return (round(vx, 4), 0.0, round(omega, 4)), False, f'far_track(err_cx={err_cx:+.1f})'


def compute_near_align_orbit_twist(cube, *, orbiting: bool, cfg: AutoGraspConfig,
                                   prev_err_x_mm=None, prev_err_y_mm=None, dt_s=None):
    """Compute closed-loop ALIGN_POSE mecanum twist for Scheme-3 orbit + metric PBVS.

    Returns ``(twist_tuple, next_orbiting, within_tolerance, detail_str)``.

    Kinematics of orbiting around a cube at ``(R, 0)`` in the robot frame:
      To keep the cube centered in front of the robot while orbiting at yaw rate
      ``omega`` (+CCW, -CW), the robot must translate laterally at
      ``vy_orbit = -omega * R``. Radial and lateral P-terms hold ``(X, Y)`` near
      ``(target_grasp_x_mm, target_grasp_y_mm)`` so the cube never leaves the FOV.
    """
    center = cube.get('center_xy_mm')
    if not (isinstance(center, (list, tuple)) and len(center) >= 2):
        return (0.0, 0.0, 0.0), orbiting, False, 'missing_center_xy'
    x_mm, y_mm = float(center[0]), float(center[1])
    if not (math.isfinite(x_mm) and math.isfinite(y_mm)):
        return (0.0, 0.0, 0.0), orbiting, False, 'non_finite_center'

    err_x_mm = x_mm - cfg.target_grasp_x_mm
    err_y_mm = y_mm - cfg.target_grasp_y_mm
    damp_x = 0.0
    damp_y = 0.0
    if (_is_finite_num(prev_err_x_mm) and _is_finite_num(prev_err_y_mm)
            and _is_finite_num(dt_s) and float(dt_s) > 0.0):
        dt = float(dt_s)
        rate_x = ((err_x_mm - float(prev_err_x_mm)) / 1000.0) / dt
        rate_y = ((err_y_mm - float(prev_err_y_mm)) / 1000.0) / dt
        damp_x = _clamp(cfg.kd_x_near * rate_x,
                        -0.5 * cfg.max_vx_near, 0.5 * cfg.max_vx_near)
        damp_y = _clamp(cfg.kd_y_near * rate_y,
                        -0.5 * cfg.max_vy_near, 0.5 * cfg.max_vy_near)
    yaw_conf = bool(cube.get('yaw_confident'))
    theta = cube.get('theta_deg')
    theta_ok = yaw_conf and _is_finite_num(theta)
    theta_f = float(theta) if theta_ok else 0.0

    # Hysteresis on Scheme-3 orbit activation: enter at >20 deg, exit at <=15 deg.
    if orbiting:
        next_orbiting = bool(theta_ok and abs(theta_f) > cfg.orbit_exit_deg)
    else:
        next_orbiting = bool(theta_ok and abs(theta_f) > cfg.orbit_trigger_deg)

    if next_orbiting:
        radius_m = max(0.12, x_mm / 1000.0)
        # Keep vy_orbit within 75% of max_vy_near so lateral centering always has headroom.
        omega_cap = min(cfg.max_omega_near, (cfg.max_vy_near * 0.75) / radius_m)
        omega_mag = min(omega_cap, max(0.10, cfg.kp_orbit_omega * abs(theta_f)))
        omega = math.copysign(omega_mag, theta_f)
        vy_orbit = -omega * radius_m
        vy_center = _clamp(cfg.kp_y_near * (err_y_mm / 1000.0) + damp_y,
                           -cfg.max_vy_near * 0.35, cfg.max_vy_near * 0.35)
        vy = _clamp(vy_orbit + vy_center, -cfg.max_vy_near, cfg.max_vy_near)
        vx = _clamp(cfg.kp_x_near * (err_x_mm / 1000.0) + damp_x,
                    -cfg.max_vx_near, cfg.max_vx_near)
        direction = 'ccw' if omega > 0 else 'cw'
        return (
            (round(vx, 4), round(vy, 4), round(omega, 4)),
            True,
            False,
            f'orbit_{direction}(theta={theta_f:+.1f}deg, X={x_mm:.1f}, Y={y_mm:.1f})',
        )

    within_xy = abs(err_x_mm) <= cfg.align_tol_x_mm and abs(err_y_mm) <= cfg.align_tol_y_mm
    within_yaw = (not theta_ok) or abs(theta_f) <= cfg.orbit_trigger_deg
    if within_xy and within_yaw:
        return (
            (0.0, 0.0, 0.0),
            False,
            True,
            f'aligned(X={x_mm:.1f}, Y={y_mm:.1f}, theta={theta_f:+.1f}deg)',
        )

    vx = 0.0 if abs(err_x_mm) <= cfg.align_tol_x_mm * 0.5 else _clamp(
        cfg.kp_x_near * (err_x_mm / 1000.0) + damp_x, -cfg.max_vx_near, cfg.max_vx_near)
    vy = 0.0 if abs(err_y_mm) <= cfg.align_tol_y_mm * 0.5 else _clamp(
        cfg.kp_y_near * (err_y_mm / 1000.0) + damp_y, -cfg.max_vy_near, cfg.max_vy_near)
    return (
        (round(vx, 4), round(vy, 4), 0.0),
        False,
        False,
        f'pbvs(err_x={err_x_mm:+.1f}mm, err_y={err_y_mm:+.1f}mm, theta={theta_f:+.1f}deg)',
    )


def verify_cube_removed_from_spot(cubes, grasp_xy_mm, *, color='any',
                                  absent_radius_mm=45.0):
    """Visual grasp verification without a hardware width sensor.

    After lifting the cube and returning the camera to ALIGN_POSE (with gripper
    held closed), checks whether a matching cube is still sitting at the original
    desk location. If none remains within ``absent_radius_mm`` of ``grasp_xy_mm``,
    the grasp is visually confirmed.
    """
    gx, gy = float(grasp_xy_mm[0]), float(grasp_xy_mm[1])
    closest = None
    for cube in cubes or []:
        if color != 'any' and cube.get('color') != color:
            continue
        cxy = cube.get('center_xy_mm')
        if not (isinstance(cxy, (list, tuple)) and len(cxy) >= 2):
            continue
        cx, cy = float(cxy[0]), float(cxy[1])
        if not (math.isfinite(cx) and math.isfinite(cy)):
            continue
        dist = math.hypot(cx - gx, cy - gy)
        if closest is None or dist < closest:
            closest = dist
    if closest is not None and closest <= float(absent_radius_mm):
        return {
            'state': 'empty_grasp',
            'grasp_verified': False,
            'closest_remaining_mm': round(closest, 2),
            'reason': f'原抓点 {closest:.1f} mm 处仍检测到目标方块，疑似抓空',
        }
    return {
        'state': 'grasped',
        'grasp_verified': True,
        'closest_remaining_mm': None if closest is None else round(closest, 2),
        'reason': '原桌位方块已离开，视觉确认抓取成功',
    }


def compute_return_to_goal_twist(pose: dict, goal_xy_m, goal_yaw_rad: float, cfg: AutoGraspConfig):
    """Closed-loop mecanum SE(2) controller driving from odometry pose to drop goal."""
    x = float(pose['x'])
    y = float(pose['y'])
    yaw = float(pose['yaw'])
    gx, gy = float(goal_xy_m[0]), float(goal_xy_m[1])
    dx = gx - x
    dy = gy - y
    dist = math.hypot(dx, dy)
    dyaw = _wrap_angle(float(goal_yaw_rad) - yaw)
    if dist <= cfg.drop_tolerance_m and abs(math.degrees(dyaw)) <= cfg.drop_yaw_tol_deg:
        return (0.0, 0.0, 0.0), True, f'drop_arrived(dist={dist*1000:.0f}mm, dyaw={math.degrees(dyaw):+.1f}deg)'

    c, s = math.cos(-yaw), math.sin(-yaw)
    bx = c * dx - s * dy
    by = s * dx + c * dy
    vx = _clamp(0.8 * bx, -cfg.max_vx_far, cfg.max_vx_far)
    vy = _clamp(0.8 * by, -cfg.max_vy_near, cfg.max_vy_near)
    om = _clamp(0.9 * dyaw, -cfg.max_omega_near, cfg.max_omega_near)
    if dist <= cfg.drop_tolerance_m * 0.6:
        vx, vy = 0.0, 0.0
    if abs(math.degrees(dyaw)) <= cfg.drop_yaw_tol_deg * 0.5:
        om = 0.0
    return (
        (round(vx, 4), round(vy, 4), round(om, 4)),
        False,
        f'return_drop(dist={dist*1000:.0f}mm, dyaw={math.degrees(dyaw):+.1f}deg)',
    )


def _apply_signs(twist, signs):
    vx, vy, om = twist
    return (
        0.0 if vx == 0.0 else float(vx) * int(signs.get('vx', 1)),
        0.0 if vy == 0.0 else float(vy) * int(signs.get('vy', 1)),
        0.0 if om == 0.0 else float(om) * int(signs.get('omega', 1)),
    )


def _pose_pwms_with_gripper(base_pose, gripper_pwm):
    out = {int(k): int(v) for k, v in base_pose.items() if int(k) != DISABLED_CHANNEL}
    out[GRIPPER_CHANNEL] = int(gripper_pwm)
    return out


def compute_adaptive_step_duration(pwms, current_pose, cfg: AutoGraspConfig):
    """Derive one supervised servo move duration from the actual PWM delta.

    Small moves (e.g. a 5 deg wrist correction) collapse to the 450 ms floor while
    large moves scale at ``step_duration_ms_per_pwm`` up to ``grasp_step_duration_ms``
    (always clamped to [450, 3000] ms). ``adaptive_step_duration=False`` restores
    the fixed ``grasp_step_duration_ms`` cap for every step.
    """
    if not cfg.adaptive_step_duration:
        return int(_clamp(int(cfg.grasp_step_duration_ms),
                          ADAPTIVE_MIN_STEP_MS, ADAPTIVE_MAX_STEP_MS))
    max_delta = 0
    for ch_raw, pwm_raw in (pwms or {}).items():
        ch = int(ch_raw)
        if ch == DISABLED_CHANNEL:
            continue
        target = int(pwm_raw)
        current = int(current_pose.get(ch, target))
        max_delta = max(max_delta, abs(target - current))
    lo = max(ADAPTIVE_MIN_STEP_MS, int(cfg.min_step_duration_ms))
    hi = max(lo, min(ADAPTIVE_MAX_STEP_MS, int(cfg.grasp_step_duration_ms)))
    raw = int(round(max_delta * float(cfg.step_duration_ms_per_pwm)))
    return int(_clamp(raw, lo, hi))


def _median_value(values):
    ordered = sorted(float(v) for v in values)
    n = len(ordered)
    if n == 0:
        return None
    mid = n // 2
    if n % 2:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def circular_theta_median_deg(values):
    """Wrap-aware median of square-edge angles modulo 90 deg in (-45, +45].

    Angles are unwrapped relative to the newest sample on the 90 deg circle before
    taking the median, so +44 deg and -44 deg (adjacent edges of the same square)
    never average into a bogus 0 deg or jump across the +/-45 deg seam.
    """
    finite = [normalize_theta_deg(float(v)) for v in values if _is_finite_num(v)]
    if not finite:
        return None
    ref = finite[-1]
    unwrapped = [
        ref + (((float(v) - ref + THETA_WRAP_DEG / 2.0) % THETA_WRAP_DEG) - THETA_WRAP_DEG / 2.0)
        for v in finite
    ]
    med = _median_value(unwrapped)
    return normalize_theta_deg(med)


class PoseMedianFilter:
    """3-frame sliding median filter for (X, Y) with wrap-aware theta filtering."""

    def __init__(self, window=3):
        if type(window) is not int or window < 1:
            raise ValueError('window must be a positive integer')
        self.window = int(window)
        self.reset()

    def reset(self):
        self._xy = []
        self._theta = []

    def sample_count(self):
        return len(self._xy)

    def update(self, cube):
        """Return a filtered copy of ``cube`` without mutating the caller's dict."""
        out = dict(cube or {})
        center = out.get('center_xy_mm')
        if (isinstance(center, (list, tuple)) and len(center) >= 2
                and _is_finite_num(center[0]) and _is_finite_num(center[1])):
            self._xy.append((float(center[0]), float(center[1])))
            self._xy = self._xy[-self.window:]
        if self._xy:
            out['center_xy_mm'] = [
                _median_value([p[0] for p in self._xy]),
                _median_value([p[1] for p in self._xy]),
            ]
        raw_theta = out.get('theta_deg')
        theta_confident = bool(out.get('yaw_confident')) and _is_finite_num(raw_theta)
        if theta_confident:
            self._theta.append(float(raw_theta))
            self._theta = self._theta[-self.window:]
            out['theta_deg'] = circular_theta_median_deg(self._theta)
            out['yaw_confident'] = True
        else:
            out['theta_deg'] = None
            out['yaw_confident'] = False
        out['filter_samples'] = len(self._xy)
        return out


def can_streamline_lift_to_align(lift_pwms, current_pose, align_pose=None, *,
                                 max_slack=60):
    """True when the planned lift lies on the smooth joint path toward ALIGN_POSE.

    When every active joint's lift PWM sits between the grasp pose and ALIGN_POSE
    (within ``max_slack``), the arm can move straight from descend/grasp to the
    closed-gripper ALIGN_POSE observation pose in one supervised step instead of
    stopping at pre-grasp and then moving again to verify.
    """
    align_pose = ALIGN_POSE_PWMS if align_pose is None else align_pose
    if not isinstance(lift_pwms, dict) or not isinstance(current_pose, dict):
        return False
    for ch in (0, 1, 2, 3):
        if ch not in lift_pwms or ch not in align_pose or ch not in current_pose:
            return False
        start = int(current_pose[ch])
        lift = int(lift_pwms[ch])
        target = int(align_pose[ch])
        low = min(start, target) - int(max_slack)
        high = max(start, target) + int(max_slack)
        if not (low <= lift <= high):
            return False
    return True


# ---------------------------------------------------------------------------
# Stateful autonomous search-orbit-grasp controller
# ---------------------------------------------------------------------------
class AutoGraspController:
    """Runnable end-to-end controller supporting dry-run, align-only, and full-grasp."""

    def __init__(
        self,
        *,
        config: AutoGraspConfig,
        kin,
        bridge,
        frame_source,
        detector_fetch=None,
        detector_url=DEFAULT_DETECTOR_URL,
        chassis_signs=None,
        chassis_calibrated=False,
        link=None,
        arm=None,
        scan_source=None,
        obstacle_guard=None,
        odometry=None,
        clock=None,
        sleep=None,
    ):
        if not isinstance(config, AutoGraspConfig):
            raise ValueError('config must be an AutoGraspConfig')
        if kin is None or bridge is None or not callable(frame_source):
            raise ValueError('kin, bridge, and callable frame_source are required')

        self.config = config
        self.kin = kin
        self.bridge = bridge
        self.frame_source = frame_source
        self.detector_fetch = detector_fetch
        self.detector_url = detector_url
        self.chassis_signs = dict(chassis_signs or {'vx': 1, 'vy': 1, 'omega': 1})
        for axis in ('vx', 'vy', 'omega'):
            if self.chassis_signs.get(axis) not in (-1, 1):
                raise ValueError(f'chassis_signs[{axis}] must be +1 or -1')
        self.chassis_calibrated = bool(chassis_calibrated)
        self.motion_enabled = config.mode != 'dry_run'
        self.link = link
        self.arm = arm
        self.scan_source = scan_source
        self.obstacle_guard = obstacle_guard or ObstacleGuard(min_clearance_m=config.obstacle_stop_m)
        self._clock = clock or time.monotonic
        self._sleep = sleep or time.sleep

        if self.motion_enabled:
            if not self.chassis_calibrated:
                raise ValueError('底盘未标定 (calibrated=false)，拒绝进入实机运动模式')
            if self.link is None or not getattr(self.link, 'armed', False):
                raise ValueError('MotionLink 未解锁 (@C26:ARMED:1)，拒绝进入实机运动模式')
            if self.arm is None:
                raise ValueError('缺少 ArmExecutor，拒绝进入实机运动模式')
            if self.scan_source is None and not config.allow_no_lidar:
                raise ValueError('未接入激光雷达 /scan（如在空旷实验室人工监护测试请显式允许无雷达模式）')
            if config.mode == 'full_grasp' and config.require_gripper_calibrated \
                    and not getattr(bridge, 'gripper_calibrated', False):
                raise ValueError('夹爪参数尚未在 8095 标定落盘（当前为默认回退值），拒绝自动实抓')

        self._lock = threading.RLock()
        self._stop_flag = threading.Event()
        self.state = AutoGraspState.IDLE
        self.started_at = None
        self.current_arm_pose = _pose_pwms_with_gripper(
            SEARCH_POSE_PWMS, int(bridge.gripper_cfg['open_pwm']))
        self.orbiting = False
        self.search_streak = 0
        self.align_streak = 0
        self.grasp_retries = 0
        self.scan_near_frames = 0
        self.scan_far_index = 0
        self._scan_far_lifted = False
        self._scan_far_dwell = 0
        self._far_side_hint = None
        self._far_side_deadline = None
        self._search_spin_phase = 'spin'
        self._search_spin_tick = 0
        self._pose_filter = PoseMedianFilter(window=3)
        self.last_arm_step = None
        self.last_target_seen_at = None
        self.last_twist = (0.0, 0.0, 0.0)
        self.last_scene = None
        self.last_plan = None
        self.last_verify = None
        self.last_grasp_xy_mm = None
        self.last_overlay_jpeg = None
        self.last_detail = '就绪（空闲）'
        self.fault_reason = None
        self.hardware_writes = 0
        self.id4_commanded = False
        self.history = []
        self.odometry = odometry if odometry is not None else MecanumOdometry()
        self.cubes_completed = 0
        self._backup_start_xy = None
        self._last_diag_req_at = -1e9
        self.locked_target_xy_mm = None
        self._near_deriv = None
        self.active_detector_model = None
        self._twist_limiter = TwistSlewLimiter(
            max_dvx_per_s=config.max_dvx_per_s,
            max_dvy_per_s=config.max_dvy_per_s,
            max_domega_per_s=config.max_domega_per_s,
        )
        self._last_twist_cmd_at = float(self._clock())

    # --- safety & stop helpers --------------------------------------------
    def request_estop(self, reason='operator_estop'):
        """Immediately halt all motion, send $DST!, and latch ESTOP_LOCKED."""
        self._stop_flag.set()
        self._send_zero_and_stop(latch_state=AutoGraspState.ESTOP_LOCKED, reason=reason)
        return self.snapshot()

    def _record_transition(self, new_state: AutoGraspState, reason=''):
        now = float(self._clock())
        with self._lock:
            prev = self.state
            self.state = new_state
            if new_state == AutoGraspState.FINE_ALIGN_AND_ORBIT:
                self._pose_filter.reset()
                self._near_deriv = None
            self.last_detail = reason or new_state.value
            self.history.append({
                't': round(now - (self.started_at or now), 3),
                'from': prev.value,
                'to': new_state.value,
                'reason': reason,
            })
            self.history = self.history[-120:]

    # --- smart-search helpers ---------------------------------------------
    def _reset_search_spin(self):
        self._search_spin_phase = 'spin'
        self._search_spin_tick = 0

    def _reset_scan_far(self):
        self._scan_far_lifted = False
        self.scan_far_index = 0
        self._scan_far_dwell = 0

    def _scan_far_sequence(self):
        cfg = self.config
        return (
            int(cfg.base_yaw_center_pwm),
            int(cfg.base_yaw_left_pwm),
            int(cfg.base_yaw_right_pwm),
            int(cfg.base_yaw_center_pwm),
        )

    def _scan_far_side_for_yaw(self, yaw_pwm):
        cfg = self.config
        center = int(cfg.base_yaw_center_pwm)
        if int(yaw_pwm) == int(cfg.base_yaw_left_pwm) and int(cfg.base_yaw_left_pwm) != center:
            return 'left'
        if int(yaw_pwm) == int(cfg.base_yaw_right_pwm) and int(cfg.base_yaw_right_pwm) != center:
            return 'right'
        return 'center'

    @staticmethod
    def _target_distance_mm(target):
        if not isinstance(target, dict):
            return None
        for key in ('center_xy_mm', 'center_xyz_mm'):
            center = target.get(key)
            if (isinstance(center, (list, tuple)) and len(center) >= 2
                    and _is_finite_num(center[0]) and _is_finite_num(center[1])):
                return math.hypot(float(center[0]), float(center[1]))
        return None

    def _scan_stage_summary(self):
        cfg = self.config
        if self.state == AutoGraspState.SCAN_NEAR:
            return f'SCAN_NEAR({self.scan_near_frames}/{cfg.scan_near_scan_frames})'
        if self.state == AutoGraspState.SCAN_FAR:
            yaw = int(self.current_arm_pose.get(0, cfg.base_yaw_center_pwm))
            phase = 'lift' if not self._scan_far_lifted else 'sweep'
            return (
                f'SCAN_FAR({phase},step={self.scan_far_index}/{len(self._scan_far_sequence()) - 1},'
                f'yaw={yaw},dwell={self._scan_far_dwell})'
            )
        if self.state == AutoGraspState.SEARCH_SPIN:
            return f'SEARCH_SPIN({self._search_spin_phase},tick={self._search_spin_tick})'
        return ''

    def _send_zero_and_stop(self, *, latch_state: AutoGraspState, reason: str):
        self._clear_target_lock()
        self.last_twist = (0.0, 0.0, 0.0)
        self._twist_limiter.reset()
        if self.motion_enabled and self.link is not None:
            try:
                self.link.submit_twist(0.0, 0.0, 0.0)
            except Exception:  # noqa: BLE001
                pass
            try:
                self.link.stop()
            except Exception:  # noqa: BLE001
                pass
        with self._lock:
            if self.state not in TERMINAL_STATES:
                self.fault_reason = reason
                self._record_transition(latch_state, reason)

    def _fault(self, reason: str):
        self._clear_target_lock()
        self._send_zero_and_stop(latch_state=AutoGraspState.FAULT_STOP, reason=reason)
        return self.state

    def _check_estop_and_timeout(self):
        if self._stop_flag.is_set() or self.state == AutoGraspState.ESTOP_LOCKED:
            self._send_zero_and_stop(latch_state=AutoGraspState.ESTOP_LOCKED,
                                     reason=self.fault_reason or 'operator_estop')
            return False
        if self.started_at is not None and (float(self._clock()) - self.started_at) > self.config.task_timeout_s:
            self._fault(f'task_timeout>{self.config.task_timeout_s}s')
            return False
        return True

    def _submit_twist(self, twist):
        """Submit signed chassis twist (with optional obstacle gate and slew limiter)."""
        signed = _apply_signs(twist, self.chassis_signs)
        if self.scan_source is not None and any(abs(v) > 1e-6 for v in signed):
            scan = self.scan_source()
            if scan is None:
                self._fault('obstacle_scan_missing')
                return False
            allowed, action, reason = self.obstacle_guard.gate(signed[0], signed[1], signed[2], scan)
            if not allowed:
                self._fault(f'obstacle_blocked:{action}:{reason}')
                return False
        if self.config.enable_slew_limiter:
            now = float(self._clock())
            dt = None if self._last_twist_cmd_at is None else (
                now - self._last_twist_cmd_at)
            signed = self._twist_limiter.limit(signed, dt)
            self._last_twist_cmd_at = now
        elif all(abs(float(v)) <= 1e-9 for v in signed):
            self._twist_limiter.reset()
        self.last_twist = signed
        if not self.motion_enabled:
            return True
        if not getattr(self.link, 'armed', False):
            self._fault('motion_link_disarmed')
            return False
        ok = self.link.submit_twist(*signed)
        if not ok:
            self._fault('chassis_submit_twist_failed')
            return False
        self.hardware_writes += 1
        return True

    def _wait_with_keepalive(self, seconds: float):
        """Sleep in <=0.08s slices while feeding zero-wheel keepalive & checking E-stop."""
        if seconds <= 0.0:
            return True
        end = float(self._clock()) + float(seconds)
        while float(self._clock()) < end:
            if not self._check_estop_and_timeout():
                return False
            if self.motion_enabled and self.link is not None:
                if not self.link.submit_twist(0.0, 0.0, 0.0):
                    self._fault('keepalive_zero_twist_failed')
                    return False
                self.hardware_writes += 1
            rem = end - float(self._clock())
            if rem > 0.0:
                self._sleep(min(0.08, rem))
        if not self._check_estop_and_timeout():
            return False
        if self.motion_enabled and self.link is not None and getattr(self.link, 'armed', False):
            if not self.link.submit_twist(0.0, 0.0, 0.0):
                self._fault('keepalive_zero_twist_failed')
                return False
            self.hardware_writes += 1
        return True

    def _execute_arm_step(self, stage: str, pwms: dict, duration_ms: int, *,
                          full_settle: bool = False):
        """Validate (no ID 4) and run one arm move via ArmExecutor (dry-run safe).

        ``full_settle=False`` overlaps the post-call settle wait with time already
        spent inside ``arm.execute_step`` (pacing/reinforce delays) so ordinary
        inter-step transitions do not stack a full dead pause. Critical steps
        (descend before close_gripper, lift before visual capture, verify pose)
        pass ``full_settle=True`` to guarantee a complete settle after the command.
        """
        clean = {}
        for ch_raw, pwm_raw in pwms.items():
            ch = int(ch_raw)
            if ch == DISABLED_CHANNEL:
                self.id4_commanded = True
                self._fault('internal_safety_error:ID4_in_arm_step')
                return False
            clean[ch] = int(pwm_raw)
        dur_ms = int(duration_ms)
        elapsed_s = 0.0
        if self.motion_enabled:
            step_t0 = float(self._clock())
            try:
                res = self.arm.execute_step(stage, clean, dur_ms)
            except Exception as exc:  # noqa: BLE001
                self._fault(f'arm_step_failed({stage}): {exc}')
                return False
            elapsed_s = max(0.0, float(self._clock()) - step_t0)
            if not isinstance(res, dict) or res.get('status') not in ('sent', 'dry_run'):
                self._fault(f'arm_step_rejected({stage}): {res}')
                return False
            self.hardware_writes += 1
        self.current_arm_pose.update(clean)
        with self._lock:
            self.last_arm_step = {
                'stage': str(stage),
                'duration_ms': dur_ms,
                'elapsed_ms': round(elapsed_s * 1000.0, 1),
                'full_settle': bool(full_settle),
                'pwms': dict(clean),
            }
        required = max(self.config.servo_settle_s, dur_ms / 1000.0) if self.motion_enabled else 0.0
        if self.motion_enabled and required > 0.0:
            wait_s = required if full_settle else max(0.0, required - elapsed_s)
            if wait_s > 0.0:
                return self._wait_with_keepalive(wait_s)
        return True

    def _wait_for_stillstand(self):
        """Hold zero wheels until $C26DIAG! reports all 4 wheels stopped (<=15 mm/s)."""
        if not self._submit_twist((0.0, 0.0, 0.0)):
            return False
        if not self.motion_enabled:
            return True
        deadline = float(self._clock()) + self.config.brake_timeout_s
        streak = 0
        last_seq = None
        while float(self._clock()) < deadline:
            if not self._check_estop_and_timeout():
                return False
            if not self.link.submit_twist(0.0, 0.0, 0.0):
                self._fault('brake_zero_twist_failed')
                return False
            if hasattr(self.link, 'request_diag'):
                self.link.request_diag()
            fb = self.link.wheel_feedback() if hasattr(self.link, 'wheel_feedback') else None
            if isinstance(fb, dict) and isinstance(fb.get('wheel_speeds'), list):
                seq = fb.get('seq')
                if seq != last_seq:
                    last_seq = seq
                    max_v = max(abs(float(v)) for v in fb['wheel_speeds'])
                    if max_v <= self.config.stillstand_max_mps:
                        streak += 1
                        if streak >= self.config.stillstand_samples:
                            return True
                    else:
                        streak = 0
            self._sleep(0.12)
        self._fault('stillstand_timeout')
        return False

    # --- perception helper ------------------------------------------------
    def _sense_scene(self, *, plane_offset_mm=None):
        """Capture one frame and run 8098 + Scheme-3 3D cube pose estimation."""
        ka_stop = None
        ka_thread = None
        if (self.motion_enabled and self.link is not None
                and getattr(self.link, 'armed', False)
                and not self._stop_flag.is_set()):
            stationary = all(abs(float(v)) < 1e-6 for v in self.last_twist)
            if stationary:
                try:
                    self.link.submit_twist(0.0, 0.0, 0.0)
                except Exception:  # noqa: BLE001
                    pass
            ka_stop = threading.Event()
            first_wait = 0.08 if stationary else 0.18
            def _sense_zero_ka():
                wait_s = first_wait
                while not ka_stop.wait(wait_s):
                    wait_s = 0.08
                    if self._stop_flag.is_set() or not getattr(self.link, 'armed', False):
                        break
                    try:
                        self.link.submit_twist(0.0, 0.0, 0.0)
                    except Exception:  # noqa: BLE001
                        break
            ka_thread = threading.Thread(target=_sense_zero_ka, daemon=True, name='c26-sense-ka')
            ka_thread.start()
        try:
            return self._sense_scene_inner(plane_offset_mm=plane_offset_mm)
        finally:
            if ka_stop is not None:
                ka_stop.set()
            if ka_thread is not None:
                ka_thread.join(timeout=0.15)

    def _sense_scene_inner(self, *, plane_offset_mm=None):
        frame = None
        last_exc = None
        for attempt in range(2):
            try:
                frame = self.frame_source()
                last_exc = None
                break
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if attempt == 0:
                    self._sleep(0.08)
        if last_exc is not None:
            return None, f'camera_frame_error:{last_exc}'
        if not isinstance(frame, dict) or frame.get('bgr') is None:
            return None, 'camera_frame_unavailable'
        age_s = float(frame.get('age_s', 0.0))
        if not math.isfinite(age_s) or age_s > self.config.frame_max_age_s:
            return None, f'stale_frame(age_s={age_s:.2f})'
        bgr = frame['bgr']
        h, w = bgr.shape[:2]
        off = self.config.object_height_mm if plane_offset_mm is None else float(plane_offset_mm)
        requested_model = self._desired_detector_model()
        model_order = [requested_model]
        if requested_model == 'search640':
            model_order.append('grasp320')
        scene = None
        used_model = requested_model
        for model in model_order:
            scene = analyze_cube_scene(
                bgr,
                dict(self.current_arm_pose),
                self.kin,
                fetch=self._model_fetch_adapter(model),
                url=self.detector_url,
                model=model,
                color=self.config.color,
                allow_hsv_fallback=self.config.allow_hsv_fallback,
                image_size=(w, h),
                object_height_mm=off,
                orbit_trigger_deg=self.config.orbit_trigger_deg,
                target_grasp_x_mm=self.config.target_grasp_x_mm,
            )
            used_model = model
            if model != 'search640' or not self._scene_detector_unavailable(scene):
                break
        with self._lock:
            self.active_detector_model = used_model
        scene['frame_id'] = frame.get('frame_id')
        scene['frame_age_s'] = round(age_s, 4)
        self._render_overlay_jpeg(scene)
        with self._lock:
            self.last_scene = {
                'frame_id': scene['frame_id'],
                'frame_age_s': scene['frame_age_s'],
                'detector': scene['detector'],
                'cubes': scene['cubes'],
                'best': scene['best'],
            }
        return scene, None

    @staticmethod
    def _callable_model_parameter(fetch):
        try:
            sig = inspect.signature(fetch)
        except (TypeError, ValueError):
            return 'none'
        params = list(sig.parameters.values())
        if any(p.kind == p.VAR_KEYWORD for p in params):
            return 'keyword'
        for p in params:
            if p.name == 'model':
                if p.kind == p.POSITIONAL_ONLY:
                    return 'positional'
                if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY):
                    return 'keyword'
        positional = [
            p for p in params
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        ]
        if len(positional) == 1 and positional[0].default is inspect.Parameter.empty:
            return 'positional'
        return 'none'

    def _desired_detector_model(self):
        if (self.config.use_search640_far
                and self.state == AutoGraspState.SCAN_FAR
                and all(abs(float(v)) < 1e-6 for v in self.last_twist)):
            return 'search640'
        return 'grasp320'

    def _model_fetch_adapter(self, model):
        fetch = self.detector_fetch
        if fetch is None:
            return None
        mode = self._callable_model_parameter(fetch)

        def _wrapped():
            if mode == 'keyword':
                payload = fetch(model=model)
            elif mode == 'positional':
                payload = fetch(model)
            else:
                payload = fetch()
            if isinstance(payload, dict):
                if (payload.get('ok') is False
                        or payload.get('available') is False
                        or payload.get('ready') is False
                        or payload.get('error')):
                    raise RuntimeError(
                        str(payload.get('error') or 'detector reported failure'))
            return payload

        return _wrapped

    @staticmethod
    def _scene_detector_unavailable(scene):
        report = (scene or {}).get('detector') if isinstance(scene, dict) else None
        if not isinstance(report, dict):
            return False
        if report.get('ok') is False or report.get('available') is False:
            return True
        if report.get('ok') is None and report.get('reason'):
            return True
        return False

    def _render_overlay_jpeg(self, scene):
        img = scene.get('overlay_bgr')
        if img is None:
            return
        canvas = img.copy()
        vx, vy, om = self.last_twist
        banner = (
            f"STATE:{self.state.value} MODE:{self.config.mode} "
            f"TWIST:({vx:+.2f},{vy:+.2f},{om:+.2f})"
        )
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 24), (15, 22, 30), -1)
        cv2.putText(canvas, banner, (8, 17), cv2.FONT_HERSHEY_SIMPLEX,
                    0.48, (80, 240, 180), 1, cv2.LINE_AA)
        ok, enc = cv2.imencode('.jpg', canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        if ok:
            with self._lock:
                self.last_overlay_jpeg = enc.tobytes()

    def _update_odometry(self):
        """Refresh SE(2) dead-reckoning pose from $C26DIAG! wheel encoders (or fallback twist)."""
        now = float(self._clock())
        if self.motion_enabled and self.link is not None:
            # Pace $C26DIAG! queries (<=4 Hz) and skip during pure arm-move states so
            # STM32's 4-slot UART queue always has headroom for servo frames.
            arm_only_state = self.state in (
                AutoGraspState.ARM_TO_SEARCH,
                AutoGraspState.BRAKE_AND_PITCH_DOWN,
                AutoGraspState.GRASP_EXEC,
                AutoGraspState.VISUAL_VERIFY,
            )
            # While the chassis is moving (no servo frames in flight), sample
            # encoder odometry at the control cadence so smooth slew-limited
            # trajectories do not accumulate closed-loop dead-reckoning drift.
            # Stationary / arm-move states keep the <=4 Hz pacing for UART headroom.
            moving = any(abs(float(v)) > 1e-6 for v in self.last_twist)
            diag_interval = 0.25
            if moving:
                diag_interval = min(
                    0.25, max(0.08, 0.9 * float(self.config.loop_period_s)))
            if (not arm_only_state) and hasattr(self.link, 'request_diag') \
                    and (now - self._last_diag_req_at) >= diag_interval:
                try:
                    self.link.request_diag()
                    self._last_diag_req_at = now
                except Exception:  # noqa: BLE001
                    pass
            fb = self.link.wheel_feedback() if hasattr(self.link, 'wheel_feedback') else None
            if isinstance(fb, dict) and isinstance(fb.get('wheel_speeds'), list) and len(fb['wheel_speeds']) == 4:
                self.odometry.update_from_feedback(fb, fallback_now=now)
                return self.odometry.pose()
        self.odometry.update_from_twist(
            self.last_twist[0], self.last_twist[1], self.last_twist[2], now)
        return self.odometry.pose()

    def _pick_target(self, scene):
        """Return locked nearest cube, else best cube (or projected YOLO bbox centre)."""
        locked = self._pick_locked_cube(scene)
        if locked is not None:
            return locked
        best = scene.get('best')
        if best is not None and best.get('center_xy_mm') is not None:
            return best
        dets = (scene.get('detector') or {}).get('detections') or []
        if not dets:
            return best
        d = dets[0]
        # Project detection center onto cube center plane for far range estimate.
        try:
            proj = self.kin.pixel_to_base_on_plane_mm(
                d['cx'], d['cy'], dict(self.current_arm_pose),
                plane_z_mm=self.kin.desk_z_mm + self.config.grasp_waist_offset_mm,
            )
            bxyz = proj['base_xyz_mm']
        except Exception:  # noqa: BLE001
            bxyz = None
        return {
            'color': d.get('color'),
            'detection': d,
            'center_xy_mm': None if bxyz is None else [bxyz[0], bxyz[1]],
            'center_xyz_mm': bxyz,
            'theta_deg': None,
            'yaw_confident': False,
        }

    def _pick_locked_cube(self, scene):
        lock = self.locked_target_xy_mm
        if not (isinstance(lock, (list, tuple)) and len(lock) >= 2
                and _is_finite_num(lock[0]) and _is_finite_num(lock[1])):
            return None
        lx, ly = float(lock[0]), float(lock[1])
        radius = float(self.config.target_lock_radius_mm)
        chosen = None
        chosen_dist = None
        for cube in (scene or {}).get('cubes') or []:
            if not isinstance(cube, dict):
                continue
            if self.config.color != 'any' and cube.get('color') != self.config.color:
                continue
            center = cube.get('center_xy_mm')
            if not (isinstance(center, (list, tuple)) and len(center) >= 2
                    and _is_finite_num(center[0]) and _is_finite_num(center[1])):
                continue
            dist = math.hypot(float(center[0]) - lx, float(center[1]) - ly)
            if dist <= radius and (chosen_dist is None or dist < chosen_dist):
                chosen = cube
                chosen_dist = dist
        return chosen

    def _update_target_lock(self, target):
        if not isinstance(target, dict):
            return
        xy = target.get('center_xy_mm')
        if not (isinstance(xy, (list, tuple)) and len(xy) >= 2
                and _is_finite_num(xy[0]) and _is_finite_num(xy[1])):
            xy = target.get('center_xyz_mm')
        if not (isinstance(xy, (list, tuple)) and len(xy) >= 2
                and _is_finite_num(xy[0]) and _is_finite_num(xy[1])):
            return
        with self._lock:
            self.locked_target_xy_mm = [float(xy[0]), float(xy[1])]

    def _clear_target_lock(self):
        with self._lock:
            self.locked_target_xy_mm = None

    # --- single tick & full loop ------------------------------------------
    def step(self):
        """Advance the state machine by one perception/control cycle."""
        if self.state in TERMINAL_STATES:
            return self.state
        if self.started_at is None:
            self.started_at = float(self._clock())
        if not self._check_estop_and_timeout():
            return self.state
        self._update_odometry()

        if self.state == AutoGraspState.IDLE:
            self._clear_target_lock()
            self._near_deriv = None
            self._record_transition(AutoGraspState.ARM_TO_SEARCH, 'mission_started')
            return self.state

        if self.state == AutoGraspState.ARM_TO_SEARCH:
            self._clear_target_lock()
            open_pwm = int(self.bridge.gripper_cfg['open_pwm'])
            if self.config.smart_search:
                pose = _pose_pwms_with_gripper(ALIGN_POSE_PWMS, open_pwm)
                stage = 'arm_to_near_scan'
            else:
                pose = _pose_pwms_with_gripper(SEARCH_POSE_PWMS, open_pwm)
                stage = 'arm_to_search'
            if not self._submit_twist((0.0, 0.0, 0.0)):
                return self.state
            dur = compute_adaptive_step_duration(pose, self.current_arm_pose, self.config)
            if not self._execute_arm_step(stage, pose, dur, full_settle=True):
                return self.state
            self.search_streak = 0
            self.scan_near_frames = 0
            self._reset_scan_far()
            self._reset_search_spin()
            self._far_side_hint = None
            self._far_side_deadline = None
            if self.config.smart_search:
                self._record_transition(AutoGraspState.SCAN_NEAR, 'arm_at_align_pose_near_scan')
            else:
                self._record_transition(AutoGraspState.SEARCH_SPIN, 'arm_at_search_pose')
            return self.state

        if self.state == AutoGraspState.SCAN_NEAR:
            if not self._submit_twist((0.0, 0.0, 0.0)):
                return self.state
            scene, err = self._sense_scene(plane_offset_mm=self.config.object_height_mm)
            if err:
                return self._fault(err)
            target = self._pick_target(scene)
            now = float(self._clock())
            dist_mm = self._target_distance_mm(target)
            near_ok = (
                target is not None and dist_mm is not None
                and self.config.scan_near_min_mm <= dist_mm <= self.config.scan_near_max_mm
            )
            if near_ok:
                self.search_streak += 1
                self.last_target_seen_at = now
                if self.search_streak >= self.config.search_confirm_frames:
                    self.align_streak = 0
                    self.orbiting = False
                    self._far_side_hint = None
                    self._far_side_deadline = None
                    self._update_target_lock(target)
                    self._record_transition(
                        AutoGraspState.FINE_ALIGN_AND_ORBIT,
                        f'near_target_acquired(X={dist_mm:.1f}mm)',
                    )
                else:
                    self.last_detail = (
                        f'scan_near_candidate({self.search_streak}/'
                        f'{self.config.search_confirm_frames},X={dist_mm:.1f}mm)'
                    )
                return self.state
            if target is not None and dist_mm is not None:
                self.search_streak = 0
                self.last_detail = (
                    f'scan_near_out_of_range(dist={dist_mm:.1f}mm,'
                    f'band={self.config.scan_near_min_mm:.0f}-{self.config.scan_near_max_mm:.0f}mm)'
                )
            else:
                self.search_streak = 0
            self.scan_near_frames += 1
            if self.scan_near_frames >= self.config.scan_near_scan_frames:
                self._reset_scan_far()
                self._record_transition(AutoGraspState.SCAN_FAR, 'near_scan_no_target')
            elif target is None:
                self.last_detail = (
                    f'scan_near({self.scan_near_frames}/{self.config.scan_near_scan_frames})'
                )
            return self.state

        if self.state == AutoGraspState.SCAN_FAR:
            if not self._scan_far_lifted:
                if not self._submit_twist((0.0, 0.0, 0.0)):
                    return self.state
                center = int(self.config.base_yaw_center_pwm)
                target_pwms = {1: int(SEARCH_POSE_PWMS[1])}
                if int(self.current_arm_pose.get(0, center)) != center:
                    target_pwms[0] = center
                dur = compute_adaptive_step_duration(
                    target_pwms, self.current_arm_pose, self.config)
                if not self._execute_arm_step('pitch_to_search', target_pwms, dur, full_settle=True):
                    return self.state
                self._scan_far_lifted = True
                self.scan_far_index = 0
                self._scan_far_dwell = 0
                self.search_streak = 0
                self.last_detail = f'scan_far_lifted(yaw={center})'
                return self.state
            if not self._submit_twist((0.0, 0.0, 0.0)):
                return self.state
            scene, err = self._sense_scene(plane_offset_mm=self.config.grasp_waist_offset_mm)
            if err:
                return self._fault(err)
            target = self._pick_target(scene)
            now = float(self._clock())
            sequence = self._scan_far_sequence()
            current_yaw = int(self.current_arm_pose.get(0, self.config.base_yaw_center_pwm))
            if target is not None:
                self.search_streak += 1
                self.last_target_seen_at = now
                if self.search_streak >= self.config.search_confirm_frames:
                    side = self._scan_far_side_for_yaw(current_yaw)
                    center = int(self.config.base_yaw_center_pwm)
                    if current_yaw != center:
                        dur = compute_adaptive_step_duration(
                            {0: center}, self.current_arm_pose, self.config)
                        if not self._execute_arm_step(
                                'base_yaw_center', {0: center}, dur, full_settle=True):
                            return self.state
                    self._far_side_hint = side
                    self._far_side_deadline = float(self._clock()) + float(
                        self.config.far_side_reacquire_s)
                    self.search_streak = 0
                    self._update_target_lock(target)
                    self._record_transition(
                        AutoGraspState.APPROACH_FAR,
                        f'target_during_yaw_sweep({side})',
                    )
                else:
                    self.last_detail = (
                        f'scan_far_candidate(yaw={current_yaw},'
                        f'{self.search_streak}/{self.config.search_confirm_frames})'
                    )
                return self.state
            self.search_streak = 0
            effective_dwell = max(
                int(self.config.scan_far_dwell_frames),
                int(self.config.search_confirm_frames),
            )
            self._scan_far_dwell += 1
            if self._scan_far_dwell >= effective_dwell:
                next_index = self.scan_far_index + 1
                if next_index >= len(sequence):
                    self._reset_search_spin()
                    self._record_transition(AutoGraspState.SEARCH_SPIN, 'far_yaw_sweep_exhausted')
                    return self.state
                next_pwm = int(sequence[next_index])
                if next_pwm != current_yaw:
                    dur = compute_adaptive_step_duration(
                        {0: next_pwm}, self.current_arm_pose, self.config)
                    if not self._execute_arm_step(
                            'base_yaw_sweep', {0: next_pwm}, dur, full_settle=True):
                        return self.state
                self.scan_far_index = next_index
                self._scan_far_dwell = 0
                self.last_detail = (
                    f'scan_far(yaw={next_pwm},step={next_index}/{len(sequence) - 1})'
                )
            else:
                self.last_detail = (
                    f'scan_far(yaw={current_yaw},dwell={self._scan_far_dwell}/{effective_dwell})'
                )
            return self.state

        if self.state == AutoGraspState.SEARCH_SPIN:
            scene, err = self._sense_scene(plane_offset_mm=self.config.grasp_waist_offset_mm)
            if err:
                return self._fault(err)
            target = self._pick_target(scene)
            if target is not None:
                self.search_streak += 1
                self.last_target_seen_at = float(self._clock())
                self._submit_twist((0.0, 0.0, 0.0))
                if self.search_streak >= self.config.search_confirm_frames:
                    self._far_side_hint = None
                    self._far_side_deadline = None
                    self._update_target_lock(target)
                    self._record_transition(AutoGraspState.APPROACH_FAR, 'target_acquired')
                return self.state
            self.search_streak = 0
            if self._search_spin_phase == 'spin':
                spin = self.config.max_omega_search * self.config.search_spin_direction
                if not self._submit_twist((0.0, 0.0, spin)):
                    return self.state
                self._search_spin_tick += 1
                if self._search_spin_tick >= self.config.search_spin_segment_ticks:
                    self._search_spin_phase = 'pause'
                    self._search_spin_tick = 0
                    self.last_detail = 'search_spin_segment_complete_pausing_to_recheck'
                else:
                    self.last_detail = (
                        f'searching(omega={spin:+.2f},'
                        f'tick={self._search_spin_tick}/{self.config.search_spin_segment_ticks})'
                    )
            else:
                if not self._submit_twist((0.0, 0.0, 0.0)):
                    return self.state
                self._search_spin_tick += 1
                if self._search_spin_tick >= self.config.search_spin_pause_ticks:
                    self._search_spin_phase = 'spin'
                    self._search_spin_tick = 0
                    self.last_detail = 'search_spin_resuming_after_recheck'
                else:
                    self.last_detail = (
                        f'search_pause_recheck({self._search_spin_tick}/'
                        f'{self.config.search_spin_pause_ticks})'
                    )
            return self.state

        if self.state == AutoGraspState.APPROACH_FAR:
            scene, err = self._sense_scene(plane_offset_mm=self.config.grasp_waist_offset_mm)
            if err:
                return self._fault(err)
            target = self._pick_target(scene)
            now = float(self._clock())
            if target is None:
                if (self._far_side_hint in ('left', 'right')
                        and self._far_side_deadline is not None
                        and now <= self._far_side_deadline):
                    bias = 1.0 if self._far_side_hint == 'left' else -1.0
                    spin = round(self.config.max_omega_search * bias, 4)
                    if not self._submit_twist((0.0, 0.0, spin)):
                        return self.state
                    self.last_detail = (
                        f'far_reacquire_turning_{self._far_side_hint}(omega={spin:+.2f})'
                    )
                    return self.state
                # Re-enter SEARCH_SPIN if target temporarily disappears at far range.
                self.search_streak = 0
                self._far_side_hint = None
                self._far_side_deadline = None
                self._clear_target_lock()
                self._reset_search_spin()
                self._submit_twist((0.0, 0.0, 0.0))
                self._record_transition(AutoGraspState.SEARCH_SPIN, 'far_target_lost_rescan')
                return self.state
            self.last_target_seen_at = now
            self._update_target_lock(target)
            det = target.get('detection') or {}
            twist, switch_now, detail = compute_far_approach_twist(
                det, target.get('center_xyz_mm'), self.config)
            self.last_detail = detail
            if switch_now:
                self._submit_twist((0.0, 0.0, 0.0))
                self._far_side_hint = None
                self._far_side_deadline = None
                self._record_transition(AutoGraspState.BRAKE_AND_PITCH_DOWN, detail)
                return self.state
            self._submit_twist(twist)
            return self.state

        if self.state == AutoGraspState.BRAKE_AND_PITCH_DOWN:
            if not self._wait_for_stillstand():
                return self.state
            # Drain STM32's 4-slot UART queue after $C26DIAG! before sending pitch_to_align.
            if self.motion_enabled and not self._wait_with_keepalive(0.20):
                return self.state
            # Only shoulder ID 1 changes between SEARCH_POSE (1856) and ALIGN_POSE (1589);
            # sending a single-channel frame (#001P1589T1000!) matches 8095's proven wire format.
            pitch_pwms = {1: int(ALIGN_POSE_PWMS[1])}
            pitch_dur = compute_adaptive_step_duration(
                pitch_pwms, self.current_arm_pose, self.config)
            if not self._execute_arm_step('pitch_to_align', pitch_pwms, pitch_dur, full_settle=True):
                return self.state
            self.align_streak = 0
            self.orbiting = False
            self.last_target_seen_at = float(self._clock())
            self._record_transition(AutoGraspState.FINE_ALIGN_AND_ORBIT, 'arm_at_align_pose')
            return self.state

        if self.state == AutoGraspState.FINE_ALIGN_AND_ORBIT:
            scene, err = self._sense_scene(plane_offset_mm=self.config.object_height_mm)
            if err:
                return self._fault(err)
            target = self._pick_target(scene)
            now = float(self._clock())
            if target is None or target.get('center_xy_mm') is None:
                self._pose_filter.reset()
                self._near_deriv = None
                self._submit_twist((0.0, 0.0, 0.0))
                self.align_streak = 0
                if self.last_target_seen_at is not None \
                        and (now - self.last_target_seen_at) > self.config.near_loss_timeout_s:
                    return self._fault('near_target_lost_timeout')
                self.last_detail = 'near_target_briefly_missing'
                return self.state
            self.last_target_seen_at = now
            self._update_target_lock(target)
            filtered_target = self._pose_filter.update(target)
            fcenter = filtered_target.get('center_xy_mm')
            prev_deriv = self._near_deriv
            dt_s = None if prev_deriv is None else (now - prev_deriv[2])
            twist, next_orbit, arrived, detail = compute_near_align_orbit_twist(
                filtered_target, orbiting=self.orbiting, cfg=self.config,
                prev_err_x_mm=None if prev_deriv is None else prev_deriv[0],
                prev_err_y_mm=None if prev_deriv is None else prev_deriv[1],
                dt_s=dt_s)
            if (isinstance(fcenter, (list, tuple)) and len(fcenter) >= 2
                    and _is_finite_num(fcenter[0]) and _is_finite_num(fcenter[1])):
                self._near_deriv = (
                    float(fcenter[0]) - float(self.config.target_grasp_x_mm),
                    float(fcenter[1]) - float(self.config.target_grasp_y_mm),
                    now,
                )
            self.orbiting = next_orbit
            self.last_detail = detail
            if arrived:
                self.align_streak += 1
                self._submit_twist((0.0, 0.0, 0.0))
                if self.align_streak >= self.config.align_confirm_frames:
                    self._record_transition(AutoGraspState.STOP_AND_PLAN, detail)
                return self.state
            self.align_streak = 0
            self._submit_twist(twist)
            return self.state

        if self.state == AutoGraspState.STOP_AND_PLAN:
            if not self._wait_for_stillstand():
                return self.state
            scene, err = self._sense_scene(plane_offset_mm=self.config.object_height_mm)
            if err:
                return self._fault(err)
            target = self._pick_target(scene)
            if target is None or target.get('center_xy_mm') is None:
                return self._fault('target_missing_at_grasp_plan')
            self._update_target_lock(target)
            center_xy = target['center_xy_mm']
            plan_xy = [
                float(center_xy[0]) + float(self.config.grasp_x_offset_mm),
                float(center_xy[1]) + float(self.config.grasp_y_offset_mm),
            ]
            top_z = self.kin.desk_z_mm + self.config.object_height_mm
            grasp_z = self.kin.desk_z_mm + self.config.grasp_waist_offset_mm
            det = target.get('detection') or {}
            cx_px, cy_px = float(det.get('cx', 320.0)), float(det.get('cy', 240.0))
            if target.get('yaw_confident') or abs(self.config.grasp_x_offset_mm) > 1e-6 \
                    or abs(self.config.grasp_y_offset_mm) > 1e-6:
                refined_uv = base_plane_to_pixel(
                    self.kin, dict(self.current_arm_pose), plan_xy,
                    plane_z_mm=top_z, image_size=(640, 480))
                if refined_uv is not None:
                    cx_px, cy_px = float(refined_uv[0]), float(refined_uv[1])
            try:
                plan = self.bridge.plan_4axis_grasp(
                    {'cx': cx_px, 'cy': cy_px, 'label': target.get('color'), 'score': det.get('score')},
                    dict(self.current_arm_pose),
                    image_size=(640, 480),
                    plane_z_mm=top_z,
                    grasp_z_mm=grasp_z,
                    pregrasp_clearance_mm=self.config.pregrasp_clearance_mm,
                    preferred_pitch_deg=self.config.preferred_pitch_deg,
                    axial_tip_compensation=True,
                    solver=self.config.solver,
                )
            except Exception as exc:  # noqa: BLE001
                return self._fault(f'grasp_plan_failed: {exc}')

            if not plan.get('reachable'):
                return self._fault(f'grasp_unreachable_at_{center_xy}')
            for step_row in plan.get('steps') or []:
                if DISABLED_CHANNEL in step_row.get('pwms', {}):
                    self.id4_commanded = True
                    return self._fault('internal_safety_error:ID4_in_plan')

            with self._lock:
                self.last_plan = plan
                self.last_grasp_xy_mm = list(center_xy)

            if self.config.mode == 'align_only':
                self._send_zero_and_stop(
                    latch_state=AutoGraspState.DONE,
                    reason=f'align_only_complete(X={center_xy[0]:.1f}, Y={center_xy[1]:.1f})',
                )
                return self.state

            self._record_transition(AutoGraspState.GRASP_EXEC, f'plan_ready({plan["solver"]})')
            return self.state

        if self.state == AutoGraspState.GRASP_EXEC:
            plan = self.last_plan
            if not plan or not plan.get('steps'):
                return self._fault('missing_plan_for_grasp_exec')
            close_pwm = int(self.bridge.gripper_cfg['close_pwm'])
            for step_row in plan['steps']:
                stage = step_row['stage']
                step_pwms = {int(k): int(v) for k, v in step_row['pwms'].items()}
                if stage == 'close_gripper':
                    if not self._execute_arm_step(
                            stage, step_pwms, int(self.config.close_gripper_duration_ms),
                            full_settle=True):
                        return self.state
                    continue
                full_settle = stage == 'descend'
                if stage == 'lift':
                    if self.config.streamline_lift_to_verify and can_streamline_lift_to_align(
                            step_pwms, self.current_arm_pose, ALIGN_POSE_PWMS,
                            max_slack=LIFT_STREAMLINE_SLACK_PWM):
                        step_pwms = _pose_pwms_with_gripper(ALIGN_POSE_PWMS, close_pwm)
                        full_settle = True
                    elif self.config.streamline_lift_to_verify:
                        # Non-monotonic lift path: keep the planned lift, then let
                        # VISUAL_VERIFY perform the settled ALIGN move.
                        full_settle = False
                dur = compute_adaptive_step_duration(step_pwms, self.current_arm_pose, self.config)
                if not self._execute_arm_step(stage, step_pwms, dur, full_settle=full_settle):
                    return self.state
            self._record_transition(AutoGraspState.VISUAL_VERIFY, 'lift_complete_verifying')
            return self.state

        if self.state == AutoGraspState.VISUAL_VERIFY:
            # Return arm to ALIGN_POSE while keeping gripper CLOSED so cube stays held.
            close_pwm = int(self.bridge.gripper_cfg['close_pwm'])
            pose = _pose_pwms_with_gripper(ALIGN_POSE_PWMS, close_pwm)
            already_at_verify_pose = all(
                int(self.current_arm_pose.get(ch, -1)) == int(pwm)
                for ch, pwm in pose.items()
            )
            if not already_at_verify_pose:
                dur = compute_adaptive_step_duration(pose, self.current_arm_pose, self.config)
                if not self._execute_arm_step('verify_pose', pose, dur, full_settle=True):
                    return self.state
            scene, err = self._sense_scene(plane_offset_mm=self.config.object_height_mm)
            if err:
                return self._fault(err)
            outcome = verify_cube_removed_from_spot(
                scene.get('cubes') or [],
                self.last_grasp_xy_mm or [self.config.target_grasp_x_mm, 0.0],
                color=self.config.color,
                absent_radius_mm=self.config.verify_absent_radius_mm,
            )
            with self._lock:
                self.last_verify = outcome
            if outcome['grasp_verified']:
                self._clear_target_lock()
                if self.config.return_to_drop:
                    self._record_transition(
                        AutoGraspState.RETURN_TO_DROP,
                        f'{outcome["reason"]} -> 返回投放区 {list(self.config.drop_zone_xy_m)} m',
                    )
                    return self.state
                self.cubes_completed += 1
                # Keep gripper closed on hardware; stop chassis cleanly.
                if self.motion_enabled and self.link is not None:
                    self.link.submit_twist(0.0, 0.0, 0.0)
                self._record_transition(AutoGraspState.DONE, outcome['reason'])
                return self.state
            if self.grasp_retries < self.config.max_grasp_retries:
                self.grasp_retries += 1
                open_pwm = int(self.bridge.gripper_cfg['open_pwm'])
                if not self._execute_arm_step('reopen_for_retry', {GRIPPER_CHANNEL: open_pwm}, 600):
                    return self.state
                self.align_streak = 0
                self.orbiting = False
                self._record_transition(
                    AutoGraspState.FINE_ALIGN_AND_ORBIT,
                    f'grasp_retry_{self.grasp_retries}:{outcome["reason"]}',
                )
                return self.state
            return self._fault(f'grasp_verify_failed_after_retries:{outcome["reason"]}')

        if self.state == AutoGraspState.RETURN_TO_DROP:
            pose = self.odometry.pose()
            twist, arrived, detail = compute_return_to_goal_twist(
                pose, self.config.drop_zone_xy_m, self.config.drop_zone_yaw_rad, self.config)
            self.last_detail = detail
            if arrived:
                if not self._wait_for_stillstand():
                    return self.state
                self._record_transition(AutoGraspState.RELEASE_AT_DROP, detail)
                return self.state
            self._submit_twist(twist)
            return self.state

        if self.state == AutoGraspState.RELEASE_AT_DROP:
            open_pwm = int(self.bridge.gripper_cfg['open_pwm'])
            if not self._execute_arm_step('release_at_drop', {GRIPPER_CHANNEL: open_pwm}, 700):
                return self.state
            self.cubes_completed += 1
            self._clear_target_lock()
            self.grasp_retries = 0
            if self.cubes_completed >= self.config.target_cubes:
                self._send_zero_and_stop(
                    latch_state=AutoGraspState.DONE,
                    reason=f'all_cubes_delivered({self.cubes_completed}/{self.config.target_cubes})',
                )
                return self.state
            pose = self.odometry.pose()
            self._backup_start_xy = (pose['x'], pose['y'])
            self._record_transition(
                AutoGraspState.RETURN_TO_SEARCH,
                f'delivered_{self.cubes_completed}/{self.config.target_cubes}_backing_up',
            )
            return self.state

        if self.state == AutoGraspState.RETURN_TO_SEARCH:
            pose = self.odometry.pose()
            sx, sy = self._backup_start_xy or (pose['x'], pose['y'])
            backed = math.hypot(pose['x'] - sx, pose['y'] - sy)
            if backed >= self.config.release_backup_m or self.config.release_backup_m <= 0.0:
                if not self._wait_for_stillstand():
                    return self.state
                self._backup_start_xy = None
                self.search_streak = 0
                self.align_streak = 0
                self.orbiting = False
                self._clear_target_lock()
                self._record_transition(
                    AutoGraspState.ARM_TO_SEARCH,
                    f'cleared_drop_zone({backed*1000:.0f}mm)_searching_next_cube',
                )
                return self.state
            self._submit_twist((-min(0.06, self.config.max_vx_near), 0.0, 0.0))
            self.last_detail = f'backing_up({backed*1000:.0f}/{self.config.release_backup_m*1000:.0f}mm)'
            return self.state

        return self.state

    def run(self, *, max_steps=600):
        """Run until a terminal state (DONE / FAULT_STOP / ESTOP_LOCKED) or max_steps."""
        steps = 0
        try:
            while self.state not in TERMINAL_STATES and steps < int(max_steps):
                step_t0 = float(self._clock())
                self.step()
                steps += 1
                if self.state not in TERMINAL_STATES and self.config.loop_period_s > 0:
                    elapsed = max(0.0, float(self._clock()) - step_t0)
                    rem = self.config.loop_period_s - elapsed
                    if rem > 0.0:
                        self._sleep(rem)
            if self.state not in TERMINAL_STATES:
                self._fault(f'max_steps_reached({max_steps})')
        finally:
            # Always stop chassis when leaving the run loop; on DONE keep gripper holding cube
            # until operator releases or E-stops.
            if self.state != AutoGraspState.DONE:
                if self.motion_enabled and self.link is not None:
                    try:
                        self.link.stop()
                    except Exception:  # noqa: BLE001
                        pass
            elif self.motion_enabled and self.link is not None:
                try:
                    self.link.submit_twist(0.0, 0.0, 0.0)
                except Exception:  # noqa: BLE001
                    pass
        return self.snapshot()

    def overlay_jpeg(self):
        with self._lock:
            return self.last_overlay_jpeg

    def snapshot(self):
        with self._lock:
            best = (self.last_scene or {}).get('best')
            return {
                'state': self.state.value,
                'terminal': self.state in TERMINAL_STATES,
                'mode': self.config.mode,
                'motion_enabled': self.motion_enabled,
                'color': self.config.color,
                'solver': self.config.solver,
                'active_detector_model': self.active_detector_model,
                'locked_target_xy_mm': (None if self.locked_target_xy_mm is None
                                        else list(self.locked_target_xy_mm)),
                'orbiting': self.orbiting,
                'last_detail': self.last_detail,
                'fault_reason': self.fault_reason,
                'smart_search': bool(self.config.smart_search),
                'scan_stage': self._scan_stage_summary(),
                'search_spin_phase': self._search_spin_phase,
                'base_yaw_pwm': int(self.current_arm_pose.get(
                    0, self.config.base_yaw_center_pwm)),
                'last_arm_step': dict(self.last_arm_step) if self.last_arm_step else None,
                'pose_filter_samples': self._pose_filter.sample_count(),
                'last_twist': [round(v, 4) for v in self.last_twist],
                'current_arm_pose': dict(self.current_arm_pose),
                'grasp_retries': self.grasp_retries,
                'hardware_writes': self.hardware_writes,
                'id4_commanded': self.id4_commanded,
                'gripper_calibrated': bool(getattr(self.bridge, 'gripper_calibrated', False)),
                'gripper_source': getattr(self.bridge, 'gripper_source', None),
                'best_cube': None if best is None else {
                    'color': best.get('color'),
                    'center_xy_mm': best.get('center_xy_mm'),
                    'theta_deg': best.get('theta_deg'),
                    'yaw_confident': best.get('yaw_confident'),
                    'plan': best.get('plan'),
                },
                'last_verify': self.last_verify,
                'odometry': self.odometry.pose(),
                'cubes_completed': int(self.cubes_completed),
                'target_cubes': int(self.config.target_cubes),
                'return_to_drop': bool(self.config.return_to_drop),
                'drop_zone_xy_m': list(self.config.drop_zone_xy_m),
                'wire_tx_tail': list(getattr(self.link, 'wire_tx_log', [])[-15:]) if self.link is not None else [],
                'history': list(self.history[-20:]),
            }
