"""Closed-loop pinhole+mecanum simulation and safety tests for AutoGraspController & 8099 console."""
from __future__ import annotations

import http.client
import json
import math
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from calibration.arm_hand_eye_tool import (
    DEFAULT_EYE_IN_HAND,
    DEFAULT_INTRINSICS,
    EyeInHandKinematics,
    GRIPPER_CALIB_SCHEMA,
    load_eye_in_hand_calibration,
    load_intrinsics_640,
)
from visual_servo_nav.arm_executor import ArmExecutor, build_servo_config
from visual_servo_nav.auto_grasp_controller import (
    SUPPORTED_SOLVERS,
    AutoGraspConfig,
    AutoGraspController,
    AutoGraspState,
    PoseMedianFilter,
    TwistSlewLimiter,
    can_streamline_lift_to_align,
    circular_theta_median_deg,
    compute_adaptive_step_duration,
    compute_far_approach_twist,
    compute_near_align_orbit_twist,
    verify_cube_removed_from_spot,
)
from visual_servo_nav.auto_grasp_web import (
    AutoGraspSessionManager,
    make_server,
    render_page,
)
from c26_isaac.control_link import wheel_speeds
from visual_servo_nav.cube_yaw_estimator import (
    ALIGN_POSE_PWMS,
    SEARCH_POSE_PWMS,
    normalize_theta_deg,
)
from visual_servo_nav.mecanum_odometry import DEFAULT_ENCODER_SIGNS, DEFAULT_TRACK_WIDTH_M, DEFAULT_WHEEL_BASE_M
from visual_servo_nav.auto_grasp_controller import DISABLED_CHANNEL
from visual_servo_nav.hand_eye_bridge import HandEyeGraspBridge


# ---------------------------------------------------------------------------
# Helpers: synthetic calibrated servo file, fake MotionLink, and 2D+pinhole sim
# ---------------------------------------------------------------------------
@pytest.fixture(scope='module')
def kin():
    calib = load_eye_in_hand_calibration(DEFAULT_EYE_IN_HAND, require_passed=True)
    intr = load_intrinsics_640(DEFAULT_INTRINSICS)
    return EyeInHandKinematics(calib=calib, intrinsics=intr)


def _write_calibrated_servo(tmp_path, *, calibrated_gripper=True):
    p = tmp_path / 'servo_calibration.json'
    payload = {'schema': 'c26-arm-servo-calib-v1', 'channels': {}}
    if calibrated_gripper:
        payload['gripper'] = {
            'schema': GRIPPER_CALIB_SCHEMA,
            'open_pwm': 1250,
            'close_pwm': 1750,
            'tip_z_offset_mm': -10.0,
        }
    p.write_text(json.dumps(payload), encoding='utf-8')
    return p


class FakeClock:
    def __init__(self, start=100.0):
        self.t = float(start)

    def now(self):
        return self.t

    def sleep(self, dt):
        self.t += float(dt)


class FakeMotionLink:
    """In-memory MotionLink recording all twists, servo commands, diag, and stops."""

    def __init__(self, *, armed=True, servo_config=None):
        self.armed = armed
        self.servo_config = servo_config
        self.twists = []
        self.servos = []
        self.stops = 0
        self._diag_seq = 0
        self._wheel_speeds = [0.0, 0.0, 0.0, 0.0]

    def submit_twist(self, vx, vy, omega):
        if not self.armed:
            return False
        self.twists.append((float(vx), float(vy), float(omega)))
        if abs(vx) + abs(vy) + abs(omega) < 1e-6:
            self._wheel_speeds = [0.0, 0.0, 0.0, 0.0]
        else:
            cmd = wheel_speeds(vx, vy, omega, DEFAULT_WHEEL_BASE_M, DEFAULT_TRACK_WIDTH_M, 0.30)
            self._wheel_speeds = [v * s for v, s in zip(cmd, DEFAULT_ENCODER_SIGNS)]
        return True

    def send_servos(self, targets, duration_ms):
        if not self.armed:
            return False
        assert 4 not in targets, 'ID 4 must never reach MotionLink.send_servos'
        self.servos.append((dict(targets), int(duration_ms)))
        return True

    def request_diag(self):
        self._diag_seq += 1
        return True

    def wheel_feedback(self):
        return {'seq': self._diag_seq, 'wheel_speeds': list(self._wheel_speeds)}

    def stop(self):
        self.stops += 1
        self.armed = False
        self._wheel_speeds = [0.0, 0.0, 0.0, 0.0]
        return True

    def close(self):
        self.stop()


def _project_cube_3d(kin, arm_pose, center_xy_mm, theta_deg, *, color='red', edge_mm=30.0):
    """Render a realistic pinhole-projected 30 mm cube on a 640x480 desk image."""
    img = np.full((480, 640, 3), 210, dtype=np.uint8)
    T_c2b = kin.camera_to_base_mm(arm_pose)
    T_b2c = np.linalg.inv(T_c2b)
    R_b2c = T_b2c[:3, :3]
    t_b2c = T_b2c[:3, 3]
    K = kin.intrinsics['K']
    D = kin.intrinsics['D']

    half = edge_mm / 2.0
    th = math.radians(theta_deg)
    c, s = math.cos(th), math.sin(th)
    cx, cy = float(center_xy_mm[0]), float(center_xy_mm[1])
    z_bot = kin.desk_z_mm
    z_top = kin.desk_z_mm + edge_mm

    local_sq = [(-half, -half), (half, -half), (half, half), (-half, half)]
    bot_pts = np.array([[cx + c * lx - s * ly, cy + s * lx + c * ly, z_bot] for lx, ly in local_sq])
    top_pts = np.array([[cx + c * lx - s * ly, cy + s * lx + c * ly, z_top] for lx, ly in local_sq])
    all_pts = np.vstack([bot_pts, top_pts])

    cam_pts = (R_b2c @ all_pts.T).T + t_b2c
    if np.any(cam_pts[:, 2] <= 20.0):
        return img, None

    rvec, _ = cv2.Rodrigues(R_b2c)
    uv, _ = cv2.projectPoints(all_pts, rvec, t_b2c, K, D)
    uv = uv.reshape(-1, 2)
    if np.all((uv[:, 0] < 0) | (uv[:, 0] >= 640) | (uv[:, 1] < 0) | (uv[:, 1] >= 480)):
        return img, None

    bgr_top = (30, 30, 230) if color == 'red' else (230, 70, 30)
    bgr_side = (25, 25, 195) if color == 'red' else (195, 55, 25)
    faces = [
        ([0, 1, 5, 4], bgr_side),
        ([1, 2, 6, 5], bgr_side),
        ([2, 3, 7, 6], bgr_side),
        ([3, 0, 4, 7], bgr_side),
        ([4, 5, 6, 7], bgr_top),
    ]
    # Painter's algorithm: farthest face first.
    faces.sort(key=lambda f: float(np.mean(cam_pts[f[0], 2])), reverse=True)
    for idxs, col in faces:
        poly = np.round(uv[idxs]).astype(np.int32)
        cv2.fillConvexPoly(img, poly, col)

    xs = np.clip(uv[:, 0], 0, 639)
    ys = np.clip(uv[:, 1], 0, 479)
    x0, x1 = float(np.min(xs)), float(np.max(xs))
    y0, y1 = float(np.min(ys)), float(np.max(ys))
    if (x1 - x0) < 6 or (y1 - y0) < 6:
        return img, None
    return img, [x0, y0, x1 - x0, y1 - y0]


class PinholeMecanumWorld:
    """Closed-loop 2D mecanum + pinhole camera simulator driving real cube_yaw_estimator."""

    def __init__(self, kin, *, cube_world_xy_m=(0.72, 0.10), cube_world_yaw_deg=40.0,
                 color='red', fail_first_grasp=False):
        self.kin = kin
        self.rx = 0.0
        self.ry = 0.0
        self.ryaw = 0.0
        self.cube_wx, self.cube_wy = float(cube_world_xy_m[0]), float(cube_world_xy_m[1])
        self.cube_wyaw = float(cube_world_yaw_deg)
        self.color = color
        self.cube_on_desk = True
        self.fail_first_grasp = fail_first_grasp
        self.grasp_attempts = 0
        self.frame_id = 0
        self.last_payload = None
        self.ctrl_ref = None

    def apply_twist(self, vx, vy, omega, dt):
        c, s = math.cos(self.ryaw), math.sin(self.ryaw)
        self.rx += (c * vx - s * vy) * dt
        self.ry += (s * vx + c * vy) * dt
        self.ryaw += omega * dt

    def cube_in_robot_frame(self):
        dx = self.cube_wx - self.rx
        dy = self.cube_wy - self.ry
        c, s = math.cos(-self.ryaw), math.sin(-self.ryaw)
        bx_mm = (c * dx - s * dy) * 1000.0
        by_mm = (s * dx + c * dy) * 1000.0
        rel_theta = normalize_theta_deg(self.cube_wyaw - math.degrees(self.ryaw))
        return [bx_mm, by_mm], rel_theta

    def capture(self):
        self.frame_id += 1
        arm_pose = self.ctrl_ref.current_arm_pose
        if not self.cube_on_desk:
            img = np.full((480, 640, 3), 210, dtype=np.uint8)
            box = None
        else:
            bxy, rel_theta = self.cube_in_robot_frame()
            img, box = _project_cube_3d(self.kin, arm_pose, bxy, rel_theta, color=self.color)

        dets = []
        if box is not None:
            x, y, w, h = box
            # Mirror real Pi 8098 canonical_resolution=[320, 240] scaling!
            dets.append({
                'color': self.color,
                'confidence': 0.94,
                'box_xywh': [x / 2.0, y / 2.0, w / 2.0, h / 2.0],
            })
        self.last_payload = {
            'model': 'frozen320',
            'frame_id': self.frame_id,
            'frame_age_s': 0.02,
            'source_resolution': [640, 480],
            'canonical_resolution': [320, 240],
            'detections': dets,
        }
        return {'bgr': img, 'frame_id': self.frame_id, 'age_s': 0.02}

    def fetch_detector(self):
        return self.last_payload


# ---------------------------------------------------------------------------
# 1. Pure control law unit tests
# ---------------------------------------------------------------------------
def test_far_approach_twist_steers_and_triggers_switch():
    cfg = AutoGraspConfig()
    tw_left, sw, _ = compute_far_approach_twist({'cx': 200.0, 'cy': 200.0}, [600.0, 80.0, -64.4], cfg)
    assert sw is False
    assert tw_left[0] > 0.0 and tw_left[2] > 0.0  # target on left -> positive CCW omega

    tw_right, sw, _ = compute_far_approach_twist({'cx': 440.0, 'cy': 200.0}, [600.0, -80.0, -64.4], cfg)
    assert sw is False
    assert tw_right[2] < 0.0  # target on right -> negative CW omega

    tw_sw, sw, _ = compute_far_approach_twist({'cx': 320.0, 'cy': 390.0}, [330.0, 0.0, -64.4], cfg)
    assert sw is True and tw_sw == (0.0, 0.0, 0.0)


def test_near_align_orbit_twist_geometry_and_hysteresis():
    cfg = AutoGraspConfig()
    # +38 deg corner -> CCW orbit (+omega) requires negative lateral velocity (vy = -omega * R)
    tw_ccw, orb, arr, _ = compute_near_align_orbit_twist(
        {'center_xy_mm': [180.0, 0.0], 'theta_deg': 38.0, 'yaw_confident': True},
        orbiting=False, cfg=cfg)
    assert orb is True and arr is False
    assert tw_ccw[2] > 0.0 and tw_ccw[1] < 0.0

    # -35 deg corner -> CW orbit (-omega) requires positive lateral velocity (vy = -omega * R > 0)
    tw_cw, orb, arr, _ = compute_near_align_orbit_twist(
        {'center_xy_mm': [180.0, 0.0], 'theta_deg': -35.0, 'yaw_confident': True},
        orbiting=False, cfg=cfg)
    assert orb is True and arr is False
    assert tw_cw[2] < 0.0 and tw_cw[1] > 0.0

    # Hysteresis (strict 10 deg trigger / 7 deg exit): 8.5 deg stays orbiting, exits at 6 deg
    _, orb_stay, _, _ = compute_near_align_orbit_twist(
        {'center_xy_mm': [170.0, 0.0], 'theta_deg': 8.5, 'yaw_confident': True},
        orbiting=True, cfg=cfg)
    assert orb_stay is True
    tw_arr, orb_exit, arr, _ = compute_near_align_orbit_twist(
        {'center_xy_mm': [172.0, -2.0], 'theta_deg': 6.0, 'yaw_confident': True},
        orbiting=True, cfg=cfg)
    assert orb_exit is False and arr is True and tw_arr == (0.0, 0.0, 0.0)


def test_visual_grasp_verification_detects_removed_vs_remaining():
    res_empty = verify_cube_removed_from_spot(
        [{'color': 'red', 'center_xy_mm': [175.0, 4.0]}], [170.0, 0.0], color='red')
    assert res_empty['grasp_verified'] is False and res_empty['state'] == 'empty_grasp'

    res_ok = verify_cube_removed_from_spot(
        [{'color': 'red', 'center_xy_mm': [280.0, 90.0]}], [170.0, 0.0], color='red')
    assert res_ok['grasp_verified'] is True and res_ok['state'] == 'grasped'


# ---------------------------------------------------------------------------
# 2. Full closed-loop pinhole + mecanum simulation (40 deg corner cube -> DONE)
# ---------------------------------------------------------------------------
def _run_closed_loop_sim(tmp_path, kin, *, mode='full_grasp', cube_yaw_deg=40.0,
                         fail_first_grasp=False, cube_world_xy_m=(0.68, 0.08)):
    servo_path = _write_calibrated_servo(tmp_path, calibrated_gripper=True)
    bridge = HandEyeGraspBridge(kin=kin, servo_calibration_path=servo_path)
    clock = FakeClock()
    world = PinholeMecanumWorld(
        kin, cube_world_xy_m=cube_world_xy_m, cube_world_yaw_deg=cube_yaw_deg,
        color='red', fail_first_grasp=fail_first_grasp)
    servo_cfg = build_servo_config(kin.calib['servo_calibration'], installation_id='sim-c26')
    link = FakeMotionLink(armed=True, servo_config=servo_cfg)

    class SimArmExecutor(ArmExecutor):
        def execute_step(self, stage, pwms, duration_ms):
            res = super().execute_step(stage, pwms, duration_ms)
            if stage == 'lift':
                world.grasp_attempts += 1
                if not (world.fail_first_grasp and world.grasp_attempts == 1):
                    world.cube_on_desk = False
            return res

    arm = SimArmExecutor(link, motion_enabled=True, servo_config=servo_cfg,
                         clock=clock.now, sleep=clock.sleep)

    def sim_sleep(dt):
        vx, vy, om = ctrl.last_twist
        world.apply_twist(vx, vy, om, dt)
        clock.sleep(dt)

    cfg = AutoGraspConfig(
        color='red', mode=mode, allow_no_lidar=True,
        loop_period_s=0.10, servo_settle_s=0.10, task_timeout_s=90.0,
        max_grasp_retries=1,
    )
    ctrl = AutoGraspController(
        config=cfg, kin=kin, bridge=bridge,
        frame_source=world.capture, detector_fetch=world.fetch_detector,
        chassis_signs={'vx': 1, 'vy': 1, 'omega': 1}, chassis_calibrated=True,
        link=link, arm=arm, clock=clock.now, sleep=sim_sleep,
    )
    world.ctrl_ref = ctrl
    snap = ctrl.run(max_steps=450)
    return snap, world, link, arm


def test_full_closed_loop_40deg_corner_cube_orbits_and_grasps(tmp_path, kin):
    snap, world, link, arm = _run_closed_loop_sim(tmp_path, kin, mode='full_grasp', cube_yaw_deg=40.0)
    assert snap['state'] == AutoGraspState.DONE.value, snap
    assert snap['id4_commanded'] is False
    assert snap['hardware_writes'] > 0
    assert snap['last_verify']['grasp_verified'] is True
    assert world.cube_on_desk is False

    # Verify the robot actually transitioned through orbit -> align -> grasp -> verify
    states = [h['to'] for h in snap['history']]
    for expected in (
        'ARM_TO_SEARCH', 'SCAN_NEAR', 'SCAN_FAR', 'APPROACH_FAR',
        'BRAKE_AND_PITCH_DOWN', 'FINE_ALIGN_AND_ORBIT', 'STOP_AND_PLAN',
        'GRASP_EXEC', 'VISUAL_VERIFY', 'DONE',
    ):
        assert expected in states
    # Confirm cube was actually aligned edge-on & inside vertical grasp zone before grasp
    bxy, rel_theta = world.cube_in_robot_frame()
    assert abs(bxy[0] - 170.0) <= 12.0
    assert abs(bxy[1]) <= 12.0
    assert abs(rel_theta) <= 16.0
    # Verify ID 4 never appeared in any servo command
    assert all(4 not in targets for targets, _ in link.servos)
    # Smooth execution: direct lift to closed-gripper ALIGN_POSE, no redundant
    # verify_pose step, and adaptive durations (descend no longer forces 1200 ms).
    stages = [step['stage'] for step in arm.steps]
    assert 'verify_pose' not in stages
    lift_step = next(step for step in arm.steps if step['stage'] == 'lift')
    assert lift_step['pwms'] == {0: 1500, 1: 1589, 2: 2100, 3: 900, 5: 1750}
    descend_step = next(step for step in arm.steps if step['stage'] == 'descend')
    assert 450 <= descend_step['duration_ms'] < 1200
    assert all(450 <= step['duration_ms'] <= 3000 for step in arm.steps)


def test_near_cube_is_acquired_by_scan_near_and_skips_far_stages(tmp_path, kin):
    snap, world, _, _ = _run_closed_loop_sim(
        tmp_path, kin, mode='full_grasp', cube_yaw_deg=25.0,
        cube_world_xy_m=(0.28, 0.02),
    )
    assert snap['state'] == AutoGraspState.DONE.value, snap
    assert world.cube_on_desk is False
    states = [row['to'] for row in snap['history']]
    assert states[:3] == ['ARM_TO_SEARCH', 'SCAN_NEAR', 'FINE_ALIGN_AND_ORBIT']
    assert any('near_target_acquired' in row['reason'] for row in snap['history'])
    for skipped in ('SCAN_FAR', 'SEARCH_SPIN', 'APPROACH_FAR', 'BRAKE_AND_PITCH_DOWN'):
        assert skipped not in states


def test_align_only_mode_stops_at_grasp_zone_without_descending(tmp_path, kin):
    snap, world, link, _ = _run_closed_loop_sim(tmp_path, kin, mode='align_only', cube_yaw_deg=-35.0)
    assert snap['state'] == AutoGraspState.DONE.value, snap
    assert world.cube_on_desk is True
    assert world.grasp_attempts == 0
    bxy, rel_theta = world.cube_in_robot_frame()
    assert abs(bxy[0] - 170.0) <= 12.0
    assert abs(rel_theta) <= 16.0


def test_empty_grasp_triggers_bounded_retry_then_succeeds(tmp_path, kin):
    snap, world, _, _ = _run_closed_loop_sim(
        tmp_path, kin, mode='full_grasp', cube_yaw_deg=5.0, fail_first_grasp=True)
    assert snap['state'] == AutoGraspState.DONE.value, snap
    assert snap['grasp_retries'] == 1
    assert world.grasp_attempts == 2
    assert snap['last_verify']['grasp_verified'] is True


# ---------------------------------------------------------------------------
# 3. Safety gates: dry-run zero writes, fail-closed guards, obstacle & E-stop
# ---------------------------------------------------------------------------
def test_dry_run_makes_zero_hardware_writes_and_guards_refuse_unsafe_motion(tmp_path, kin):
    uncal_servo = _write_calibrated_servo(tmp_path, calibrated_gripper=False)
    bridge_uncal = HandEyeGraspBridge(kin=kin, servo_calibration_path=uncal_servo)
    img = np.full((480, 640, 3), 200, dtype=np.uint8)
    empty_det = lambda: {'model': 'frozen320', 'frame_id': 1, 'frame_age_s': 0.01, 'detections': []}

    # Dry-run works without link, arm, lidar, or calibrated gripper -> 0 hardware writes
    ctrl = AutoGraspController(
        config=AutoGraspConfig(mode='dry_run', loop_period_s=0.01),
        kin=kin, bridge=bridge_uncal,
        frame_source=lambda: {'bgr': img, 'frame_id': 1, 'age_s': 0.01},
        detector_fetch=empty_det,
        clock=FakeClock().now, sleep=lambda _: None,
    )
    ctrl.step()
    ctrl.step()
    ctrl.step()
    snap = ctrl.snapshot()
    assert snap['hardware_writes'] == 0
    assert snap['motion_enabled'] is False

    # Motion modes fail closed on missing calibration / armed link / lidar / gripper
    servo_cfg = build_servo_config(kin.calib['servo_calibration'], installation_id='guard-test')
    armed_link = FakeMotionLink(armed=True, servo_config=servo_cfg)
    arm = ArmExecutor(armed_link, motion_enabled=True, servo_config=servo_cfg)

    with pytest.raises(ValueError, match='底盘未标定'):
        AutoGraspController(
            config=AutoGraspConfig(mode='align_only', allow_no_lidar=True),
            kin=kin, bridge=bridge_uncal, frame_source=lambda: {'bgr': img, 'frame_id': 1, 'age_s': 0.0},
            chassis_calibrated=False, link=armed_link, arm=arm)

    with pytest.raises(ValueError, match='激光雷达'):
        AutoGraspController(
            config=AutoGraspConfig(mode='align_only', allow_no_lidar=False),
            kin=kin, bridge=bridge_uncal, frame_source=lambda: {'bgr': img, 'frame_id': 1, 'age_s': 0.0},
            chassis_calibrated=True, link=armed_link, arm=arm)

    with pytest.raises(ValueError, match='夹爪'):
        AutoGraspController(
            config=AutoGraspConfig(mode='full_grasp', allow_no_lidar=True),
            kin=kin, bridge=bridge_uncal, frame_source=lambda: {'bgr': img, 'frame_id': 1, 'age_s': 0.0},
            chassis_calibrated=True, link=armed_link, arm=arm)


def test_obstacle_and_estop_latch_immediately(tmp_path, kin):
    cal_servo = _write_calibrated_servo(tmp_path, calibrated_gripper=True)
    bridge = HandEyeGraspBridge(kin=kin, servo_calibration_path=cal_servo)
    servo_cfg = build_servo_config(kin.calib['servo_calibration'], installation_id='obs-test')
    link = FakeMotionLink(armed=True, servo_config=servo_cfg)
    clock = FakeClock()
    arm = ArmExecutor(link, motion_enabled=True, servo_config=servo_cfg,
                      clock=clock.now, sleep=clock.sleep)
    img = np.full((480, 640, 3), 200, dtype=np.uint8)
    blocked_scan = lambda: {
        'ranges': [0.10] * 72,
        'angle_min': -math.pi,
        'angle_increment': 2.0 * math.pi / 72,
        'mount_yaw': 0.0,
        'age_s': 0.02,
    }
    ctrl = AutoGraspController(
        config=AutoGraspConfig(mode='align_only', allow_no_lidar=False, servo_settle_s=0.0, loop_period_s=0.01),
        kin=kin, bridge=bridge,
        frame_source=lambda: {'bgr': img, 'frame_id': 1, 'age_s': 0.01},
        detector_fetch=lambda: {'model': 'frozen320', 'frame_id': 1, 'frame_age_s': 0.01, 'detections': []},
        chassis_calibrated=True, link=link, arm=arm, scan_source=blocked_scan,
        clock=clock.now, sleep=clock.sleep,
    )
    snap = ctrl.run(max_steps=80)
    assert snap['state'] == AutoGraspState.FAULT_STOP.value
    assert 'obstacle' in (snap['fault_reason'] or '')
    assert link.stops >= 1

    # E-stop latches ESTOP_LOCKED cleanly
    link2 = FakeMotionLink(armed=True, servo_config=servo_cfg)
    arm2 = ArmExecutor(link2, motion_enabled=True, servo_config=servo_cfg)
    ctrl2 = AutoGraspController(
        config=AutoGraspConfig(mode='align_only', allow_no_lidar=True),
        kin=kin, bridge=bridge,
        frame_source=lambda: {'bgr': img, 'frame_id': 1, 'age_s': 0.01},
        chassis_calibrated=True, link=link2, arm=arm2,
    )
    estop_snap = ctrl2.request_estop('test_esc')
    assert estop_snap['state'] == AutoGraspState.ESTOP_LOCKED.value
    assert link2.stops >= 1


# ---------------------------------------------------------------------------
# 4. Supervised 8099 web console HTTP & JS rendering tests
# ---------------------------------------------------------------------------
def test_auto_grasp_web_console_routes_and_guards(tmp_path):
    servo_path = _write_calibrated_servo(tmp_path, calibrated_gripper=True)
    chassis_path = tmp_path / 'visual_servo_config_calibrated.json'
    base_tpl = json.loads(
        (DEFAULT_EYE_IN_HAND.parents[1] / 'visual_servo_config.json').read_text(encoding='utf-8')
    )
    base_tpl['calibrated'] = True
    chassis_path.write_text(json.dumps(base_tpl), encoding='utf-8')

    img = np.full((480, 640, 3), 200, dtype=np.uint8)
    mgr = AutoGraspSessionManager(
        chassis_config_path=chassis_path,
        servo_calibration_path=servo_path,
        frame_source=lambda: {'bgr': img, 'frame_id': 7, 'age_s': 0.01},
        detector_fetch=lambda: {'model': 'frozen320', 'frame_id': 7, 'frame_age_s': 0.01, 'detections': []},
        check_8095_fn=lambda: (True, None),
    )
    srv = make_server(mgr, port=0)
    th = threading.Thread(target=srv.serve_forever, kwargs={'poll_interval': 0.02}, daemon=True)
    th.start()

    def req(method, path, payload=None):
        conn = http.client.HTTPConnection('127.0.0.1', srv.server_port, timeout=10)
        try:
            body = None if payload is None else json.dumps(payload)
            hdrs = {} if payload is None else {'Content-Type': 'application/json'}
            conn.request(method, path, body, hdrs)
            r = conn.getresponse()
            raw = r.read()
            return r.status, raw
        finally:
            conn.close()

    try:
        st, raw = req('GET', '/healthz')
        assert st == 200
        hz = json.loads(raw)
        assert hz['ok'] is True and hz['motion_enabled'] is False and hz['unlocked'] is False

        st, raw = req('GET', '/api/status')
        assert st == 200
        status = json.loads(raw)
        assert status['readiness']['chassis_calibrated'] is True
        assert status['readiness']['gripper_calibrated'] is True

        st, raw = req('POST', '/api/preview-once', {'color': 'any', 'pose_name': 'align'})
        assert st == 200 and json.loads(raw)['motion_enabled'] is False

        st, raw = req('GET', '/api/preview')
        assert st == 200 and len(raw) > 500

        # Real mode without onsite checkbox must be refused (403)
        st, raw = req('POST', '/api/start', {'mode': 'align_only', 'onsite_confirmed': False})
        assert st == 403

        # Dry-run starts cleanly, writes 0 bytes, and stops on /api/estop
        st, raw = req('POST', '/api/start', {'mode': 'dry_run', 'max_steps': 5})
        assert st == 200
        time.sleep(0.15)
        st, raw = req('POST', '/api/estop', {})
        assert st == 200
        assert json.loads(raw)['running'] is False
    finally:
        mgr.estop()
        srv.shutdown()
        srv.server_close()

    page = render_page()
    for token in (
        'id="btn-estop"', 'id="chk-onsite"', 'id="sel-mode"', 'id="btn-start"',
        'id="btn-release"', 'id="chk-drop"', 'id="drop-x"', 'id="target-cubes"',
        'id="m-odom"', 'id="m-progress"',
    ):
        assert token in page


def test_multi_cube_return_to_drop_with_build5_encoder_odometry(tmp_path, kin):
    """End-to-end 2-cube closed loop: find red -> orbit -> grasp -> odom return to (0,0) -> release -> backup -> find blue -> grasp -> return -> DONE."""
    servo_path = _write_calibrated_servo(tmp_path, calibrated_gripper=True)
    bridge = HandEyeGraspBridge(kin=kin, servo_calibration_path=servo_path)
    clock = FakeClock()

    # Two cubes in world frame: cube 1 (red, +35 deg) ahead, cube 2 (blue, -30 deg) slightly right
    cubes_world = [
        {'x': 0.58, 'y': 0.05, 'yaw': 35.0, 'color': 'red', 'on_desk': True},
        {'x': 0.56, 'y': -0.06, 'yaw': -30.0, 'color': 'blue', 'on_desk': True},
    ]
    robot = {'x': 0.0, 'y': 0.0, 'yaw': 0.0}
    state_box = {'frame_id': 0, 'last_payload': None, 'active_idx': 0, 'ctrl': None}

    def cube_in_robot(c_row):
        dx = c_row['x'] - robot['x']
        dy = c_row['y'] - robot['y']
        c, s = math.cos(-robot['yaw']), math.sin(-robot['yaw'])
        bx_mm = (c * dx - s * dy) * 1000.0
        by_mm = (s * dx + c * dy) * 1000.0
        from visual_servo_nav.cube_yaw_estimator import normalize_theta_deg as _norm
        return [bx_mm, by_mm], _norm(c_row['yaw'] - math.degrees(robot['yaw']))

    def capture():
        state_box['frame_id'] += 1
        arm_pose = state_box['ctrl'].current_arm_pose
        # Render only remaining desk cubes (one at a time for clean visual separation)
        rem = [i for i, c in enumerate(cubes_world) if c['on_desk']]
        img = np.full((480, 640, 3), 210, dtype=np.uint8)
        dets = []
        if rem:
            idx = rem[0]
            state_box['active_idx'] = idx
            bxy, rth = cube_in_robot(cubes_world[idx])
            img, box = _project_cube_3d(kin, arm_pose, bxy, rth, color=cubes_world[idx]['color'])
            if box is not None:
                x, y, w, h = box
                dets.append({
                    'color': cubes_world[idx]['color'],
                    'confidence': 0.93,
                    'box_xywh': [x / 2.0, y / 2.0, w / 2.0, h / 2.0],
                })
        state_box['last_payload'] = {
            'model': 'frozen320',
            'frame_id': state_box['frame_id'],
            'frame_age_s': 0.02,
            'source_resolution': [640, 480],
            'canonical_resolution': [320, 240],
            'detections': dets,
        }
        return {'bgr': img, 'frame_id': state_box['frame_id'], 'age_s': 0.02}

    servo_cfg = build_servo_config(kin.calib['servo_calibration'], installation_id='sim-multi')
    link = FakeMotionLink(armed=True, servo_config=servo_cfg)

    class MultiSimArm(ArmExecutor):
        def execute_step(self, stage, pwms, duration_ms):
            res = super().execute_step(stage, pwms, duration_ms)
            if stage == 'lift':
                cubes_world[state_box['active_idx']]['on_desk'] = False
            return res

    arm = MultiSimArm(link, motion_enabled=True, servo_config=servo_cfg,
                      clock=clock.now, sleep=clock.sleep)

    def sim_sleep(dt):
        vx, vy, om = ctrl.last_twist
        c, s = math.cos(robot['yaw']), math.sin(robot['yaw'])
        robot['x'] += (c * vx - s * vy) * dt
        robot['y'] += (s * vx + c * vy) * dt
        robot['yaw'] += om * dt
        clock.sleep(dt)

    cfg = AutoGraspConfig(
        color='any', mode='full_grasp', allow_no_lidar=True,
        return_to_drop=True, drop_zone_xy_m=(0.0, 0.0), target_cubes=2,
        loop_period_s=0.10, servo_settle_s=0.10, task_timeout_s=180.0,
    )
    ctrl = AutoGraspController(
        config=cfg, kin=kin, bridge=bridge,
        frame_source=capture, detector_fetch=lambda: state_box['last_payload'],
        chassis_signs={'vx': 1, 'vy': 1, 'omega': 1}, chassis_calibrated=True,
        link=link, arm=arm, clock=clock.now, sleep=sim_sleep,
    )
    state_box['ctrl'] = ctrl
    snap = ctrl.run(max_steps=900)
    assert snap['state'] == AutoGraspState.DONE.value, snap
    assert snap['cubes_completed'] == 2
    assert snap['id4_commanded'] is False
    assert all(not c['on_desk'] for c in cubes_world)
    # Robot returned to drop zone (0, 0) via build5 encoder odometry within tolerance!
    assert math.hypot(robot['x'], robot['y']) <= 0.08
    assert snap['odometry']['source'] == 'c26diag'
    assert math.hypot(snap['odometry']['x'], snap['odometry']['y']) <= 0.06


# ---------------------------------------------------------------------------
# Module 2 (8099): onnx_4dof_v2 solver selection + rendered JS validity
# ---------------------------------------------------------------------------
def _resolve_v2_policy_path():
    from visual_servo_nav.hand_eye_bridge import resolve_onnx_v2_policy_path
    return resolve_onnx_v2_policy_path(None)


ACCEPTED_ONNX_V2 = _resolve_v2_policy_path()
onnx_v2_available = pytest.mark.skipif(
    not ACCEPTED_ONNX_V2.is_file(),
    reason='accepted v2 4-DOF ONNX artifact not present')
NODE = shutil.which('node')


def test_supported_solvers_add_v2_and_keep_the_v1_names():
    assert SUPPORTED_SOLVERS == ('analytic_ik', 'onnx_4dof', 'onnx_4dof_v2', 'onnx_4dof_v3')
    for name in ('analytic_ik', 'onnx_4dof', 'onnx_4dof_v2'):
        assert AutoGraspConfig(solver=name).solver == name
    with pytest.raises(ValueError, match='onnx_4dof_v2'):
        AutoGraspConfig(solver='magic')


def test_render_page_offers_v2_solver_and_valid_javascript():
    page = render_page()
    assert 'id="sel-solver"' in page
    for name in ('analytic_ik', 'onnx_4dof', 'onnx_4dof_v2'):
        assert f'<option value="{name}"' in page or f'value="{name}"' in page
    script = page[page.index('<script>') + len('<script>'):page.index('</script>')]
    assert 'onnx_4dof_v2' in page
    assert 'sel-solver' in script  # the page posts the selected solver verbatim
    if NODE is None:
        pytest.skip('node is not installed; cannot run node --check')
    with tempfile.TemporaryDirectory() as td:
        js = Path(td) / 'console8099.js'
        js.write_text(script, encoding='utf-8')
        proc = subprocess.run([NODE, '--check', str(js)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert proc.stderr.strip() == ''


def test_start_mission_accepts_v2_and_rejects_unknown_solver():
    mgr = AutoGraspSessionManager(serial_port='COM-TEST-NOT-OPENED')
    with pytest.raises(ValueError, match='onnx_4dof_v2'):
        mgr.start_mission({'mode': 'dry_run', 'solver': 'magic'})
    assert mgr._running is False


@onnx_v2_available
def test_v2_solver_plan_through_the_8099_bridge_is_reachable_and_never_id4(tmp_path, kin):
    servo_path = _write_calibrated_servo(tmp_path, calibrated_gripper=True)
    bridge = HandEyeGraspBridge(kin=kin, servo_calibration_path=servo_path,
                                onnx_policy_path=tmp_path / 'no-v1.onnx')
    assert bridge.onnx_solver.available is False
    plan = bridge.plan_4axis_grasp(
        {'cx': 320.0, 'cy': 240.0, 'label': 'red', 'score': 0.9},
        dict(ALIGN_POSE_PWMS), solver='onnx_4dof_v2', axial_tip_compensation=True,
        grasp_z_mm=kin.desk_z_mm + 15.0,
    )
    assert plan['solver'] == 'onnx_4dof_v2'
    assert plan['fallback_used'] is False
    assert plan['reachable'] is True
    assert plan['grasp']['tip_axial_offset_mm'] == -10.0
    assert plan['grasp']['fk_err_mm'] <= 2.0
    for step in plan['steps']:
        assert DISABLED_CHANNEL not in step['pwms']
        assert all(900 <= pwm <= 2100 for pwm in step['pwms'].values())


def test_grasp_offset_and_pitch_controls_validated_and_rendered():
    assert AutoGraspConfig(grasp_x_offset_mm=25.0, grasp_y_offset_mm=-5.0, preferred_pitch_deg=170.0).grasp_x_offset_mm == 25.0
    with pytest.raises(ValueError, match='grasp_x_offset_mm'):
        AutoGraspConfig(grasp_x_offset_mm=80.0)
    page = render_page()
    for token in ('id="sel-pitch"', 'id="sel-yaw-tol"', 'id="grasp-dx"', 'id="grasp-dy"',
                  'id="btn-reset-search"', 'id="btn-reset-align"',
                  'id="pane-manual"', 'id="btn-jog-all"', 'id="btn-save-gripper"'):
        assert token in page


def test_unified_8099_manual_jog_and_gripper_save(tmp_path):
    servo_path = _write_calibrated_servo(tmp_path, calibrated_gripper=True)
    created_links = []

    def fake_factory(_port, servo_cfg):
        lnk = FakeMotionLink(armed=True, servo_config=servo_cfg)
        created_links.append(lnk)
        return lnk

    mgr = AutoGraspSessionManager(
        servo_calibration_path=servo_path,
        link_factory=fake_factory,
        check_8095_fn=lambda: (True, None),
    )
    with pytest.raises(PermissionError):
        mgr.manual_jog(pwms={1: 1600}, onsite_confirmed=False)
    with pytest.raises(ValueError, match='ID 4'):
        mgr.manual_jog(pwms={4: 1500}, onsite_confirmed=True)
    assert created_links == []

    jog = mgr.manual_jog(pwms={1: 1600}, duration_ms=600, onsite_confirmed=True)
    assert jog['ok'] is True and jog['pwms'] == {1: 1600}
    assert len(created_links) == 1 and created_links[0].stops >= 1

    saved = mgr.save_gripper_cfg(open_pwm=1220, close_pwm=1780, tip_z_offset_mm=-18.0)
    assert saved['ok'] is True and saved['gripper']['tip_z_offset_mm'] == -18.0
    st = mgr.status()
    assert st['readiness']['gripper']['open_pwm'] == 1220
    assert st['readiness']['gripper']['tip_z_offset_mm'] == -18.0
    # Cached bridge instance must be reused across status() polls (no per-poll ONNX reload)
    b1 = mgr._cached_bridge
    mgr.status()
    assert mgr._cached_bridge is b1
    assert 'id="chk-live-preview"' in render_page()


def test_demo_hardening_serial_mutex_live_jpeg_cache_and_release_keepalive(tmp_path):
    """Verify release_gripper feeds keepalive, concurrent calls reject cleanly, and live_jpeg caches."""
    servo_path = _write_calibrated_servo(tmp_path, calibrated_gripper=True)
    frame_calls = [0]
    img = np.full((480, 640, 3), 200, dtype=np.uint8)
    links = []

    def fake_frame():
        frame_calls[0] += 1
        return {'bgr': img, 'frame_id': frame_calls[0], 'age_s': 0.01}

    def fake_factory(_port, servo_cfg):
        lnk = FakeMotionLink(armed=True, servo_config=servo_cfg)
        links.append(lnk)
        return lnk

    mgr = AutoGraspSessionManager(
        servo_calibration_path=servo_path,
        frame_source=fake_frame,
        detector_fetch=lambda: {'model': 'frozen320', 'frame_id': 1, 'frame_age_s': 0.01, 'detections': []},
        link_factory=fake_factory,
        check_8095_fn=lambda: (True, None),
    )

    # 1) release_gripper must feed zero-wheel keepalive multiple times (no 300 ms watchdog expiry!)
    rel = mgr.release_gripper(onsite_confirmed=True)
    assert rel['ok'] is True and len(links) == 1
    assert len(links[0].twists) >= 5, f'expected keepalive twists during release, got {len(links[0].twists)}'
    assert links[0].stops >= 1

    # 2) live_jpeg caches within 150 ms so multiple tabs do not multiply Pi load
    jpg1, info1 = mgr.live_jpeg(color='any', pose_name='align', orbit_trigger_deg=10.0)
    jpg2, info2 = mgr.live_jpeg(color='any', pose_name='align', orbit_trigger_deg=10.0)
    assert jpg1 and jpg1 == jpg2
    assert frame_calls[0] == 1

    # 3) Holding _serial_lock rejects concurrent reset_arm_pose cleanly with ValueError (400, not crash)
    assert mgr._serial_lock.acquire(blocking=False)
    try:
        with pytest.raises(ValueError, match='占用串口'):
            mgr.reset_arm_pose(pose_name='search', onsite_confirmed=True)
    finally:
        mgr._serial_lock.release()



def test_reset_arm_pose_requires_onsite_and_moves_to_initial_search_pose(tmp_path):
    servo_path = _write_calibrated_servo(tmp_path, calibrated_gripper=True)
    created_links = []

    def fake_factory(_port, servo_cfg):
        lnk = FakeMotionLink(armed=True, servo_config=servo_cfg)
        created_links.append(lnk)
        return lnk

    mgr = AutoGraspSessionManager(
        servo_calibration_path=servo_path,
        link_factory=fake_factory,
        check_8095_fn=lambda: (True, None),
    )
    with pytest.raises(PermissionError):
        mgr.reset_arm_pose(pose_name='search', onsite_confirmed=False)
    assert created_links == []

    res = mgr.reset_arm_pose(pose_name='search', onsite_confirmed=True)
    assert res['ok'] is True and res['pose_name'] == 'search'
    assert res['pwms'] == {0: 1500, 1: 1856, 2: 2100, 3: 900, 5: 1250}
    assert 4 not in res['pwms']
    assert len(created_links) == 1 and created_links[0].stops >= 1


# ---------------------------------------------------------------------------
# Module 3: near-to-far smart search, adaptive timing, pose filter, UI labels
# ---------------------------------------------------------------------------
class RecordingArm:
    """Minimal ArmExecutor stand-in that records steps and can advance FakeClock."""

    def __init__(self, clock=None, internal_sleep_s=0.0):
        self.clock = clock
        self.internal_sleep_s = float(internal_sleep_s)
        self.steps = []

    def execute_step(self, stage, pwms, duration_ms):
        assert 4 not in {int(k) for k in pwms}, 'ID 4 must never reach an arm step'
        if self.clock is not None and self.internal_sleep_s > 0.0:
            self.clock.sleep(self.internal_sleep_s)
        record = {
            'stage': stage,
            'pwms': {int(k): int(v) for k, v in pwms.items()},
            'duration_ms': int(duration_ms),
            'status': 'sent',
        }
        self.steps.append(record)
        return dict(record)


def _cube_scene(x_mm, y_mm=0.0, theta_deg=0.0, color='red'):
    best = {
        'color': color,
        'center_xy_mm': [float(x_mm), float(y_mm)],
        'center_xyz_mm': [float(x_mm), float(y_mm), 30.0],
        'theta_deg': float(theta_deg),
        'yaw_confident': True,
    }
    det = {'cx': 320.0, 'cy': 240.0, 'color': color, 'score': 0.9}
    return {
        'best': best,
        'detector': {'detections': [det]},
        'cubes': [best],
        'overlay_bgr': None,
    }


def _empty_scene():
    return {'best': None, 'detector': {'detections': []}, 'cubes': [], 'overlay_bgr': None}


def _make_scan_controller(
    tmp_path, kin, *, scene_fn=None, motion=True, config_kwargs=None,
    arm_sleep_s=0.0,
):
    servo_path = _write_calibrated_servo(tmp_path, calibrated_gripper=True)
    bridge = HandEyeGraspBridge(kin=kin, servo_calibration_path=servo_path)
    clock = FakeClock()
    img = np.full((480, 640, 3), 210, dtype=np.uint8)
    mode = 'align_only' if motion else 'dry_run'
    kwargs = {
        'color': 'red',
        'mode': mode,
        'allow_no_lidar': True,
        'loop_period_s': 0.05,
        'servo_settle_s': 0.05,
        'task_timeout_s': 600.0,
    }
    if config_kwargs:
        kwargs.update(config_kwargs)
    cfg = AutoGraspConfig(**kwargs)
    link = None
    arm = None
    if motion:
        servo_cfg = build_servo_config(kin.calib['servo_calibration'],
                                       installation_id='scan-flow-test')
        link = FakeMotionLink(armed=True, servo_config=servo_cfg)
        arm = RecordingArm(clock, internal_sleep_s=arm_sleep_s)
    ctrl = AutoGraspController(
        config=cfg,
        kin=kin,
        bridge=bridge,
        frame_source=lambda: {'bgr': img, 'frame_id': 1, 'age_s': 0.01},
        detector_fetch=lambda: {
            'model': 'frozen320', 'frame_id': 1, 'frame_age_s': 0.01, 'detections': [],
        },
        chassis_signs={'vx': 1, 'vy': 1, 'omega': 1},
        chassis_calibrated=True,
        link=link,
        arm=arm,
        clock=clock.now,
        sleep=clock.sleep,
    )
    if scene_fn is not None:
        ctrl._sense_scene = lambda **kw: (scene_fn(ctrl), None)
    return ctrl, link, arm, clock


def _step_until(ctrl, predicate, max_steps=160):
    for _ in range(max_steps):
        ctrl.step()
        if predicate():
            return True
    return False


def _history_targets(ctrl):
    return [row['to'] for row in ctrl.history]


def test_smart_search_near_first_acquires_and_skips_far_approach(tmp_path, kin):
    ctrl, link, arm, _ = _make_scan_controller(
        tmp_path, kin,
        scene_fn=lambda c: _cube_scene(250.0, 5.0, 20.0)
        if c.state == AutoGraspState.SCAN_NEAR else _empty_scene(),
        config_kwargs={'search_confirm_frames': 2, 'scan_near_scan_frames': 4},
    )
    assert _step_until(ctrl, lambda: ctrl.state == AutoGraspState.FINE_ALIGN_AND_ORBIT)
    states = _history_targets(ctrl)
    assert states[:3] == ['ARM_TO_SEARCH', 'SCAN_NEAR', 'FINE_ALIGN_AND_ORBIT']
    for skipped in ('SCAN_FAR', 'SEARCH_SPIN', 'APPROACH_FAR', 'BRAKE_AND_PITCH_DOWN'):
        assert skipped not in states
    # Near scan observes at ALIGN_POSE (ID1=1589) and never lifts to SEARCH_POSE.
    assert ctrl.current_arm_pose[1] == int(ALIGN_POSE_PWMS[1]) == 1589
    assert arm.steps and arm.steps[0]['stage'] == 'arm_to_near_scan'
    assert arm.steps[0]['pwms'][1] == 1589
    assert all(step['stage'] != 'pitch_to_search' for step in arm.steps)
    # No chassis spinning or steering during the near scan.
    assert link.twists
    assert all(twist == (0.0, 0.0, 0.0) for twist in link.twists)
    assert all(4 not in step['pwms'] for step in arm.steps)
    assert ctrl.id4_commanded is False


def test_smart_search_near_range_gate_ignores_far_and_escalates(tmp_path, kin):
    ctrl, link, arm, _ = _make_scan_controller(
        tmp_path, kin,
        scene_fn=lambda c: _cube_scene(500.0, 0.0, 10.0),
        config_kwargs={
            'search_confirm_frames': 1,
            'scan_near_scan_frames': 2,
            'scan_far_dwell_frames': 1,
        },
    )
    assert _step_until(ctrl, lambda: ctrl.state == AutoGraspState.APPROACH_FAR)
    rows = ctrl.history
    states = [row['to'] for row in rows]
    assert states[:4] == [
        'ARM_TO_SEARCH', 'SCAN_NEAR', 'SCAN_FAR', 'APPROACH_FAR',
    ]
    assert 'near_scan_no_target' in rows[2]['reason']
    assert 'target_during_yaw_sweep(center)' in rows[3]['reason']
    assert ctrl.current_arm_pose[1] == int(SEARCH_POSE_PWMS[1]) == 1856
    assert ctrl.current_arm_pose[0] == 1500
    assert 'pitch_to_search' in [step['stage'] for step in arm.steps]
    # 500 mm is outside the 12-35 cm near band, so SCAN_NEAR must not lock onto it.
    assert all('near_target_acquired' not in row['reason'] for row in rows)


def test_smart_search_yaw_sweep_finds_side_target_and_recenters_before_approach(tmp_path, kin):
    ctrl, link, arm, clock = _make_scan_controller(
        tmp_path, kin,
        scene_fn=lambda c: (
            _cube_scene(620.0, 200.0, 15.0)
            if (c.state == AutoGraspState.SCAN_FAR and c.current_arm_pose.get(0) == 1720)
            else _empty_scene()
        ),
        config_kwargs={
            'search_confirm_frames': 2,
            'scan_near_scan_frames': 1,
            'scan_far_dwell_frames': 2,
            'far_side_reacquire_s': 2.0,
        },
    )
    assert _step_until(ctrl, lambda: ctrl.state == AutoGraspState.APPROACH_FAR)
    rows = ctrl.history
    states = [row['to'] for row in rows]
    assert states[:3] == ['ARM_TO_SEARCH', 'SCAN_NEAR', 'SCAN_FAR']
    assert states[3] == 'APPROACH_FAR'
    assert 'target_during_yaw_sweep(left)' in rows[3]['reason']
    sweep_steps = [step for step in arm.steps if step['stage'].startswith('base_yaw')]
    assert [step['stage'] for step in sweep_steps] == [
        'base_yaw_sweep', 'base_yaw_center',
    ]
    assert sweep_steps[0]['pwms'] == {0: 1720}
    assert sweep_steps[1]['pwms'] == {0: 1500}
    assert all(900 <= step['pwms'][0] <= 2100 for step in sweep_steps)
    assert all(set(step['pwms']) == {0} for step in sweep_steps)
    assert ctrl.current_arm_pose[0] == 1500
    assert ctrl.current_arm_pose[1] == 1856
    # No wheel spin happened during the whole yaw sweep.
    assert all(twist[0] == 0.0 and twist[1] == 0.0 for twist in link.twists)
    assert all(abs(twist[2]) < 1e-6 for twist in link.twists)
    # Target is temporarily out of view after ID0 recenters: chassis turns toward the
    # side where the cube was seen (left -> positive CCW omega).
    before = len(link.twists)
    ctrl.step()
    assert ctrl.state == AutoGraspState.APPROACH_FAR
    new_twists = link.twists[before:]
    assert new_twists and all(twist[2] > 0.0 for twist in new_twists)
    assert new_twists[-1][2] == pytest.approx(ctrl.config.max_omega_search)


def test_smart_search_sweep_exhausted_enters_segmented_search_spin_with_rechecks(tmp_path, kin):
    visible = {'flag': False}
    ctrl, link, arm, _ = _make_scan_controller(
        tmp_path, kin,
        scene_fn=lambda c: _cube_scene(700.0, 0.0, 5.0) if visible['flag'] else _empty_scene(),
        config_kwargs={
            'search_confirm_frames': 1,
            'scan_near_scan_frames': 1,
            'scan_far_dwell_frames': 1,
            'search_spin_segment_ticks': 3,
            'search_spin_pause_ticks': 2,
            'search_spin_direction': 1,
        },
    )
    assert _step_until(ctrl, lambda: ctrl.state == AutoGraspState.SEARCH_SPIN)
    rows = ctrl.history
    states = [row['to'] for row in rows]
    assert states[:4] == ['ARM_TO_SEARCH', 'SCAN_NEAR', 'SCAN_FAR', 'SEARCH_SPIN']
    assert 'far_yaw_sweep_exhausted' in rows[3]['reason']
    sweep_yaws = [step['pwms'][0] for step in arm.steps if step['stage'] == 'base_yaw_sweep']
    assert sweep_yaws == [1720, 1280, 1500]
    assert all(900 <= pwm <= 2100 for pwm in sweep_yaws)
    assert ctrl.current_arm_pose[0] == 1500
    assert all(4 not in step['pwms'] for step in arm.steps)
    # All chassis twists before SEARCH_SPIN were zero (no blind wheel spin).
    assert all(abs(twist[2]) < 1e-6 for twist in link.twists)
    marker = len(link.twists)
    for _ in range(10):
        ctrl.step()
    phase_twists = link.twists[marker:marker + 10]
    assert len(phase_twists) == 10
    assert all(twist[0] == 0.0 and twist[1] == 0.0 for twist in phase_twists)
    assert all(twist[2] > 0.0 for twist in phase_twists[:3])
    assert all(twist == (0.0, 0.0, 0.0) for twist in phase_twists[3:5])
    assert all(twist[2] > 0.0 for twist in phase_twists[5:8])
    assert all(twist == (0.0, 0.0, 0.0) for twist in phase_twists[8:10])
    assert all(twist[2] == pytest.approx(ctrl.config.max_omega_search)
               for twist in phase_twists[:3])
    # A target appearing during a pause is confirmed and hands off to APPROACH_FAR.
    visible['flag'] = True
    ctrl.step()
    assert ctrl.state == AutoGraspState.APPROACH_FAR
    assert link.twists[-1] == (0.0, 0.0, 0.0)


def test_smart_search_disabled_keeps_legacy_search_spin_flow(tmp_path, kin):
    ctrl, link, arm, _ = _make_scan_controller(
        tmp_path, kin,
        scene_fn=lambda c: _empty_scene(),
        config_kwargs={'smart_search': False, 'search_confirm_frames': 1},
    )
    assert _step_until(ctrl, lambda: ctrl.state == AutoGraspState.SEARCH_SPIN)
    states = _history_targets(ctrl)
    assert states[:2] == ['ARM_TO_SEARCH', 'SEARCH_SPIN']
    assert 'SCAN_NEAR' not in states and 'SCAN_FAR' not in states
    assert arm.steps and arm.steps[0]['stage'] == 'arm_to_search'
    assert arm.steps[0]['pwms'] == {0: 1500, 1: 1856, 2: 2100, 3: 900, 5: 1250}
    assert ctrl.current_arm_pose[0] == 1500
    ctrl.step()
    assert link.twists[-1][2] == pytest.approx(ctrl.config.max_omega_search)


def test_smart_search_dry_run_zero_writes_and_estop_latches_during_scan_far(tmp_path, kin):
    ctrl, _, _, _ = _make_scan_controller(
        tmp_path, kin, scene_fn=lambda c: _empty_scene(), motion=False,
        config_kwargs={'scan_near_scan_frames': 1, 'scan_far_dwell_frames': 1,
                       'search_confirm_frames': 1},
    )
    for _ in range(40):
        ctrl.step()
    snap = ctrl.snapshot()
    assert snap['hardware_writes'] == 0
    assert snap['id4_commanded'] is False
    assert 'SCAN_NEAR' in _history_targets(ctrl)
    assert 'SCAN_FAR' in _history_targets(ctrl)
    assert snap['smart_search'] is True

    motion_ctrl, link, _, _ = _make_scan_controller(
        tmp_path, kin, scene_fn=lambda c: _empty_scene(),
        config_kwargs={'scan_near_scan_frames': 1, 'search_confirm_frames': 1},
    )
    assert _step_until(motion_ctrl, lambda: motion_ctrl.state == AutoGraspState.SCAN_FAR, max_steps=10)
    # Scan-far arm move must feed zero-wheel keepalive writes (not just a single write).
    assert len(link.twists) >= 1
    assert all(twist == (0.0, 0.0, 0.0) for twist in link.twists)
    snap2 = motion_ctrl.request_estop('scan_far_estop')
    assert snap2['state'] == AutoGraspState.ESTOP_LOCKED.value
    assert link.stops >= 1
    motion_ctrl.step()
    assert motion_ctrl.state == AutoGraspState.ESTOP_LOCKED


def test_adaptive_step_duration_scales_with_pwm_delta_and_clamps():
    cfg = AutoGraspConfig()
    assert compute_adaptive_step_duration({1: 1540}, {1: 1503}, cfg) == 450
    assert compute_adaptive_step_duration({1: 1500}, {1: 1500}, cfg) == 450
    assert compute_adaptive_step_duration({1: 1589}, {1: 1856}, cfg) == 1200
    assert compute_adaptive_step_duration({1: 2100}, {1: 900}, cfg) == 1200
    wide = AutoGraspConfig(grasp_step_duration_ms=3000, step_duration_ms_per_pwm=8.0)
    assert compute_adaptive_step_duration({1: 2100}, {1: 900}, wide) == 3000
    assert compute_adaptive_step_duration({1: 1550}, {1: 1500}, wide) == 450
    for target in (1500, 1501, 1550, 1700, 1900, 2100):
        dur = compute_adaptive_step_duration({1: target}, {1: 1500}, cfg)
        assert 450 <= dur <= 3000
    fixed = AutoGraspConfig(adaptive_step_duration=False, grasp_step_duration_ms=900)
    assert compute_adaptive_step_duration({1: 1504}, {1: 1500}, fixed) == 900


def test_config_validation_for_smart_search_and_adaptive_bounds():
    with pytest.raises(ValueError, match='grasp_step_duration_ms'):
        AutoGraspConfig(grasp_step_duration_ms=300)
    with pytest.raises(ValueError, match='min_step_duration_ms'):
        AutoGraspConfig(min_step_duration_ms=300)
    with pytest.raises(ValueError, match='min_step_duration_ms'):
        AutoGraspConfig(grasp_step_duration_ms=900, min_step_duration_ms=1000)
    with pytest.raises(ValueError, match='base_yaw_left_pwm'):
        AutoGraspConfig(base_yaw_left_pwm=2300)
    with pytest.raises(ValueError, match='base_yaw_right_pwm'):
        AutoGraspConfig(base_yaw_right_pwm=800)
    with pytest.raises(ValueError, match='smart_search'):
        AutoGraspConfig(smart_search='yes')
    with pytest.raises(ValueError, match='scan_near_max_mm'):
        AutoGraspConfig(scan_near_min_mm=350.0, scan_near_max_mm=120.0)
    with pytest.raises(ValueError, match='scan_far_dwell_frames'):
        AutoGraspConfig(scan_far_dwell_frames=0)
    with pytest.raises(ValueError, match='search_spin_segment_ticks'):
        AutoGraspConfig(search_spin_segment_ticks=0)
    with pytest.raises(ValueError, match='step_duration_ms_per_pwm'):
        AutoGraspConfig(step_duration_ms_per_pwm=0.0)
    # Lowered bound accepts 450 ms caps; larger cap up to 3000 ms stays valid.
    assert AutoGraspConfig(grasp_step_duration_ms=450).grasp_step_duration_ms == 450
    assert AutoGraspConfig(grasp_step_duration_ms=3000).grasp_step_duration_ms == 3000


def test_arm_step_overlaps_settle_but_full_settle_flag_waits_completion(tmp_path, kin):
    ctrl, _, arm, clock = _make_scan_controller(
        tmp_path, kin, scene_fn=lambda c: _empty_scene(),
        arm_sleep_s=0.4,
        config_kwargs={'servo_settle_s': 0.1},
    )
    t0 = clock.now()
    assert ctrl._execute_arm_step('pre_grasp', {1: 1600}, 1000, full_settle=False)
    overlap_elapsed = clock.now() - t0
    assert overlap_elapsed == pytest.approx(1.0, abs=1e-6)
    assert ctrl.last_arm_step['stage'] == 'pre_grasp'
    assert ctrl.last_arm_step['full_settle'] is False
    assert ctrl.last_arm_step['elapsed_ms'] == pytest.approx(400.0, abs=1.0)
    t1 = clock.now()
    assert ctrl._execute_arm_step('descend', {1: 1500}, 1000, full_settle=True)
    full_elapsed = clock.now() - t1
    assert full_elapsed == pytest.approx(1.4, abs=1e-6)
    assert full_elapsed > overlap_elapsed
    assert ctrl.last_arm_step['full_settle'] is True


def test_streamline_lift_to_verify_and_adaptive_grasp_durations(tmp_path, kin):
    plan_steps = [
        {'stage': 'pre_grasp', 'pwms': {0: 1503, 1: 1057, 2: 1831, 3: 1052, 5: 1250}},
        {'stage': 'descend', 'pwms': {0: 1503, 1: 930, 2: 1842, 3: 1190, 5: 1250}},
        {'stage': 'close_gripper', 'pwms': {5: 1750}},
        {'stage': 'lift', 'pwms': {0: 1503, 1: 1057, 2: 1831, 3: 1052, 5: 1750}},
    ]
    assert can_streamline_lift_to_align(
        plan_steps[3]['pwms'], plan_steps[2]['pwms'] | {0: 1503, 1: 930, 2: 1842, 3: 1190},
        ALIGN_POSE_PWMS) is True
    bad_lift = dict(plan_steps[3]['pwms'])
    bad_lift[1] = 1750
    assert can_streamline_lift_to_align(
        bad_lift, {0: 1503, 1: 930, 2: 1842, 3: 1190}, ALIGN_POSE_PWMS) is False

    for streamline in (True, False):
        ctrl, _, arm, _ = _make_scan_controller(
            tmp_path, kin, scene_fn=lambda c: _empty_scene(), motion=True,
            config_kwargs={
                'mode': 'full_grasp', 'streamline_lift_to_verify': streamline,
                'close_gripper_duration_ms': 900,
            },
        )
        ctrl.state = AutoGraspState.GRASP_EXEC
        ctrl.last_plan = {'solver': 'analytic_ik', 'steps': plan_steps}
        ctrl.last_grasp_xy_mm = [170.0, 0.0]
        ctrl.step()
        assert ctrl.state == AutoGraspState.VISUAL_VERIFY
        stages_after_grasp = [step['stage'] for step in arm.steps]
        assert stages_after_grasp[:4] == ['pre_grasp', 'descend', 'close_gripper', 'lift']
        for step in arm.steps:
            assert 450 <= step['duration_ms'] <= 3000
            assert 4 not in step['pwms']
        descend = next(step for step in arm.steps if step['stage'] == 'descend')
        assert 450 <= descend['duration_ms'] < 1200
        close_step = next(step for step in arm.steps if step['stage'] == 'close_gripper')
        assert close_step['duration_ms'] == 900
        if streamline:
            lift = next(step for step in arm.steps if step['stage'] == 'lift')
            assert lift['pwms'] == {0: 1500, 1: 1589, 2: 2100, 3: 900, 5: 1750}
            ctrl.step()
            assert 'verify_pose' not in [step['stage'] for step in arm.steps]
            assert ctrl.last_arm_step['stage'] == 'lift'
        else:
            lift = next(step for step in arm.steps if step['stage'] == 'lift')
            assert lift['pwms'] == plan_steps[3]['pwms']
            ctrl.step()
            assert 'verify_pose' in [step['stage'] for step in arm.steps]
            assert ctrl.last_arm_step['stage'] == 'verify_pose'
        assert ctrl.state == AutoGraspState.DONE


def test_circular_theta_median_is_wrap_aware_around_45_and_pose_filter_smooths_jitter():
    assert circular_theta_median_deg([44.0, -44.0, 43.0]) == pytest.approx(44.0)
    assert circular_theta_median_deg([-45.0, 44.0, -44.5]) == pytest.approx(45.0)
    assert circular_theta_median_deg([42.0, -44.0, 43.0]) == pytest.approx(43.0)
    assert circular_theta_median_deg([]) is None

    filt = PoseMedianFilter(window=3)
    filt.update({'center_xy_mm': [170.0, 0.0], 'theta_deg': 44.0, 'yaw_confident': True})
    filt.update({'center_xy_mm': [200.0, 20.0], 'theta_deg': -44.0, 'yaw_confident': True})
    out = filt.update({'center_xy_mm': [171.0, -1.0], 'theta_deg': 43.0, 'yaw_confident': True})
    assert out['center_xy_mm'] == pytest.approx([171.0, 0.0])
    assert out['theta_deg'] == pytest.approx(44.0)
    assert out['yaw_confident'] is True
    assert filt.sample_count() == 3
    no_conf = filt.update({'center_xy_mm': [172.0, 1.0], 'theta_deg': 80.0, 'yaw_confident': False})
    assert no_conf['yaw_confident'] is False and no_conf['theta_deg'] is None
    # Sliding window keeps the newest 3 samples: [200,171,172] -> 172, [-1,0?] etc.
    assert no_conf['center_xy_mm'] == pytest.approx([172.0, 1.0])
    filt.reset()
    assert filt.sample_count() == 0


def test_fine_align_uses_three_frame_median_and_resets_on_entry_and_loss(tmp_path, kin):
    frames = [
        _cube_scene(170.0, 0.0, 44.0),
        _cube_scene(220.0, 30.0, -44.0),
        _cube_scene(171.0, -1.0, 43.0),
    ]

    def scene_fn(c):
        if c.state == AutoGraspState.SCAN_NEAR:
            return _cube_scene(250.0, 0.0, 20.0)
        if frames:
            return frames.pop(0)
        return _empty_scene()

    ctrl, _, _, _ = _make_scan_controller(
        tmp_path, kin, scene_fn=scene_fn,
        config_kwargs={'search_confirm_frames': 2, 'scan_near_scan_frames': 5},
    )
    assert _step_until(ctrl, lambda: ctrl.state == AutoGraspState.FINE_ALIGN_AND_ORBIT)
    # Filter buffer is reset on state entry.
    assert ctrl._pose_filter.sample_count() == 0

    ctrl.step()
    assert ctrl._pose_filter.sample_count() == 1
    assert 'theta=+44.0deg' in ctrl.last_detail
    ctrl.step()
    assert ctrl._pose_filter.sample_count() == 2
    assert 'theta=+45.0deg' in ctrl.last_detail
    assert 'X=195.0, Y=15.0' in ctrl.last_detail
    ctrl.step()
    assert ctrl._pose_filter.sample_count() == 3
    # Single-frame jitter (220,30,-44) and raw (171,-1,43) are medians to (171,0,44).
    assert 'theta=+44.0deg' in ctrl.last_detail
    assert 'X=171.0, Y=0.0' in ctrl.last_detail

    # Target loss resets the buffer; a fresh target starts a new window.
    ctrl.step()
    assert ctrl.state == AutoGraspState.FINE_ALIGN_AND_ORBIT
    assert ctrl._pose_filter.sample_count() == 0
    assert ctrl.last_detail == 'near_target_briefly_missing'
    frames.append(_cube_scene(175.0, 2.0, 20.0))
    ctrl.step()
    assert ctrl._pose_filter.sample_count() == 1
    assert 'X=175.0, Y=2.0' in ctrl.last_detail


def test_upgraded_console_labels_smart_search_and_scan_states():
    page = render_page()
    for token in (
        'id="m-scan"', 'id="chk-smart-search"', 'SCAN_NEAR', 'SCAN_FAR',
        'SEARCH_SPIN', 'smart_search', '近距', '摆头', '分段',
    ):
        assert token in page, f'missing {token} in 8099 page'
    script = page[page.index('<script>') + len('<script>'):page.index('</script>')]
    for token in ('STATE_LABELS', 'SCAN_NEAR', 'SCAN_FAR', 'chk-smart-search', 'smart_search'):
        assert token in script

    mgr = AutoGraspSessionManager(serial_port='COM-TEST-NOT-OPENED')
    with pytest.raises(ValueError, match='smart_search'):
        mgr.start_mission({'mode': 'dry_run', 'smart_search': 'yes'})


# ---------------------------------------------------------------------------
# Module 4: adaptive dual-model selection, target lock, slew limiter, PD damping
# ---------------------------------------------------------------------------
def _model_payload(model, frame_id=1, detections=None):
    return {
        'model': model,
        'frame_id': int(frame_id),
        'frame_age_s': 0.01,
        'detections': list(detections or []),
    }


def _drive_to_scan_far_sweep(ctrl):
    assert _step_until(
        ctrl, lambda: ctrl.state == AutoGraspState.SCAN_FAR, max_steps=20)
    # First SCAN_FAR step lifts the arm to SEARCH_POSE; the next step senses a sweep frame.
    ctrl.step()
    assert ctrl._scan_far_lifted is True


def test_adaptive_dual_model_success_uses_search640_in_stationary_scan_far(
        tmp_path, kin):
    assert AutoGraspConfig().use_search640_far is True
    calls = []

    def fetch(*, model):
        calls.append(model)
        return _model_payload(model, frame_id=len(calls))

    ctrl, _, _, _ = _make_scan_controller(
        tmp_path, kin, motion=False,
        config_kwargs={
            'scan_near_scan_frames': 1,
            'search_confirm_frames': 1,
            'scan_far_dwell_frames': 1,
            'use_search640_far': True,
        },
    )
    ctrl.detector_fetch = fetch
    _drive_to_scan_far_sweep(ctrl)
    calls.clear()
    ctrl.step()
    assert ctrl.state == AutoGraspState.SCAN_FAR
    assert calls == ['search640']
    snap = ctrl.snapshot()
    assert snap['active_detector_model'] == 'search640'

    with pytest.raises(ValueError, match='use_search640_far'):
        AutoGraspConfig(use_search640_far='yes')


@pytest.mark.parametrize('failure_mode', ['raise', 'error_dict'])
def test_stationary_scan_far_falls_back_to_grasp320_when_search640_unavailable(
        tmp_path, kin, failure_mode):
    calls = []

    def fetch(*, model):
        calls.append(model)
        if model == 'search640':
            if failure_mode == 'raise':
                raise RuntimeError('search640 runtime missing')
            return {'error': 'missing_runtime_search_640'}
        return _model_payload(model, frame_id=len(calls))

    ctrl, _, _, _ = _make_scan_controller(
        tmp_path, kin, motion=False,
        config_kwargs={
            'scan_near_scan_frames': 1,
            'search_confirm_frames': 1,
            'scan_far_dwell_frames': 1,
            'use_search640_far': True,
        },
    )
    ctrl.detector_fetch = fetch
    _drive_to_scan_far_sweep(ctrl)
    calls.clear()
    ctrl.step()
    assert ctrl.state == AutoGraspState.SCAN_FAR
    assert calls == ['search640', 'grasp320']
    assert ctrl.snapshot()['active_detector_model'] == 'grasp320'


@pytest.mark.parametrize('state', [
    AutoGraspState.SCAN_NEAR,
    AutoGraspState.APPROACH_FAR,
    AutoGraspState.FINE_ALIGN_AND_ORBIT,
    AutoGraspState.STOP_AND_PLAN,
    AutoGraspState.VISUAL_VERIFY,
])
def test_fast_states_always_query_grasp320(tmp_path, kin, state):
    calls = []

    def fetch(*, model):
        calls.append(model)
        return _model_payload(model, frame_id=1)

    ctrl, _, _, _ = _make_scan_controller(tmp_path, kin, motion=False)
    ctrl.detector_fetch = fetch
    ctrl.state = state
    plane = (ctrl.config.object_height_mm
             if state in (AutoGraspState.FINE_ALIGN_AND_ORBIT,
                          AutoGraspState.VISUAL_VERIFY)
             else ctrl.config.grasp_waist_offset_mm)
    scene, err = ctrl._sense_scene(plane_offset_mm=plane)
    assert err is None and scene is not None
    assert calls == ['grasp320']
    assert ctrl.snapshot()['active_detector_model'] == 'grasp320'


def test_use_search640_far_false_keeps_grasp320_in_scan_far(tmp_path, kin):
    calls = []

    def fetch(*, model):
        calls.append(model)
        return _model_payload(model, frame_id=1)

    ctrl, _, _, _ = _make_scan_controller(
        tmp_path, kin, motion=False,
        config_kwargs={'use_search640_far': False},
    )
    ctrl.detector_fetch = fetch
    ctrl.state = AutoGraspState.SCAN_FAR
    scene, err = ctrl._sense_scene(
        plane_offset_mm=ctrl.config.grasp_waist_offset_mm)
    assert err is None and scene is not None
    assert calls == ['grasp320']
    assert ctrl.snapshot()['active_detector_model'] == 'grasp320'


def _locked_cube(x_mm, y_mm, color='red', theta_deg=0.0):
    return {
        'color': color,
        'center_xy_mm': [float(x_mm), float(y_mm)],
        'center_xyz_mm': [float(x_mm), float(y_mm), 30.0],
        'theta_deg': float(theta_deg),
        'yaw_confident': True,
        'detection': {'cx': 320.0, 'cy': 240.0, 'color': color, 'score': 0.9},
    }


def _multi_cube_scene(cubes, best_index=0):
    return {
        'best': cubes[best_index] if cubes else None,
        'detector': {'detections': [dict(c['detection']) for c in cubes]},
        'cubes': cubes,
        'overlay_bgr': None,
    }


def test_target_lock_prefers_nearest_matching_cube_within_radius(tmp_path, kin):
    assert AutoGraspConfig().target_lock_radius_mm == pytest.approx(70.0)
    ctrl, _, _, _ = _make_scan_controller(tmp_path, kin, motion=False)
    cube_a = _locked_cube(630.0, 0.0, color='red')
    cube_b = _locked_cube(600.0, 10.0, color='red')
    blue_near = _locked_cube(630.5, 0.5, color='blue')
    scene = _multi_cube_scene([blue_near, cube_a, cube_b], best_index=1)
    # Without a lock the legacy best candidate wins.
    assert ctrl._pick_target(scene) is cube_a
    ctrl.locked_target_xy_mm = [631.0, 1.0]
    # Color-filtered nearest neighbor within the 70 mm lock radius wins over best.
    assert ctrl._pick_target(scene) is cube_a
    # Lock nearer to B switches preference to B even though A is still `best`.
    ctrl.locked_target_xy_mm = [601.0, 9.0]
    assert ctrl._pick_target(scene) is cube_b
    # All matching cubes outside the radius -> fall back to `best`.
    ctrl.locked_target_xy_mm = [0.0, 0.0]
    assert ctrl._pick_target(scene) is cube_a
    with pytest.raises(ValueError, match='target_lock_radius_mm'):
        AutoGraspConfig(target_lock_radius_mm=0.0)


def test_target_lock_acquired_in_approach_far_and_sticks_to_locked_cube(tmp_path, kin):
    cube_a = _locked_cube(600.0, 0.0)
    cube_b = _locked_cube(630.0, 10.0)
    scene_box = {'cubes': [cube_a, cube_b], 'best_index': 1}
    ctrl, _, _, _ = _make_scan_controller(
        tmp_path, kin, motion=False,
        scene_fn=lambda c: _multi_cube_scene(
            scene_box['cubes'], scene_box['best_index']),
    )
    ctrl.state = AutoGraspState.APPROACH_FAR
    ctrl.step()
    assert ctrl.locked_target_xy_mm == pytest.approx([630.0, 10.0])
    assert ctrl.snapshot()['locked_target_xy_mm'] == pytest.approx([630.0, 10.0])
    assert ctrl.state == AutoGraspState.APPROACH_FAR
    # A different cube becomes `best`, but the lock keeps the original cube.
    scene_box['best_index'] = 0
    ctrl.step()
    assert ctrl.locked_target_xy_mm == pytest.approx([630.0, 10.0])
    assert ctrl.state == AutoGraspState.APPROACH_FAR


def test_target_lock_acquired_in_fine_align_and_cleared_on_loss_completion_reset(
        tmp_path, kin):
    frames = [_locked_cube(175.0, 5.0)]
    ctrl, _, _, clock = _make_scan_controller(
        tmp_path, kin, motion=False,
        scene_fn=lambda c: _multi_cube_scene(list(frames), 0) if frames else _empty_scene(),
        config_kwargs={'near_loss_timeout_s': 0.5},
    )
    ctrl.state = AutoGraspState.FINE_ALIGN_AND_ORBIT
    ctrl.step()
    assert ctrl.locked_target_xy_mm == pytest.approx([175.0, 5.0])
    snapshot = ctrl.snapshot()
    assert snapshot['locked_target_xy_mm'] == pytest.approx([175.0, 5.0])
    # Brief target loss resets filter/derivative state but keeps the lock until timeout.
    frames.clear()
    ctrl.step()
    assert ctrl.state == AutoGraspState.FINE_ALIGN_AND_ORBIT
    assert ctrl.locked_target_xy_mm == pytest.approx([175.0, 5.0])
    # Target-loss timeout faults and clears the lock.
    ctrl.last_target_seen_at = clock.now() - 1.0
    ctrl.step()
    assert ctrl.state == AutoGraspState.FAULT_STOP
    assert ctrl.locked_target_xy_mm is None
    assert ctrl.snapshot()['locked_target_xy_mm'] is None

    # Cube completion in VISUAL_VERIFY clears the lock.
    done_ctrl, _, _, _ = _make_scan_controller(
        tmp_path, kin, motion=False, scene_fn=lambda c: _empty_scene())
    close_pwm = int(done_ctrl.bridge.gripper_cfg['close_pwm'])
    done_ctrl.state = AutoGraspState.VISUAL_VERIFY
    done_ctrl.current_arm_pose = {
        0: 1500, 1: 1589, 2: 2100, 3: 900, 5: close_pwm,
    }
    done_ctrl.last_grasp_xy_mm = [175.0, 5.0]
    done_ctrl.locked_target_xy_mm = [175.0, 5.0]
    done_ctrl.step()
    assert done_ctrl.state == AutoGraspState.DONE
    assert done_ctrl.locked_target_xy_mm is None

    # Mission reset (IDLE -> ARM_TO_SEARCH) clears any stale lock.
    reset_ctrl, _, _, _ = _make_scan_controller(
        tmp_path, kin, motion=False, scene_fn=lambda c: _empty_scene())
    reset_ctrl.locked_target_xy_mm = [175.0, 5.0]
    reset_ctrl.step()
    assert reset_ctrl.state == AutoGraspState.ARM_TO_SEARCH
    assert reset_ctrl.locked_target_xy_mm is None

    # Losing the target in APPROACH_FAR clears the lock when re-entering SEARCH_SPIN.
    lost_ctrl, _, _, _ = _make_scan_controller(
        tmp_path, kin, motion=False, scene_fn=lambda c: _empty_scene())
    lost_ctrl.state = AutoGraspState.APPROACH_FAR
    lost_ctrl.locked_target_xy_mm = [630.0, 10.0]
    lost_ctrl.step()
    assert lost_ctrl.state == AutoGraspState.SEARCH_SPIN
    assert lost_ctrl.locked_target_xy_mm is None


def test_twist_slew_limiter_rates_zero_bypass_and_config_validation():
    limiter = TwistSlewLimiter()
    assert limiter.max_dvx_per_s == pytest.approx(0.35)
    assert limiter.max_dvy_per_s == pytest.approx(0.30)
    assert limiter.max_domega_per_s == pytest.approx(0.90)
    target = (0.12, 0.06, 0.22)
    assert limiter.limit(target, 0.1) == pytest.approx((0.035, 0.03, 0.09))
    assert limiter.limit(target, 0.1) == pytest.approx((0.07, 0.06, 0.18))
    assert limiter.limit(target, 0.1) == pytest.approx((0.105, 0.06, 0.22))
    assert limiter.limit(target, 0.1) == pytest.approx(target)
    # Zero twist bypasses immediately without any ramping lag, regardless of dt.
    assert limiter.limit((0.0, 0.0, 0.0), 0.0) == (0.0, 0.0, 0.0)
    # After zero the limiter ramps again from standstill.
    assert limiter.limit((0.12, 0.0, 0.0), 0.1) == pytest.approx((0.035, 0.0, 0.0))
    # Without elapsed time the limiter cannot ramp and passes the target through.
    assert limiter.limit((0.12, 0.0, 0.0), 0.0) == pytest.approx((0.12, 0.0, 0.0))
    with pytest.raises(ValueError, match='max_dvx_per_s'):
        TwistSlewLimiter(max_dvx_per_s=0.0)
    with pytest.raises(ValueError, match='max_domega_per_s'):
        TwistSlewLimiter(max_domega_per_s=-0.5)

    assert AutoGraspConfig().enable_slew_limiter is True
    with pytest.raises(ValueError, match='enable_slew_limiter'):
        AutoGraspConfig(enable_slew_limiter='yes')
    with pytest.raises(ValueError, match='max_dvx_per_s'):
        AutoGraspConfig(max_dvx_per_s=0.0)


def test_controller_slew_limiter_ramps_and_zero_or_estop_bypass_is_immediate(
        tmp_path, kin):
    ctrl, link, _, clock = _make_scan_controller(
        tmp_path, kin, motion=True, scene_fn=lambda c: _empty_scene(),
    )
    assert ctrl.config.enable_slew_limiter is True
    assert ctrl._submit_twist((0.0, 0.0, 0.0))
    clock.sleep(0.1)
    assert ctrl._submit_twist((0.12, 0.06, 0.22))
    assert ctrl.last_twist == pytest.approx((0.035, 0.03, 0.09), abs=1e-4)
    assert link.twists[-1] == pytest.approx((0.035, 0.03, 0.09), abs=1e-4)
    clock.sleep(0.1)
    assert ctrl._submit_twist((0.12, 0.06, 0.22))
    assert ctrl.last_twist == pytest.approx((0.07, 0.06, 0.18), abs=1e-4)
    # Zero twist bypasses the slew limiter immediately (no deceleration lag).
    assert ctrl._submit_twist((0.0, 0.0, 0.0))
    assert ctrl.last_twist == (0.0, 0.0, 0.0)
    assert link.twists[-1] == (0.0, 0.0, 0.0)
    # E-stop bypasses any limiter state and writes immediate zeros + stop latch.
    clock.sleep(0.1)
    assert ctrl._submit_twist((0.12, 0.06, 0.22))
    snap = ctrl.request_estop('slew_estop')
    assert snap['state'] == AutoGraspState.ESTOP_LOCKED.value
    assert snap['last_twist'] == [0.0, 0.0, 0.0]
    assert link.twists[-1] == (0.0, 0.0, 0.0)
    assert link.stops >= 1

    # Disabling the slew limiter restores immediate target twists.
    raw_ctrl, _, _, raw_clock = _make_scan_controller(
        tmp_path, kin, motion=True, scene_fn=lambda c: _empty_scene(),
        config_kwargs={'enable_slew_limiter': False},
    )
    assert raw_ctrl._submit_twist((0.0, 0.0, 0.0))
    raw_clock.sleep(0.1)
    assert raw_ctrl._submit_twist((0.12, 0.06, 0.22))
    assert raw_ctrl.last_twist == pytest.approx((0.12, 0.06, 0.22), abs=1e-4)


def test_near_align_pd_derivative_damping_is_gentle_and_bounded(tmp_path, kin):
    assert AutoGraspConfig().kd_x_near == pytest.approx(0.06)
    assert AutoGraspConfig().kd_y_near == pytest.approx(0.06)
    cfg = AutoGraspConfig()
    cube = {'center_xy_mm': [180.0, 12.0], 'theta_deg': 0.0, 'yaw_confident': True}
    undamped, _, _, _ = compute_near_align_orbit_twist(cube, orbiting=False, cfg=cfg)
    # Error shrinks by 1 mm over 0.1 s while approaching; derivative damping reduces both axes.
    damped, _, _, _ = compute_near_align_orbit_twist(
        cube, orbiting=False, cfg=cfg,
        prev_err_x_mm=11.0, prev_err_y_mm=13.0, dt_s=0.1)
    assert 0.0 < damped[0] < undamped[0]
    assert 0.0 < damped[1] < undamped[1]
    assert undamped[0] - damped[0] == pytest.approx(0.0006, abs=5e-5)
    assert undamped[1] - damped[1] == pytest.approx(0.0006, abs=5e-5)
    # Orbit branch also receives the derivative damping on its lateral/radial terms.
    cube_orbit = {'center_xy_mm': [180.0, 12.0], 'theta_deg': 35.0, 'yaw_confident': True}
    und_orbit, _, _, _ = compute_near_align_orbit_twist(cube_orbit, orbiting=False, cfg=cfg)
    dam_orbit, _, _, _ = compute_near_align_orbit_twist(
        cube_orbit, orbiting=False, cfg=cfg,
        prev_err_x_mm=11.0, prev_err_y_mm=13.0, dt_s=0.1)
    assert dam_orbit[0] < und_orbit[0]
    assert dam_orbit[1] < und_orbit[1]
    # Zero damping config reproduces the legacy P-only command exactly.
    no_kd = AutoGraspConfig(kd_x_near=0.0, kd_y_near=0.0)
    legacy, _, _, _ = compute_near_align_orbit_twist(cube, orbiting=False, cfg=no_kd)
    damped_zero, _, _, _ = compute_near_align_orbit_twist(
        cube, orbiting=False, cfg=no_kd,
        prev_err_x_mm=11.0, prev_err_y_mm=13.0, dt_s=0.1)
    assert damped_zero == legacy
    with pytest.raises(ValueError, match='kd_x_near'):
        AutoGraspConfig(kd_x_near=-0.01)
    with pytest.raises(ValueError, match='kd_y_near'):
        AutoGraspConfig(kd_y_near=1.5)


def test_fine_align_resets_derivative_state_on_entry_and_target_loss(tmp_path, kin):
    frames = [_locked_cube(175.0, 5.0)]
    ctrl, _, _, clock = _make_scan_controller(
        tmp_path, kin, motion=False,
        scene_fn=lambda c: _multi_cube_scene(list(frames), 0) if frames else _empty_scene(),
    )
    ctrl.state = AutoGraspState.FINE_ALIGN_AND_ORBIT
    ctrl._near_deriv = (9.0, 9.0, clock.now())
    ctrl._record_transition(AutoGraspState.FINE_ALIGN_AND_ORBIT, 'reset_deriv_test')
    assert ctrl._near_deriv is None
    ctrl.step()
    assert ctrl._near_deriv is not None
    frames.clear()
    ctrl.step()
    assert ctrl._near_deriv is None
