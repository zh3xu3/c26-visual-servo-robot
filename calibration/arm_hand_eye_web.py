"""Supervised 5-axis arm commissioning + Eye-in-Hand (HC070-3.75) web UI.

Runs as a standalone loopback-only server (default 127.0.0.1:8095), completely
separate from the motion-free 8100 test hub.  This module is now a thin HTTP +
CLI shell; the business core lives in ``calibration.arm_station_controller``,
the persistent STM32 session in ``calibration.arm_serial_session`` and the raw
HTML/CSS/JS template in ``calibration.arm_station_ui``.

Safety contract:
  * Starts LOCKED (no serial traffic, no DJR/P1500 centering, no wheel $Car:).
  * Requires explicit operator safety acknowledgement + unlock session before
    any servo movement is permitted.
  * Every physical move runs as an atomic transaction:
      $C26STATUS! -> $C26ARM! -> {#chPpwmTms!} -> interruptible wait -> $DST!
    so STM32 always returns to LOCKED immediately after motion settles.
  * Emergency stop ($DST!) aborts any active wait immediately and revokes the
    unlock session.
  * Computes exact 4x4 SE(3) Forward Kinematics matching C26 five_dof_arm.py
    (100 / 105 / 88 / 155 mm) from calibrated joint zero/sign/scale, pairs with
    live 640x480 HC070-3.75 detections from 127.0.0.1:8092, solves Tsai-Lenz
    T_cam2gripper, and verifies stationary-board consistency in base frame
    against the 2-3 mm accuracy gate.

Every name that used to live in this module is re-exported below, so existing
``from calibration.arm_hand_eye_web import ...`` callers and the unit tests keep
working unchanged.
"""
from __future__ import annotations

# NOTE: os/secrets/math/threading/time/datetime/cv2/np are deliberately imported
# even though this thin shell does not use them: they were part of the module's
# historical public surface and external callers may import them from here.
import argparse
import json
import math
import os
import secrets
import sys
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# --- re-exported public surface (zero-break import compatibility) -----------
from calibration.arm_hand_eye_tool import (  # noqa: E402,F401
    DEFAULT_CIRCLE_PITCH_MM,
    DEFAULT_EYE_IN_HAND,
    DEFAULT_GRIPPER_CLOSE_PWM,
    DEFAULT_GRIPPER_OPEN_PWM,
    DEFAULT_INTRINSICS,
    DEFAULT_SQUARE_MM,
    DEFAULT_TIP_Z_OFFSET_MM,
    EyeInHandKinematics,
    _default_frame_fetcher,
    _invert_se3,
    _rot_angle_deg,
    _rot_to_euler_xyz_deg,
    default_gripper_calibration,
    detect_charuco_pose,
    detect_circle_grid_pose,
    load_eye_in_hand_calibration,
    load_intrinsics_640,
    solve_hand_eye_tsai,
    validate_gripper_calibration,
)
from calibration.arm_serial_session import (  # noqa: E402,F401
    ALLOWED_MOTION_CHANNELS,
    ARMED_REPLY,
    ARM_FRAME,
    DIAG_FRAME,
    DIAG_END,
    DISABLED_CHANNEL,
    DemoSerialWire,
    EXPECTED_STM32_PORT,
    GRIPPER_CHANNEL,
    KEEPALIVE_INTERVAL_S,
    LOCKED_REPLY,
    LIVE_AXIS_CHANNELS,
    PWM_ABS_MAX,
    PWM_ABS_MIN,
    SERVO_FRAME_TICK_S,
    STATUS_FRAME,
    STOP_FRAME,
    SerialSession,
    ZERO_WHEEL_FRAME,
    assert_motion_channel,
    expect_reply,
    format_servo_frame,
    read_reply,
    real_hardware_opener,
)
from calibration.arm_station_controller import (  # noqa: E402,F401
    GRASP_SOLVERS,
    GRASP_STEP_MAX_DURATION_MS,
    GRASP_STEP_MIN_DURATION_MS,
    GRASP_STEP_ORDER,
    GRASP_STEP_STAGES,
    JOINT_LABELS,
    JOINT_ORDER,
    LINK_MM,
    ArmHandEyeController,
    _refine_eye_in_hand_stationary_board,
    _rx,
    _ry,
    _rz,
    _tz,
    angles_deg_to_pwms,
    default_servo_config,
    forward_kinematics_mm,
    pwms_to_angles_deg,
)
from calibration.arm_station_ui import EXTRA_CSS, SHARED_CSS, render_page  # noqa: E402,F401
from visual_servo_nav.cube_yaw_estimator import (  # noqa: E402,F401
    ALIGN_POSE_PWMS,
    SEARCH_POSE_PWMS,
    analyze_cube_scene,
)
from visual_servo_nav.hand_eye_bridge import (  # noqa: E402,F401
    HandEyeGraspBridge,
    Onnx4DofPolicySolver,
    OnnxPolicyError,
    resolve_onnx_policy_path,
)


def make_server(ctrl: ArmHandEyeController, *, host='127.0.0.1', port=8095):
    if host != '127.0.0.1':
        raise ValueError('supervised arm calibration server must bind 127.0.0.1 only')

    class BoundedThreadingHTTPServer(ThreadingHTTPServer):
        request_queue_size = 64
        allow_reuse_address = True

    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.0'
        timeout = 15.0

        def log_message(self, *args):
            return

        def _send(self, code, data, kind='application/json'):
            raw = data if isinstance(data, (bytes, bytearray)) else json.dumps(
                data, ensure_ascii=False, allow_nan=False).encode('utf-8')
            self.close_connection = True
            self.send_response(code)
            self.send_header('Content-Type', kind + '; charset=utf-8')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Connection', 'close')
            self.send_header('Content-Length', str(len(raw)))
            self.send_header('X-Frame-Options', 'DENY')
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            path = urlparse(self.path).path
            if path in ('/', '/index.html'):
                return self._send(200, render_page().encode('utf-8'), 'text/html')
            if path == '/healthz':
                # Exact supervised-station contract used by field acceptance:
                # {"ok": true, "hardware_mode": <bool>, "unlocked": <bool>}
                return self._send(200, {'ok': True, 'hardware_mode': ctrl.hardware,
                                        'unlocked': ctrl.unlocked})
            if path == '/api/state':
                return self._send(200, ctrl.state())
            if path == '/api/preview':
                jpg = ctrl.preview_jpeg()
                if not jpg:
                    return self._send(404, {'error': 'no_preview'})
                return self._send(200, jpg, 'image/jpeg')
            if path == '/api/cube-pose-preview':
                jpg = ctrl.cube_preview_jpeg()
                if not jpg:
                    return self._send(404, {'error': 'no_cube_preview'})
                return self._send(200, jpg, 'image/jpeg')
            return self._send(404, {'error': 'not found'})

        def do_POST(self):
            path = urlparse(self.path).path
            length = int(self.headers.get('Content-Length', '0') or 0)
            if length < 0 or length > 32768:
                return self._send(400, {'error': 'invalid body size'})
            try:
                body = json.loads(self.rfile.read(length) or b'{}')
                if not isinstance(body, dict):
                    raise ValueError('JSON object required')
            except Exception as exc:  # noqa: BLE001
                return self._send(400, {'error': f'bad json: {exc}'})
            try:
                if path == '/api/estop':
                    return self._send(200, ctrl.estop())
                if path == '/api/diag':
                    return self._send(200, ctrl.read_diag())
                if path == '/api/unlock':
                    return self._send(200, ctrl.unlock(onsite_confirmed=body.get('onsite_confirmed')))
                if path == '/api/servo-cfg':
                    return self._send(200, ctrl.update_servo_cfg(
                        body.get('channels'), verified_by_operator=body.get('verified_by_operator')))
                if path == '/api/fk':
                    ang = body.get('angles_deg') or {}
                    a5 = [float(ang.get(j, 0.0)) for j in JOINT_ORDER[:5]]
                    T = forward_kinematics_mm(a5)
                    return self._send(200, {
                        'xyz_mm': [round(float(v), 2) for v in T[:3, 3]],
                        'rpy_deg': _rot_to_euler_xyz_deg(T[:3, :3]),
                    })
                if path == '/api/move-pwm':
                    return self._send(200, ctrl.move_servos_pwm(
                        body.get('targets'),
                        duration_ms=body.get('duration_ms', 700),
                        unlock_token=body.get('unlock_token'),
                    ))
                if path == '/api/move-angles':
                    return self._send(200, ctrl.move_angles_deg(
                        body.get('angles_deg') or {},
                        duration_ms=body.get('duration_ms', 1000),
                        unlock_token=body.get('unlock_token'),
                    ))
                if path == '/api/detect':
                    return self._send(200, ctrl.detect_board(
                        board_type=body.get('board_type'),
                        pitch_mm=body.get('pitch_mm'),
                        square_mm=body.get('square_mm'),
                    ))
                if path == '/api/record':
                    return self._send(200, ctrl.record_sample(
                        note=body.get('note', ''),
                        redetect=bool(body.get('redetect', True)),
                    ))
                if path == '/api/delete':
                    return self._send(200, ctrl.delete_sample(body.get('id')))
                if path == '/api/solve':
                    return self._send(200, ctrl.solve_eye_in_hand())
                if path == '/api/pixel-to-base':
                    return self._send(200, ctrl.pixel_to_base_preview(
                        body.get('u_px'),
                        body.get('v_px'),
                        plane_z_mm=body.get('plane_z_mm'),
                        click_z_offset_mm=body.get('click_z_offset_mm'),
                        grasp_z_mm=body.get('grasp_z_mm'),
                        grasp_z_offset_mm=body.get('grasp_z_offset_mm'),
                        preferred_pitch_deg=body.get('preferred_pitch_deg'),
                        image_size=tuple(body.get('image_size') or (640, 480)),
                        clearance_mm=body.get('clearance_mm'),
                        compare_solvers=bool(body.get('compare_solvers', False)),
                    ))
                if path == '/api/grasp-plan':
                    return self._send(200, ctrl.plan_step_grasp(
                        body.get('u_px'),
                        body.get('v_px'),
                        solver=body.get('solver', 'analytic_ik'),
                        image_size=tuple(body.get('image_size') or (640, 480)),
                        plane_z_mm=body.get('plane_z_mm'),
                        click_z_offset_mm=body.get('click_z_offset_mm'),
                        grasp_z_mm=body.get('grasp_z_mm'),
                        grasp_z_offset_mm=body.get('grasp_z_offset_mm'),
                        preferred_pitch_deg=body.get('preferred_pitch_deg'),
                        allow_fallback=bool(body.get('allow_fallback', False)),
                    ))
                if path == '/api/grasp-step':
                    return self._send(200, ctrl.grasp_step(
                        body.get('u_px'),
                        body.get('v_px'),
                        stage=body.get('stage'),
                        duration_ms=body.get('duration_ms', 1000),
                        unlock_token=body.get('unlock_token'),
                        det_frame_id=body.get('det_frame_id'),
                        solver=body.get('solver', 'analytic_ik'),
                        image_size=tuple(body.get('image_size') or (640, 480)),
                        plane_z_mm=body.get('plane_z_mm'),
                        click_z_offset_mm=body.get('click_z_offset_mm'),
                        grasp_z_mm=body.get('grasp_z_mm'),
                        grasp_z_offset_mm=body.get('grasp_z_offset_mm'),
                        preferred_pitch_deg=body.get('preferred_pitch_deg'),
                        allow_fallback=bool(body.get('allow_fallback', False)),
                    ))
                if path == '/api/hover-above-click':
                    return self._send(200, ctrl.hover_above_clicked_point(
                        body.get('u_px'),
                        body.get('v_px'),
                        clearance_mm=body.get('clearance_mm', 50.0),
                        duration_ms=body.get('duration_ms', 1200),
                        unlock_token=body.get('unlock_token'),
                        det_frame_id=body.get('det_frame_id'),
                        image_size=tuple(body.get('image_size') or (640, 480)),
                        plane_z_mm=body.get('plane_z_mm'),
                        click_z_offset_mm=body.get('click_z_offset_mm'),
                        preferred_pitch_deg=body.get('preferred_pitch_deg'),
                    ))
                if path == '/api/cube-pose':
                    return self._send(200, ctrl.cube_pose_preview(
                        color=body.get('color', 'any'),
                        model=body.get('model', 'grasp320'),
                        allow_hsv_fallback=bool(body.get('allow_hsv_fallback', False)),
                        click_z_offset_mm=body.get('click_z_offset_mm'),
                        orbit_trigger_deg=body.get('orbit_trigger_deg', 20.0),
                        target_grasp_x_mm=body.get('target_grasp_x_mm', 170.0),
                    ))
                if path == '/api/gripper-cfg':
                    return self._send(200, ctrl.update_gripper_cfg(body))
                if path == '/api/reset':
                    return self._send(200, ctrl.reset_session())
            except PermissionError as exc:
                ctrl._log_cmd(f'ERR 403 {path}: {exc}')
                return self._send(403, {'error': str(exc)})
            except ValueError as exc:
                ctrl._log_cmd(f'ERR 400 {path}: {exc}')
                return self._send(400, {'error': str(exc)})
            except RuntimeError as exc:
                ctrl._log_cmd(f'ERR 503 {path}: {exc}')
                return self._send(503, {'error': str(exc)})
            return self._send(404, {'error': 'not found'})

    srv = BoundedThreadingHTTPServer((host, int(port)), Handler)
    srv.daemon_threads = True
    return srv


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8095)
    parser.add_argument('--hardware', action='store_true',
                        help='Use real STM32 serial port (still starts LOCKED until unlocked in UI)')
    parser.add_argument('--serial-port', default=EXPECTED_STM32_PORT)
    parser.add_argument('--camera-base', default='http://127.0.0.1:8092')
    parser.add_argument('--storage', default='/home/zh3/c26_deploy/test-hub/hand_eye_arm')
    args = parser.parse_args(argv)

    opener = real_hardware_opener(args.serial_port) if args.hardware else (lambda: DemoSerialWire())
    ctrl = ArmHandEyeController(
        storage_root=args.storage,
        wire_opener=opener,
        hardware=args.hardware,
        camera_base=args.camera_base,
    )
    srv = make_server(ctrl, host=args.host, port=args.port)
    print(json.dumps({'url': f'http://{args.host}:{srv.server_port}/',
                      'hardware_mode': args.hardware, 'unlocked': False}), flush=True)
    try:
        srv.serve_forever(poll_interval=0.05)
    except KeyboardInterrupt:
        pass
    finally:
        ctrl.estop()
        srv.server_close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
