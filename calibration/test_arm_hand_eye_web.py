"""Unit tests for supervised 5-axis arm commissioning + Eye-in-Hand HC070-3.75 calibration."""
import http.client
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from calibration import arm_hand_eye_web as mod
from calibration.arm_hand_eye_tool import _euler_xyz_deg_to_rot, _invert_se3

REPO_ROOT = Path(__file__).resolve().parents[1]

# Verified real-arm "camera looking down at the desk" pose (servo PWMs from the
# accepted Eye-in-Hand session). Used to exercise click -> hover planning.
LOOK_POSE_PWMS = {'0': 1559, '1': 1189, '2': 1870, '3': 922}
# A far-forward pose whose visible desk points are outside the 4-axis reach.
FAR_POSE_PWMS = {'0': 1500, '1': 1300, '2': 1800, '3': 1000}


def test_fk_matches_five_dof_arm_exact_positions():
    # Straight up: [0, 0, 100+105+88+155 = 448] mm
    T0 = mod.forward_kinematics_mm([0, 0, 0, 0, 0])
    assert np.allclose(T0[:3, 3], [0.0, 0.0, 448.0], atol=1e-9)

    # Shoulder +90 deg -> full arm horizontal along +X (radius=348, z=100)
    T1 = mod.forward_kinematics_mm([0, 90, 0, 0, 0])
    assert np.allclose(T1[:3, 3], [348.0, 0.0, 100.0], atol=1e-9)

    # Base yaw +90 deg, shoulder +90 deg -> along +Y (left)
    T2 = mod.forward_kinematics_mm([90, 90, 0, 0, 0])
    assert np.allclose(T2[:3, 3], [0.0, 348.0, 100.0], atol=1e-9)


def test_atomic_arm_move_lock_and_soft_limits_and_estop(tmp_path):
    wires = []

    def opener():
        w = mod.DemoSerialWire()
        wires.append(w)
        return w

    ctrl = mod.ArmHandEyeController(storage_root=tmp_path / 'arm', wire_opener=opener,
                                    hardware=False, sleep_fn=lambda s: None)
    # Starts locked -> refuses move
    with pytest.raises(PermissionError):
        ctrl.move_servos_pwm({0: 1520}, unlock_token='bad')

    # Requires onsite safety acknowledgement
    with pytest.raises(ValueError):
        ctrl.unlock(onsite_confirmed=False)

    tok = ctrl.unlock(onsite_confirmed=True)['unlock_token']

    # Exceeding soft limit [900, 2100] refused without sending any servo frame
    with pytest.raises(ValueError):
        ctrl.move_servos_pwm({0: 2300}, unlock_token=tok)
    assert len(wires) == 1  # single persistent session opened on unlock

    # Multiple consecutive moves reuse the SAME persistent wire with NO $DST! between moves!
    res1 = ctrl.move_servos_pwm({0: 1550, 1: 1450}, duration_ms=600, unlock_token=tok)
    assert res1['command'] == '#000P1550T0600! #001P1450T0600!'
    res2 = ctrl.move_servos_pwm({0: 1600, 2: 1400}, duration_ms=600, unlock_token=tok)
    assert res2['command'] == '#000P1600T0600! #002P1400T0600!'
    assert len(wires) == 1  # never reopened/reset STM32 between consecutive moves
    assert b'$DST!' not in wires[0].frames  # no #255PDST! interrupting consecutive moves
    assert all(
        (b'$Car:' not in f) or (f == b'$Car:0.000000,0.000000,0.000000,0.000000!')
        for f in wires[0].frames
    )

    # Estop locks immediately and sends $DST!
    st = ctrl.estop()
    assert st['unlocked'] is False
    assert b'$DST!' in wires[0].frames
    with pytest.raises(PermissionError):
        ctrl.move_servos_pwm({0: 1500}, unlock_token=tok)


def test_move_angles_sends_only_changed_joints(tmp_path):
    wires = []

    def opener():
        w = mod.DemoSerialWire()
        wires.append(w)
        return w

    ctrl = mod.ArmHandEyeController(storage_root=tmp_path / 'changed', wire_opener=opener,
                                    hardware=False, sleep_fn=lambda s: None)
    assert ctrl.idle_timeout_s >= 600.0
    tok = ctrl.unlock(onsite_confirmed=True)['unlock_token']

    # Only wrist_pitch changed from 0 -> 18 deg; other joints stay at 0 deg (1500)
    res = ctrl.move_angles_deg(
        {'base_yaw': 0, 'shoulder_pitch': 0, 'elbow_pitch': 0, 'wrist_pitch': 18},
        duration_ms=800,
        unlock_token=tok,
    )
    assert list(res['moved'].keys()) == [3]
    assert res['command'].startswith('#003P')
    assert '#000P' not in res['command']
    assert '#001P' not in res['command']
    ctrl.estop()


def test_default_servo_config_uses_verified_270deg_scale_and_disables_broken_id4():
    """Safe default fallback: verified 7.407 us/deg truth, ID 4 structurally off."""
    cfg = mod.default_servo_config()
    channels = cfg['channels']
    assert set(channels) == {str(i) for i in range(6)}
    for ch_s in ('0', '1', '2', '3', '5'):
        assert channels[ch_s]['enabled'] is True
        assert channels[ch_s]['us_per_deg'] == pytest.approx(7.407)
    # ID 4 (wrist_roll) hardware is broken: the fallback config can never arm it.
    assert channels['4']['joint'] == 'wrist_roll'
    assert channels['4']['enabled'] is False
    assert channels['4']['us_per_deg'] == pytest.approx(7.407)
    # The old unverified 180 deg scale (11.111 us/deg) must be gone everywhere.
    assert all(spec['us_per_deg'] != pytest.approx(11.111) for spec in channels.values())


def test_calibration_modules_import_independently_without_circular_dependency():
    """Fresh-process imports in both orders: web -> hub and hub -> web never cycle."""
    for code in (
        'import calibration.arm_hand_eye_web',
        'import c26_test_hub.hand_eye',
        'import c26_test_hub.hand_eye; import calibration.arm_hand_eye_web',
        'import calibration.arm_hand_eye_web; import c26_test_hub.hand_eye',
        'import calibration.arm_station_ui; calibration.arm_station_ui.render_page()',
    ):
        proc = subprocess.run(
            [sys.executable, '-B', '-c', code],
            cwd=str(REPO_ROOT), capture_output=True, text=True,
        )
        assert proc.returncode == 0, (code, proc.stderr[-2000:])


def test_serial_session_heartbeat_is_20hz_and_servo_tick_is_at_least_100ms(tmp_path):
    """The persistent session owns the watchdog heartbeat and STM32 frame pacing."""
    assert mod.KEEPALIVE_INTERVAL_S == pytest.approx(0.05)  # 20 Hz zero-wheel
    assert mod.SERVO_FRAME_TICK_S >= 0.10                   # 4-slot UART queue
    wires = []

    def opener():
        w = mod.DemoSerialWire()
        wires.append(w)
        return w

    ctrl = mod.ArmHandEyeController(storage_root=tmp_path / 'hb', wire_opener=opener,
                                    hardware=False, sleep_fn=lambda s: None)
    ctrl.unlock(onsite_confirmed=True)
    deadline = time.time() + 2.0
    while time.time() < deadline:
        if sum(1 for f in wires[0].frames if f == mod.ZERO_WHEEL_FRAME) >= 3:
            break
        time.sleep(0.02)
    assert sum(1 for f in wires[0].frames if f == mod.ZERO_WHEEL_FRAME) >= 3
    ctrl.estop()


def test_enabling_id4_in_servo_cfg_still_cannot_reach_the_wire(tmp_path):
    """ID 4 refusal is structural in the transport, not just a disabled-flag check."""
    wires = []

    def opener():
        w = mod.DemoSerialWire()
        wires.append(w)
        return w

    ctrl = mod.ArmHandEyeController(storage_root=tmp_path / 'id4', wire_opener=opener,
                                    hardware=False, sleep_fn=lambda s: None)
    ctrl.update_servo_cfg({'4': {'enabled': True, 'current_pwm': 1500}})
    tok = ctrl.unlock(onsite_confirmed=True)['unlock_token']
    with pytest.raises(RuntimeError, match='ID 4'):
        ctrl.move_servos_pwm({4: 1550}, unlock_token=tok)
    all_frames = b''.join(wires[0].frames)
    assert b'#004P' not in all_frames
    ctrl.estop()


def test_disabled_channel_skipped_and_4dof_tsai_lenz_solves(tmp_path):
    ctrl = mod.ArmHandEyeController(storage_root=tmp_path / 'dis4', hardware=False,
                                    sleep_fn=lambda s: None)
    # Disable ID 4 (wrist_roll)
    ctrl.update_servo_cfg({'4': {'enabled': False, 'current_pwm': 1500}})
    tok = ctrl.unlock(onsite_confirmed=True)['unlock_token']

    with pytest.raises(ValueError, match='已禁用'):
        ctrl.move_servos_pwm({4: 1550}, unlock_token=tok)

    # Multi-joint move silently skips disabled ID 4
    res = ctrl.move_angles_deg(
        {'base_yaw': 10, 'shoulder_pitch': 0, 'elbow_pitch': 0, 'wrist_pitch': 0, 'wrist_roll': 30},
        duration_ms=600,
        unlock_token=tok,
    )
    assert list(res['moved'].keys()) == [0]
    assert '#004P' not in res['command']
    ctrl.estop()

    # 4-DOF poses (wrist_roll fixed at 0) still solve Eye-in-Hand within 0.5 mm
    T_board2base = np.eye(4, dtype=np.float64)
    T_board2base[:3, :3] = _euler_xyz_deg_to_rot(180.0, 0.0, 10.0)
    T_board2base[:3, 3] = [260.0, 15.0, 0.0]
    X_true = np.eye(4, dtype=np.float64)
    X_true[:3, :3] = _euler_xyz_deg_to_rot(5.0, -12.0, 8.0)
    X_true[:3, 3] = [28.0, -14.0, 42.0]
    for i, a5 in enumerate([
        [0, 30, 50, 40, 0], [20, 25, 55, 35, 0], [-20, 35, 45, 45, 0],
        [12, 42, 32, 52, 0], [-15, 20, 62, 28, 0], [28, 30, 45, 55, 0],
        [-28, 28, 52, 38, 0], [8, 38, 40, 48, 0],
    ], start=1):
        G = mod.forward_kinematics_mm(a5)
        C = _invert_se3(G @ X_true) @ T_board2base
        ctrl.samples.append({
            'id': i, 'frame_id': i, 'board_type': 'circles_7x7', 'corners': 49, 'rms_px': 0.25,
            'cam_tvec_mm': C[:3, 3].tolist(), 'T_board2cam': C.tolist(),
            'angles_deg': dict(zip(mod.JOINT_ORDER[:5], a5)),
            'gripper_xyz_mm': G[:3, 3].tolist(), 'gripper_rpy_deg': [0, 0, 0],
            'T_gripper2base': G.tolist(),
        })
    solved = ctrl.solve_eye_in_hand()
    assert solved['stationary_board_gate']['passed'] is True
    assert solved['stationary_board_gate']['max_err_mm'] < 0.5


def test_eye_in_hand_tsai_lenz_and_stationary_board_2mm_gate(tmp_path):
    ctrl = mod.ArmHandEyeController(storage_root=tmp_path / 'eih', hardware=False,
                                    sleep_fn=lambda s: None)
    # True stationary board in base frame + true wrist camera extrinsic X = T_cam2gripper
    T_board2base = np.eye(4, dtype=np.float64)
    T_board2base[:3, :3] = _euler_xyz_deg_to_rot(180.0, 0.0, 10.0)
    T_board2base[:3, 3] = [260.0, 15.0, 0.0]

    X_true = np.eye(4, dtype=np.float64)
    X_true[:3, :3] = _euler_xyz_deg_to_rot(5.0, -12.0, 8.0)
    X_true[:3, 3] = [28.0, -14.0, 42.0]

    # 8 diverse 5-axis joint poses (including roll, pitch, yaw changes)
    pose_list = [
        [0, 30, 50, 40, 0],
        [15, 25, 55, 35, 25],
        [-15, 35, 45, 45, -25],
        [10, 40, 35, 50, 15],
        [-10, 20, 60, 30, -30],
        [20, 30, 45, 55, 35],
        [-20, 28, 52, 38, -15],
        [5, 38, 40, 48, 40],
    ]
    for i, a5 in enumerate(pose_list, start=1):
        G = mod.forward_kinematics_mm(a5)
        # Synthetic exact T_board2cam = inv(G @ X_true) @ T_board2base
        C = _invert_se3(G @ X_true) @ T_board2base
        ctrl.samples.append({
            'id': i, 'frame_id': i, 'board_type': 'circles_7x7', 'corners': 49, 'rms_px': 0.25,
            'cam_tvec_mm': C[:3, 3].tolist(), 'T_board2cam': C.tolist(),
            'angles_deg': dict(zip(mod.JOINT_ORDER[:5], a5)),
            'gripper_xyz_mm': G[:3, 3].tolist(), 'gripper_rpy_deg': [0, 0, 0],
            'T_gripper2base': G.tolist(),
        })

    solved = ctrl.solve_eye_in_hand()
    X_est = np.asarray(solved['T_cam2gripper_mm'], dtype=np.float64)
    assert np.allclose(X_est[:3, 3], X_true[:3, 3], atol=0.5)
    assert solved['stationary_board_gate']['passed'] is True
    assert solved['stationary_board_gate']['max_err_mm'] < 0.5
    assert np.allclose(solved['stationary_board_gate']['mean_board_base_mm'],
                       T_board2base[:3, 3], atol=0.5)


# ---------------------------------------------------------------------------
# Module A: supervised +50 mm hover waypoint, fresh-frame guard, gripper calib
# ---------------------------------------------------------------------------
def _ctrl_with_pose(tmp_path, name, pose_pwms):
    wires = []

    def opener():
        w = mod.DemoSerialWire()
        wires.append(w)
        return w

    ctrl = mod.ArmHandEyeController(storage_root=tmp_path / name, wire_opener=opener,
                                    hardware=False, sleep_fn=lambda s: None)
    ctrl.update_servo_cfg({k: {'current_pwm': v} for k, v in pose_pwms.items()})
    return ctrl, wires


def _set_fresh_detection(ctrl, frame_id=42):
    ctrl._last_det = {'detected': True, 'board_type': 'circles_7x7', 'corners': 49,
                      'rms_px': 0.25, 'frame_id': frame_id,
                      'tvec_mm': [0.0, 0.0, 300.0]}


def test_pixel_to_base_preview_reports_hover_target_at_plus_clearance(tmp_path):
    ctrl, _ = _ctrl_with_pose(tmp_path, 'preview', LOOK_POSE_PWMS)
    plain = ctrl.pixel_to_base_preview(320, 240, image_size=(640, 480))
    plan = ctrl.pixel_to_base_preview(320, 240, image_size=(640, 480), clearance_mm=50.0)
    assert plan['motion_enabled'] is False
    assert plan['hover_target_xyz_mm'][:2] == plain['projection']['base_xyz_mm'][:2]
    assert plan['hover_target_xyz_mm'][2] == pytest.approx(
        plain['projection']['base_xyz_mm'][2] + 50.0, abs=1e-6)
    assert plan['hover_ik']['reachable'] is True
    # Click-plane default is the verified desk height; never invented per-click.
    assert plain['projection']['plane_z_mm'] == pytest.approx(ctrl.state()['desk_z_mm'], abs=1e-6)
    assert 'hover_target_xyz_mm' not in plain


def test_hover_requires_unlock_min_clearance_duration_and_fresh_frame(tmp_path):
    ctrl, wires = _ctrl_with_pose(tmp_path, 'hover', LOOK_POSE_PWMS)
    _set_fresh_detection(ctrl)
    kwargs = dict(u_px=320, v_px=240, clearance_mm=50.0, duration_ms=1200, det_frame_id=42)

    # Locked -> permission error (no frame, no serial write, no move)
    with pytest.raises(PermissionError):
        ctrl.hover_above_clicked_point(unlock_token=None, **kwargs)
    assert wires == []

    tok = ctrl.unlock(onsite_confirmed=True)['unlock_token']
    # Safety margin below 30 mm is refused
    with pytest.raises(ValueError, match='30'):
        ctrl.hover_above_clicked_point(unlock_token=tok, **dict(kwargs, clearance_mm=20.0))
    # Single hover move must take at least 1000 ms
    with pytest.raises(ValueError, match='1000'):
        ctrl.hover_above_clicked_point(unlock_token=tok, **dict(kwargs, duration_ms=600))
    # Stale / missing preview frame id is refused (kills the old-frame click hazard)
    with pytest.raises(ValueError, match='frame_id|画面'):
        ctrl.hover_above_clicked_point(unlock_token=tok, **dict(kwargs, det_frame_id=41))
    with pytest.raises(ValueError, match='frame_id|画面'):
        ctrl.hover_above_clicked_point(unlock_token=tok, **dict(kwargs, det_frame_id=None))

    res = ctrl.hover_above_clicked_point(unlock_token=tok, **kwargs)
    proj = res['hover']['projection']['base_xyz_mm']
    assert res['hover']['hover_target_xyz_mm'][2] == pytest.approx(proj[2] + 50.0, abs=1e-6)
    assert res['hover']['clearance_mm'] == 50.0
    # Only the four live axes move; broken wrist-roll ID 4 is never in the frame
    assert set(res['moved']) <= {0, 1, 2, 3}
    assert 4 not in res['moved'] and 5 not in res['moved']
    assert '#004P' not in res['command']
    assert 'T1200' in res['command']
    assert all(900 <= int(pwm) <= 2100 for pwm in res['moved'].values())
    all_frames = b''.join(wires[0].frames)
    assert b'#004P' not in all_frames
    assert res['state']['unlocked'] is True
    ctrl.estop()


def test_hover_unreachable_target_fails_closed_without_serial_move(tmp_path):
    ctrl, wires = _ctrl_with_pose(tmp_path, 'unreach', FAR_POSE_PWMS)
    _set_fresh_detection(ctrl, frame_id=7)
    tok = ctrl.unlock(onsite_confirmed=True)['unlock_token']
    with pytest.raises(ValueError, match='可达|reach'):
        ctrl.hover_above_clicked_point(320, 240, clearance_mm=50.0, duration_ms=1200,
                                       unlock_token=tok, det_frame_id=7)
    assert len(wires) == 1
    assert not any(b'#000P' in f or b'#001P' in f or b'#002P' in f or b'#003P' in f
                   for f in wires[0].frames)
    ctrl.estop()


def test_hover_aborts_immediately_on_estop(tmp_path):
    ctrl, wires = _ctrl_with_pose(tmp_path, 'abort', LOOK_POSE_PWMS)
    _set_fresh_detection(ctrl, frame_id=9)
    tok = ctrl.unlock(onsite_confirmed=True)['unlock_token']
    fired = {'n': 0}

    def sleeper(_seconds):
        if fired['n'] == 0:
            fired['n'] = 1
            ctrl.estop()  # Esc emergency stop while the hover move settles

    ctrl._sleep = sleeper
    with pytest.raises(ValueError, match='急停'):
        ctrl.hover_above_clicked_point(320, 240, clearance_mm=50.0, duration_ms=1500,
                                       unlock_token=tok, det_frame_id=9)
    assert ctrl.state()['unlocked'] is False
    assert b'$DST!' in wires[0].frames


def test_gripper_calibration_persists_to_servo_calibration_json(tmp_path):
    ctrl, _ = _ctrl_with_pose(tmp_path, 'grip', LOOK_POSE_PWMS)
    defaults = ctrl.state()['gripper_cfg']
    assert defaults['open_pwm'] == mod.DEFAULT_GRIPPER_OPEN_PWM
    assert defaults['close_pwm'] == mod.DEFAULT_GRIPPER_CLOSE_PWM
    assert defaults['tip_z_offset_mm'] == mod.DEFAULT_TIP_Z_OFFSET_MM

    st = ctrl.update_gripper_cfg({'open_pwm': 1300, 'close_pwm': 1700, 'tip_z_offset_mm': 11.5})
    assert st['gripper_cfg']['open_pwm'] == 1300
    assert st['gripper_cfg']['tip_z_offset_mm'] == 11.5
    saved = json.loads((tmp_path / 'grip' / 'servo_calibration.json').read_text(encoding='utf-8'))
    assert saved['gripper']['open_pwm'] == 1300
    assert saved['gripper']['close_pwm'] == 1700
    assert saved['gripper']['tip_z_offset_mm'] == 11.5
    # Servo channel config is untouched (gripper params live beside it, not inside)
    assert saved['channels']['5']['joint'] == 'gripper'
    assert 'open_pwm' not in saved['channels']['5']

    reloaded = mod.ArmHandEyeController(storage_root=tmp_path / 'grip', hardware=False,
                                        sleep_fn=lambda s: None)
    assert reloaded.state()['gripper_cfg']['open_pwm'] == 1300

    for bad, match in (
        ({'open_pwm': 850, 'close_pwm': 1700}, 'open_pwm'),
        ({'open_pwm': 1300, 'close_pwm': 2300}, 'close_pwm'),
        ({'open_pwm': 1500, 'close_pwm': 1500}, 'differ'),
        ({'tip_z_offset_mm': 400.0}, 'tip_z_offset_mm'),
    ):
        with pytest.raises(ValueError, match=match):
            ctrl.update_gripper_cfg(bad)


def test_render_page_wires_single_move_auto_refresh_and_hover_button():
    page = mod.render_page()
    assert 'id="btn-hover"' in page
    assert 'id="hover-clearance"' in page
    clearance_input = re.search(r'<input[^>]*id="hover-clearance"[^>]*>', page)
    assert clearance_input is not None and 'min="30"' in clearance_input.group(0)
    assert '/api/hover-above-click' in page
    assert 'previewStale' in page
    assert '单动后自动刷新预览' in page
    # Every slider 单动 handler must refresh the live frame before the next click.
    i = page.index("data-move-one")
    seg = page[i:i + 1200]
    assert 'await runDetect()' in seg
    # Hover button is only enabled after a fresh click and demands the onsite checkbox.
    hover_handler = page[page.index('btnHover.onclick'):]
    assert 'chk-onsite' in hover_handler[:1600]
    assert 'det_frame_id' in hover_handler[:1600]
    # No f-string brace leftovers inside the rendered JS (CSS legitimately nests braces)
    script = page[page.index('<script>') + len('<script>'):page.index('</script>')]
    assert '{{' not in script and '}}' not in script


def test_http_healthz_hover_and_gripper_routes(tmp_path):
    wires = []

    def opener():
        w = mod.DemoSerialWire()
        wires.append(w)
        return w

    ctrl = mod.ArmHandEyeController(storage_root=tmp_path / 'http', wire_opener=opener,
                                    hardware=False, sleep_fn=lambda s: None)
    srv = mod.make_server(ctrl, port=0)
    thread = threading.Thread(target=srv.serve_forever, kwargs={'poll_interval': 0.02},
                              daemon=True)
    thread.start()

    def request(method, path, payload=None):
        conn = http.client.HTTPConnection('127.0.0.1', srv.server_port, timeout=8)
        try:
            body = None if payload is None else json.dumps(payload)
            headers = {} if payload is None else {'Content-Type': 'application/json'}
            conn.request(method, path, body, headers)
            resp = conn.getresponse()
            raw = resp.read()
            return resp.status, (json.loads(raw) if raw else None)
        finally:
            conn.close()

    try:
        status, health = request('GET', '/healthz')
        assert status == 200
        # Exact acceptance contract: {"ok": true, "hardware_mode": ..., "unlocked": ...}
        assert set(health) == {'ok', 'hardware_mode', 'unlocked'}
        assert health['ok'] is True
        assert health['hardware_mode'] is False
        assert health['unlocked'] is False

        status, body = request('POST', '/api/hover-above-click', {
            'u_px': 320, 'v_px': 240, 'clearance_mm': 50, 'duration_ms': 1200,
            'det_frame_id': 1})
        assert status == 403 and '解锁' in body['error']

        status, body = request('POST', '/api/gripper-cfg', {
            'open_pwm': 1300, 'close_pwm': 1700, 'tip_z_offset_mm': 11.5})
        assert status == 200
        assert body['gripper_cfg']['open_pwm'] == 1300
        assert body['gripper_cfg']['tip_z_offset_mm'] == 11.5
    finally:
        srv.shutdown()
        srv.server_close()
        ctrl.estop()


# ---------------------------------------------------------------------------
# Module 1 (8095): solver comparison preview + supervised step-grasp control
# ---------------------------------------------------------------------------
def _accepted_onnx_path():
    """Resolve the accepted ONNX artifact the same way the web station does."""
    try:
        from visual_servo_nav.hand_eye_bridge import resolve_onnx_policy_path
        return resolve_onnx_policy_path(None)
    except Exception:  # noqa: BLE001 - optional dependency in some environments
        return Path('D:/c26_isaac/.validation/visual-servo-nav-dsh-20261122/'
                    'arm-4dof-grasp-20261208/s2_ff_target_4dof.onnx')


ACCEPTED_ONNX = _accepted_onnx_path()
onnx_available = pytest.mark.skipif(not ACCEPTED_ONNX.is_file(),
                                    reason='accepted 4-DOF ONNX artifact not present')


def _set_click_detection(ctrl, frame_id=42):
    ctrl._last_det = {'detected': True, 'board_type': 'circles_7x7', 'corners': 49,
                      'rms_px': 0.25, 'frame_id': frame_id,
                      'tvec_mm': [0.0, 0.0, 300.0]}


def _plan_steps(ctrl, u_px=320, v_px=240, **kwargs):
    return ctrl.plan_step_grasp(u_px, v_px, **kwargs)


def test_solver_compare_preview_reports_both_solvers_without_motion(tmp_path):
    ctrl, wires = _ctrl_with_pose(tmp_path, 'cmp', LOOK_POSE_PWMS)
    _set_click_detection(ctrl)
    res = ctrl.pixel_to_base_preview(320, 240, clearance_mm=50.0, compare_solvers=True)
    assert res['motion_enabled'] is False
    assert res['solver_comparison']['analytic']['reachable'] is True
    # ONNX availability is reported honestly either way; never silently ignored.
    assert 'available' in res['solver_comparison']['onnx']
    assert wires == []  # read-only preview never opens the serial port
    if ACCEPTED_ONNX.is_file():
        assert res['solver_comparison']['onnx']['available'] is True
    # Without the flag no comparison work is done (keeps the click path cheap).
    plain = ctrl.pixel_to_base_preview(320, 240)
    assert 'solver_comparison' not in plain


def test_step_grasp_plan_returns_validated_single_steps(tmp_path):
    ctrl, wires = _ctrl_with_pose(tmp_path, 'steps', LOOK_POSE_PWMS)
    plan = _plan_steps(ctrl)
    assert plan['motion_enabled'] is False
    assert plan['solver'] in ('analytic_ik', 'onnx_4dof')
    assert plan['reachable'] is True
    stages = [s['stage'] for s in plan['steps']]
    assert stages == ['pre_grasp', 'descend', 'close_gripper', 'lift']
    for step in plan['steps']:
        assert 4 not in step['pwms']
        assert set(step['pwms']) <= {0, 1, 2, 3, 5}
        for ch, pwm in step['pwms'].items():
            assert 900 <= pwm <= 2100
    assert wires == []
    # The operator-visible stage list is explicit and ordered.
    assert plan['allowed_stages'] == ['pre_grasp', 'descend', 'close_gripper',
                                      'lift', 'open_gripper']


@pytest.mark.parametrize('bad_solver', ['magic', '', None])
def test_step_grasp_plan_rejects_unknown_solver(tmp_path, bad_solver):
    ctrl, _ = _ctrl_with_pose(tmp_path, f'bad{abs(hash(bad_solver)) % 1000}', LOOK_POSE_PWMS)
    if bad_solver is None:
        with pytest.raises(ValueError, match='solver'):
            ctrl.plan_step_grasp(320, 240, solver=bad_solver)
    else:
        with pytest.raises(ValueError, match='solver'):
            ctrl.plan_step_grasp(320, 240, solver=bad_solver)


def test_grasp_step_requires_unlock_fresh_frame_known_stage_and_duration(tmp_path):
    ctrl, wires = _ctrl_with_pose(tmp_path, 'guard', LOOK_POSE_PWMS)
    _set_click_detection(ctrl, frame_id=17)
    base = dict(u_px=320, v_px=240, stage='pre_grasp', duration_ms=1000,
                det_frame_id=17)

    with pytest.raises(PermissionError):
        ctrl.grasp_step(unlock_token=None, **base)
    assert wires == []

    tok = ctrl.unlock(onsite_confirmed=True)['unlock_token']
    with pytest.raises(ValueError, match='stage'):
        ctrl.grasp_step(unlock_token=tok, **dict(base, stage='blind_grab_all'))
    with pytest.raises(ValueError, match='900'):
        ctrl.grasp_step(unlock_token=tok, **dict(base, duration_ms=300))
    with pytest.raises(ValueError, match='frame_id|画面'):
        ctrl.grasp_step(unlock_token=tok, **dict(base, det_frame_id=16))
    with pytest.raises(ValueError, match='frame_id|画面'):
        ctrl.grasp_step(unlock_token=tok, **dict(base, det_frame_id=None))
    # A step request never sends a blind consecutive sequence: only after these
    # guards does a single validated move happen.
    res = ctrl.grasp_step(unlock_token=tok, **base)
    assert res['stage'] == 'pre_grasp'
    assert res['motion_enabled'] is True
    assert set(res['moved']) <= {0, 1, 2, 3, 5}
    assert 4 not in res['moved']
    assert '#004P' not in res['command']
    assert all(900 <= int(pwm) <= 2100 for pwm in res['moved'].values())
    assert res['step_count'] == 1
    ctrl.estop()


def test_grasp_step_descend_requires_prior_reachable_pre_grasp(tmp_path):
    ctrl, wires = _ctrl_with_pose(tmp_path, 'seq', LOOK_POSE_PWMS)
    _set_click_detection(ctrl, frame_id=21)
    tok = ctrl.unlock(onsite_confirmed=True)['unlock_token']
    common = dict(u_px=320, v_px=240, duration_ms=1000, det_frame_id=21)

    # descend before pre_grasp is refused (no unattended blind sequence)
    with pytest.raises(ValueError, match='pre_grasp|顺序'):
        ctrl.grasp_step(unlock_token=tok, stage='descend', **common)

    ctrl.grasp_step(unlock_token=tok, stage='pre_grasp', **common)
    res = ctrl.grasp_step(unlock_token=tok, stage='descend', **common)
    assert res['stage'] == 'descend'
    assert set(res['moved']) <= {0, 1, 2, 3, 5}
    assert '#004P' not in res['command']

    res = ctrl.grasp_step(unlock_token=tok, stage='close_gripper', **common)
    assert res['stage'] == 'close_gripper'
    assert set(res['moved']) == {5}
    res = ctrl.grasp_step(unlock_token=tok, stage='lift', **common)
    assert res['stage'] == 'lift'
    res = ctrl.grasp_step(unlock_token=tok, stage='open_gripper', **common)
    assert res['stage'] == 'open_gripper'
    assert set(res['moved']) == {5}
    with pytest.raises(ValueError, match='pre_grasp|顺序'):
        ctrl.grasp_step(unlock_token=tok, stage='descend', **common)
    all_frames = b''.join(wires[0].frames)
    assert b'#004P' not in all_frames
    ctrl.estop()


def test_grasp_step_progress_resets_on_new_frame_and_estop(tmp_path):
    ctrl, _ = _ctrl_with_pose(tmp_path, 'reset', LOOK_POSE_PWMS)
    _set_click_detection(ctrl, frame_id=30)
    tok = ctrl.unlock(onsite_confirmed=True)['unlock_token']
    common = dict(u_px=320, v_px=240, duration_ms=1000)
    ctrl.grasp_step(unlock_token=tok, stage='pre_grasp', det_frame_id=30, **common)
    # A new frame means a new observation: descend is refused until re-planned.
    _set_click_detection(ctrl, frame_id=31)
    with pytest.raises(ValueError, match='pre_grasp|顺序'):
        ctrl.grasp_step(unlock_token=tok, stage='descend', det_frame_id=31, **common)
    # Emergency stop clears the chain and locks.
    ctrl.estop()
    with pytest.raises(PermissionError):
        ctrl.grasp_step(unlock_token=tok, stage='pre_grasp', det_frame_id=31, **common)


def test_grasp_step_unreachable_target_fails_closed_without_move(tmp_path):
    ctrl, wires = _ctrl_with_pose(tmp_path, 'unreachg', FAR_POSE_PWMS)
    _set_click_detection(ctrl, frame_id=5)
    tok = ctrl.unlock(onsite_confirmed=True)['unlock_token']
    with pytest.raises(ValueError, match='可达|reach'):
        ctrl.grasp_step(unlock_token=tok, u_px=320, v_px=240, stage='pre_grasp',
                        duration_ms=1000, det_frame_id=5)
    all_frames = b''.join(wires[0].frames)
    assert not any(tag in all_frames for tag in
                   (b'#000P', b'#001P', b'#002P', b'#003P'))
    ctrl.estop()


@onnx_available
def test_grasp_plan_supports_onnx_solver_and_compare_api_route(tmp_path):
    ctrl, wires = _ctrl_with_pose(tmp_path, 'onnxg', LOOK_POSE_PWMS)
    _set_click_detection(ctrl, frame_id=77)
    plan = ctrl.plan_step_grasp(320, 240, solver='onnx_4dof')
    assert plan['solver'] == 'onnx_4dof'
    assert plan['fallback_used'] is False
    assert 4 not in {ch for s in plan['steps'] for ch in s['pwms']}

    srv = mod.make_server(ctrl, port=0)
    thread = threading.Thread(target=srv.serve_forever, kwargs={'poll_interval': 0.02},
                              daemon=True)
    thread.start()

    def request(method, path, payload=None):
        conn = http.client.HTTPConnection('127.0.0.1', srv.server_port, timeout=10)
        try:
            body = None if payload is None else json.dumps(payload)
            headers = {} if payload is None else {'Content-Type': 'application/json'}
            conn.request(method, path, body, headers)
            resp = conn.getresponse()
            raw = resp.read()
            return resp.status, (json.loads(raw) if raw else None)
        finally:
            conn.close()

    try:
        status, body = request('POST', '/api/pixel-to-base', {
            'u_px': 320, 'v_px': 240, 'clearance_mm': 50, 'compare_solvers': True})
        assert status == 200
        assert body['solver_comparison']['onnx']['available'] is True
        assert body['solver_comparison']['analytic']['reachable'] is True

        status, body = request('POST', '/api/grasp-plan', {'u_px': 320, 'v_px': 240,
                                                           'solver': 'onnx_4dof'})
        assert status == 200
        assert body['solver'] == 'onnx_4dof'

        status, body = request('POST', '/api/grasp-step', {
            'u_px': 320, 'v_px': 240, 'stage': 'pre_grasp', 'duration_ms': 900,
            'det_frame_id': 77})
        assert status == 403 and '解锁' in body['error']
    finally:
        srv.shutdown()
        srv.server_close()
        ctrl.estop()


def test_render_page_wires_solver_compare_and_step_grasp_ui():
    page = mod.render_page()
    assert 'id="btn-compare-solvers"' in page
    assert 'id="compare-out"' in page
    assert '/api/grasp-plan' in page
    assert '/api/grasp-step' in page
    for stage in ('pre_grasp', 'descend', 'close_gripper', 'lift', 'open_gripper'):
        assert f'data-grasp-stage="{stage}"' in page
    assert 'id="grasp-solver"' in page
    assert 'onnx_4dof' in page and 'analytic_ik' in page
    assert 'onnx_4dof_v2' in page
    assert 'id="grasp-step-log"' in page
    # The step buttons are disabled until a validated plan exists.
    assert 'graspStepEnabled' in page
    assert 'id="click-z-offset"' in page
    assert 'id="grasp-z-offset"' in page
    assert 'id="plane-z-hint"' in page
    assert 'data-h-preset="30,15"' in page
    script = page[page.index('<script>') + len('<script>'):page.index('</script>')]
    assert '{{' not in script and '}}' not in script


# ---------------------------------------------------------------------------
# Module 2 (8095): v2 solver (onnx_4dof_v2) selection, comparison and JS validity
# ---------------------------------------------------------------------------
def _accepted_onnx_v2_path():
    try:
        from visual_servo_nav.hand_eye_bridge import resolve_onnx_v2_policy_path
        return resolve_onnx_v2_policy_path(None)
    except Exception:  # noqa: BLE001 - optional dependency in some environments
        return Path('D:/c26_isaac/.validation/visual-servo-nav-dsh-20261122/'
                    'arm-4dof-grasp-v2-20261212/s2_ff_target_4dof_v2.onnx')


ACCEPTED_ONNX_V2 = _accepted_onnx_v2_path()
onnx_v2_available = pytest.mark.skipif(
    not ACCEPTED_ONNX_V2.is_file(),
    reason='accepted v2 4-DOF ONNX artifact not present')
NODE = shutil.which('node')


def _extract_script(page):
    start = page.index('<script>') + len('<script>')
    return page[start:page.index('</script>', start)]


@pytest.mark.skipif(NODE is None, reason='node is not installed; cannot run node --check')
def test_render_page_javascript_passes_node_syntax_check():
    script = _extract_script(mod.render_page())
    assert 'onnx_v2' in script  # the comparison renderer reads the v2 block by name
    with tempfile.TemporaryDirectory() as td:
        js = Path(td) / 'station8095.js'
        js.write_text(script, encoding='utf-8')
        proc = subprocess.run([NODE, '--check', str(js)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert proc.stderr.strip() == ''


def test_solver_status_reports_the_v2_policy_and_solver_names(tmp_path):
    ctrl, _ = _ctrl_with_pose(tmp_path, 'v2status', LOOK_POSE_PWMS)
    status = ctrl.solver_status()
    assert status['solvers'] == ['analytic_ik', 'onnx_4dof', 'onnx_4dof_v2', 'onnx_4dof_v3']
    assert 'onnx_v2' in status
    assert 'available' in status['onnx_v2']
    assert 'onnx' in status  # the v1 block stays untouched


@onnx_v2_available
def test_step_grasp_plan_supports_onnx_v2_solver(tmp_path):
    ctrl, wires = _ctrl_with_pose(tmp_path, 'v2plan', LOOK_POSE_PWMS)
    plan = ctrl.plan_step_grasp(320, 240, solver='onnx_4dof_v2')
    assert plan['motion_enabled'] is False
    assert plan['solver'] == 'onnx_4dof_v2'
    assert plan['requested_solver'] == 'onnx_4dof_v2'
    assert plan['fallback_used'] is False
    assert plan['reachable'] is True
    assert plan['onnx_status']['available'] is True
    assert 4 not in {ch for s in plan['steps'] for ch in s['pwms']}
    for step in plan['steps']:
        assert all(900 <= pwm <= 2100 for pwm in step['pwms'].values())
    assert wires == []


@onnx_v2_available
def test_solver_comparison_preview_includes_v2_block(tmp_path):
    ctrl, wires = _ctrl_with_pose(tmp_path, 'v2cmp', LOOK_POSE_PWMS)
    _set_click_detection(ctrl)
    res = ctrl.pixel_to_base_preview(320, 240, clearance_mm=50.0, compare_solvers=True)
    assert res['motion_enabled'] is False
    cmp_res = res['solver_comparison']
    assert cmp_res['onnx_v2']['solver'] == 'onnx_4dof_v2'
    assert cmp_res['onnx_v2']['available'] is True
    assert cmp_res['onnx_v2']['reachable'] is True
    assert cmp_res['analytic']['reachable'] is True
    assert res['solver_status']['onnx_v2']['available'] is True
    assert wires == []


def test_unknown_solver_name_is_rejected_with_the_v2_name_in_the_message(tmp_path):
    ctrl, _ = _ctrl_with_pose(tmp_path, 'v2bad', LOOK_POSE_PWMS)
    with pytest.raises(ValueError, match='onnx_4dof_v2'):
        ctrl.plan_step_grasp(320, 240, solver='magic')


def test_click_height_offset_eliminates_top_face_parallax_and_separates_grasp_waist(tmp_path):
    ctrl, _ = _ctrl_with_pose(tmp_path, 'height', LOOK_POSE_PWMS)
    desk_z = ctrl._desk_z_mm()
    desk_prev = ctrl.pixel_to_base_preview(320, 120, clearance_mm=50.0, click_z_offset_mm=0.0)
    top_prev = ctrl.pixel_to_base_preview(320, 120, clearance_mm=50.0, click_z_offset_mm=30.0)

    assert abs(desk_prev['projection']['base_xyz_mm'][2] - desk_z) < 0.1
    assert abs(top_prev['projection']['base_xyz_mm'][2] - (desk_z + 30.0)) < 0.1
    # Clicking a +30 mm cube top along an oblique ray pulls X closer than projecting to desk_z.
    assert top_prev['projection']['base_xyz_mm'][0] < desk_prev['projection']['base_xyz_mm'][0] - 5.0
    assert abs(top_prev['hover_target_xyz_mm'][2] - (desk_z + 80.0)) < 0.1

    plan = ctrl.plan_step_grasp(320, 240, click_z_offset_mm=30.0, grasp_z_offset_mm=15.0)
    assert plan['reachable'] is True
    assert abs(plan['localization']['base_xyz_mm'][2] - (desk_z + 30.0)) < 0.1
    assert abs(plan['grasp_z_mm'] - (desk_z + 15.0)) < 0.1

    with pytest.raises(ValueError, match='click_z_offset_mm'):
        ctrl.pixel_to_base_preview(320, 240, click_z_offset_mm=500.0)
    with pytest.raises(ValueError, match='grasp_z_offset_mm'):
        ctrl.plan_step_grasp(320, 240, grasp_z_offset_mm=True)


def test_grasp_step_freezes_plan_after_pre_grasp_so_descend_uses_capture_pose(tmp_path):
    ctrl, _ = _ctrl_with_pose(tmp_path, 'freeze', LOOK_POSE_PWMS)
    _set_click_detection(ctrl, frame_id=42)
    tok = ctrl.unlock(onsite_confirmed=True)['unlock_token']
    expected_plan = ctrl.plan_step_grasp(
        320, 240, click_z_offset_mm=30.0, grasp_z_offset_mm=15.0)
    expected_by_stage = {s['stage']: s['pwms'] for s in expected_plan['steps']}

    r_pre = ctrl.grasp_step(
        u_px=320, v_px=240, stage='pre_grasp', duration_ms=1000,
        unlock_token=tok, det_frame_id=42,
        click_z_offset_mm=30.0, grasp_z_offset_mm=15.0)
    assert r_pre['moved'] == expected_by_stage['pre_grasp']

    # Now the arm is at pre_grasp (NOT LOOK_POSE). Descend must STILL move to
    # the original cube descend PWMs from the capture pose, not re-project from pre_grasp.
    r_desc = ctrl.grasp_step(
        u_px=320, v_px=240, stage='descend', duration_ms=1000,
        unlock_token=tok, det_frame_id=42,
        click_z_offset_mm=30.0, grasp_z_offset_mm=15.0)
    assert r_desc['moved'] == expected_by_stage['descend']
    assert r_desc['grasp_plan_summary']['localized_base_xyz_mm'] == \
        expected_plan['localization']['base_xyz_mm']
    ctrl.estop()


def test_vertical_pitch_priority_and_axial_tip_offset_apply_to_hover_and_grasp(tmp_path):
    ctrl, _ = _ctrl_with_pose(tmp_path, 'axial', LOOK_POSE_PWMS)
    kin, _, _ = ctrl._kinematics()
    # At X=170 mm, preferred_pitch_deg=180 achieves strictly vertical (90 deg to ground)
    # and tip_axial_offset_mm=-20 lands the physical shortened open-jaw tip within 1 mm.
    sol_vert = kin.solve_4axis_ik_pwms(
        [170.0, 0.0, -49.4], preferred_pitch_deg=180.0, tip_axial_offset_mm=-20.0)
    assert sol_vert['reachable'] is True
    assert sol_vert['approach_pitch_deg'] == 180.0
    assert sol_vert['ground_angle_deg'] == 90.0
    assert sol_vert['fk_err_mm'] < 1.0
    # Because tip is 20 mm shorter (-20), FK origin must go ~20 mm LOWER than target Z.
    assert sol_vert['fk_xyz_mm'][2] < -49.4 - 18.0

    # At 80 deg tilt (phi=170 deg), axial offset compensates BOTH Z and radial X.
    sol_tilt = kin.solve_4axis_ik_pwms(
        [200.0, 0.0, -49.4], preferred_pitch_deg=170.0, tip_axial_offset_mm=-20.0)
    assert sol_tilt['reachable'] is True
    assert sol_tilt['fk_err_mm'] < 1.0
    assert sol_tilt['tip_xyz_mm'] == pytest.approx([200.0, 0.0, -49.4], abs=1.0)
    assert sol_tilt['fk_xyz_mm'][0] > 200.0 + 2.0  # radial forward shift ~ 20*sin(10°) ≈ 3.5 mm

    # In 8095, saving tip_z_offset_mm=-20 immediately changes hover_ik & grasp plan PWMs.
    base_hover = ctrl.pixel_to_base_preview(320, 240, clearance_mm=50.0)
    ctrl.update_gripper_cfg({'open_pwm': 1250, 'close_pwm': 1750, 'tip_z_offset_mm': -20.0})
    short_hover = ctrl.pixel_to_base_preview(320, 240, clearance_mm=50.0)
    assert short_hover['tip_z_offset_mm'] == -20.0
    assert short_hover['hover_ik']['reachable'] is True
    assert short_hover['hover_ik']['fk_xyz_mm'][2] < base_hover['hover_ik']['fk_xyz_mm'][2] - 15.0

    plan = ctrl.plan_step_grasp(320, 240, click_z_offset_mm=30.0, grasp_z_offset_mm=15.0)
    assert plan['reachable'] is True
    assert plan['tip_z_offset_mm'] == -20.0
    assert plan['preferred_pitch_deg'] == 180.0
    page = mod.render_page()
    assert 'id="approach-pitch"' in page

# ---------------------------------------------------------------------------
# Plan 3: read-only /api/cube-pose (8098 cubes -> base-plane theta -> orbit)
# ---------------------------------------------------------------------------
ALIGN_POSE = {0: 1500, 1: 1589, 2: 2100, 3: 900}


def _render_cube_frame(ctrl, theta_deg=0.0, cx=175.0, cy=0.0):
    """Render one 30 mm cube through the controller's own verified projection."""
    import cv2 as _cv2
    kin, _calib, cur_pwms = ctrl._kinematics()
    desk = float(ctrl.state()['desk_z_mm'])
    th = math.radians(theta_deg)
    rot = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    half = 15.0
    corners = [rot @ np.array([sx * half, sy * half]) + np.array([cx, cy])
               for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    top = np.array([[p[0], p[1], desk + 30.0] for p in corners])
    T_b2c = np.linalg.inv(kin.camera_to_base_mm(cur_pwms))
    hom = np.hstack([top, np.ones((4, 1))]).T
    cam = (T_b2c @ hom)[:3].T
    uv, _ = _cv2.projectPoints(cam.reshape(-1, 1, 3), np.zeros(3), np.zeros(3),
                               kin.intrinsics['K'], kin.intrinsics['D'])
    uv = uv.reshape(-1, 2)
    img = np.full((480, 640, 3), 40, dtype=np.uint8)
    _cv2.fillPoly(img, [np.asarray(uv, dtype=np.int32)], (30, 30, 225))
    x, y, w, h = _cv2.boundingRect(np.asarray(uv, dtype=np.float32))
    ok, buf = _cv2.imencode('.jpg', img)
    assert ok
    box = [float(x), float(y), float(w), float(h)]
    payload = {'module': 'detector', 'model': 'grasp320', 'frame_id': 11,
               'frame_age_s': 0.01, 'frame_repeated': False,
               'detections': [{'color': 'red', 'confidence': 0.9, 'box_xywh': box}],
               'rejected': [], 'motion_enabled': False, 'hardware_io': False}
    return buf.tobytes(), payload, box


def _cube_ctrl(tmp_path, name='cube', detector=None):
    wires = []

    def opener():
        w = mod.DemoSerialWire()
        wires.append(w)
        return w

    ctrl = mod.ArmHandEyeController(storage_root=tmp_path / name, wire_opener=opener,
                                    hardware=False, sleep_fn=lambda s: None,
                                    detector_fetcher=detector)
    ctrl.update_servo_cfg({str(k): {'current_pwm': v} for k, v in ALIGN_POSE.items()})
    return ctrl, wires


def test_cube_pose_preview_is_read_only_and_returns_base_theta(tmp_path):
    ctrl, wires = _cube_ctrl(tmp_path)
    jpeg, payload, box = _render_cube_frame(ctrl, 0.0, 175.0, 0.0)
    ctrl._fetch = lambda: {'jpeg': jpeg, 'frame_id': 11, 'age_s': 0.01}
    ctrl._detector_fetch = lambda: payload

    out = ctrl.cube_pose_preview(color='red', model='grasp320')
    assert out['ok'] is True
    assert out['motion_enabled'] is False
    assert out['hardware_io'] is False
    assert out['hardware_qualified'] is False
    assert out['detector']['ok'] is True and out['detector']['source'] == '8098'
    assert out['preview_available'] is True
    assert ctrl.cube_preview_jpeg() is not None
    assert out['plane_z_mm'] == pytest.approx(out['desk_z_mm'] + 30.0, abs=0.01)
    assert len(out['cubes']) == 1
    cube = out['cubes'][0]
    assert cube['yaw_confident'] is True, cube['reason']
    assert abs(cube['theta_deg']) <= 45.0
    assert cube['center_xy_mm'] == pytest.approx([175.0, 0.0], abs=2.0)
    assert cube['plan']['needs_orbit'] is False
    assert '可直接垂直抓取' in cube['plan']['summary_text']
    # Zero-motion proof: the arm wire was never even opened and nothing was sent.
    assert wires == []
    assert ctrl.unlocked is False
    assert out['arm_pose_pwms']['1'] == 1589


def test_cube_pose_preview_reports_a_8098_outage_without_raising(tmp_path):
    ctrl, _wires = _cube_ctrl(tmp_path, 'cube_down')
    jpeg, _payload, _box = _render_cube_frame(ctrl)
    ctrl._fetch = lambda: {'jpeg': jpeg, 'frame_id': 12, 'age_s': 0.01}

    def boom():
        raise OSError('connection refused')

    ctrl._detector_fetch = boom
    out = ctrl.cube_pose_preview(color='any')
    assert out['ok'] is True
    assert out['detector']['ok'] is False
    assert '8098 unavailable' in out['detector']['reason']
    assert out['cubes'] == []


def test_cube_pose_preview_rejects_bad_arguments(tmp_path):
    ctrl, _wires = _cube_ctrl(tmp_path, 'cube_bad')
    with pytest.raises(ValueError):
        ctrl.cube_pose_preview(color='green')
    with pytest.raises(ValueError):
        ctrl.cube_pose_preview(model='frozen320')
    with pytest.raises(ValueError):
        ctrl.cube_pose_preview(click_z_offset_mm=999.0)


def test_http_cube_pose_routes_are_read_only(tmp_path):
    ctrl, wires = _cube_ctrl(tmp_path, 'cube_http')
    jpeg, payload, _box = _render_cube_frame(ctrl, 30.0, 175.0, 0.0)
    ctrl._fetch = lambda: {'jpeg': jpeg, 'frame_id': 13, 'age_s': 0.01}
    ctrl._detector_fetch = lambda: payload
    srv = mod.make_server(ctrl, port=0)
    thread = threading.Thread(target=srv.serve_forever, kwargs={'poll_interval': 0.02},
                              daemon=True)
    thread.start()

    def request(method, path, payload_body=None):
        conn = http.client.HTTPConnection('127.0.0.1', srv.server_port, timeout=8)
        try:
            body = None if payload_body is None else json.dumps(payload_body)
            headers = {} if payload_body is None else {'Content-Type': 'application/json'}
            conn.request(method, path, body, headers)
            resp = conn.getresponse()
            return resp.status, resp.read(), resp.getheader('Content-Type')
        finally:
            conn.close()

    try:
        status, raw, ctype = request('POST', '/api/cube-pose',
                                     {'color': 'red', 'model': 'grasp320'})
        assert status == 200
        body = json.loads(raw)
        assert body['ok'] is True
        assert body['motion_enabled'] is False
        assert len(body['cubes']) == 1
        assert body['cubes'][0]['plan']['needs_orbit'] is True
        assert body['cubes'][0]['plan']['orbit_direction'] == 'ccw'

        status, raw, ctype = request('GET', '/api/cube-pose-preview')
        assert status == 200
        assert (ctype or '').startswith('image/jpeg')
        assert raw[:2] == b'\xff\xd8'

        status, raw, _ct = request('POST', '/api/cube-pose', {'color': 'green'})
        assert status == 400
        assert wires == []
        assert ctrl.unlocked is False
    finally:
        srv.shutdown()
        srv.server_close()
        ctrl.estop()


def test_render_page_wires_the_cube_pose_card_read_only():
    page = mod.render_page()
    for marker in ('id="cube-pose-card"', 'id="btn-cube-pose"', 'id="btn-cube-fill"',
                   'id="cube-color"', 'id="cube-model"', 'id="cube-hsv-fallback"',
                   'id="cube-preview"', 'id="cube-xy"', 'id="cube-theta"', 'id="cube-plan"',
                   '/api/cube-pose', '/api/cube-pose-preview'):
        assert marker in page, marker
    assert '方案三' in page and '绕' in page
    script = page[page.index('<script>') + len('<script>'):page.index('</script>')]
    assert '{{' not in script and '}}' not in script
    # The fill button must reuse the read-only click path, never a motion endpoint.
    fill = script[script.index('btnCubeFill.onclick'):]
    assert 'await applyClickAt(' in fill[:600]
    for forbidden in ('/api/move-pwm', '/api/move-angles', '/api/grasp-step',
                      '/api/hover-above-click'):
        assert forbidden not in fill[:600]
