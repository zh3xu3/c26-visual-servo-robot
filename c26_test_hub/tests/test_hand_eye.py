"""Tests for the 640x480 ChArUco hand-eye calibration backend and 8100 HTTP routes."""
import json
import threading
import urllib.request

import cv2
import numpy as np
import pytest

from calibration.arm_hand_eye_tool import load_intrinsics_640
from c26_test_hub.hand_eye import (
    HandEyeService,
    _euler_xyz_deg_to_rot,
    _make_charuco_board,
    _pose6_to_matrix,
    detect_charuco_pose,
    detect_circle_grid_pose,
)
from c26_test_hub.hand_eye_page import hand_eye_page
from c26_test_hub.server import make_hub
from c26_test_hub.services import ServiceManager


def _render_synthetic_charuco_640(K, D, rvec, tvec, *, square_mm=25.624):
    """Project a clean 7x5 ChArUco board into a 640x480 BGR image."""
    board, _ = _make_charuco_board(square_mm=square_mm, legacy_pattern=True)
    board_w_mm = 7 * square_mm
    board_h_mm = 5 * square_mm
    tex_w, tex_h = 700, 500
    tex = board.generateImage((tex_w, tex_h), marginSize=0, borderBits=1)
    tex_bgr = cv2.cvtColor(tex, cv2.COLOR_GRAY2BGR)

    src_quad = np.array([[0, 0], [tex_w, 0], [tex_w, tex_h], [0, tex_h]], dtype=np.float32)
    obj_quad = np.array([
        [0.0, 0.0, 0.0],
        [board_w_mm, 0.0, 0.0],
        [board_w_mm, board_h_mm, 0.0],
        [0.0, board_h_mm, 0.0],
    ], dtype=np.float64)
    # Render without distortion for homography warp, using undistorted K
    proj, _ = cv2.projectPoints(obj_quad, rvec, tvec, K, np.zeros(5))
    dst_quad = proj.reshape(4, 2).astype(np.float32)
    H = cv2.getPerspectiveTransform(src_quad, dst_quad)
    canvas = np.full((480, 640, 3), 220, dtype=np.uint8)
    warped = cv2.warpPerspective(tex_bgr, H, (640, 480), dst=canvas,
                                 borderMode=cv2.BORDER_TRANSPARENT)
    return warped


def test_detect_charuco_pose_recovers_translation_and_draws_preview():
    intr = load_intrinsics_640()
    K = intr['K']
    D_zero = np.zeros(5, dtype=np.float64)
    rvec_true = np.array([0.12, -0.08, 0.05], dtype=np.float64)
    tvec_true = np.array([-85.0, -55.0, 340.0], dtype=np.float64)
    img = _render_synthetic_charuco_640(K, D_zero, rvec_true, tvec_true)

    res = detect_charuco_pose(img, K=K, D=D_zero, square_mm=25.624, legacy_pattern=True)
    assert res['detected'] is True
    assert res['corners'] >= 18
    assert res['rms_px'] < 1.5
    assert np.allclose(res['tvec_mm'], tvec_true, atol=2.5)
    assert len(res['preview_jpeg']) > 1000


def test_hand_eye_service_eye_to_hand_solves_and_passes_2mm_gate(tmp_path):
    intr = load_intrinsics_640()
    K = intr['K']
    D_zero = np.zeros(5, dtype=np.float64)
    # Build synthetic intrinsics with zero distortion matching synthetic render
    intr_path = tmp_path / 'intr640.json'
    raw = json.loads(load_intrinsics_640.__defaults__[0].read_text(encoding='utf-8'))
    raw['distortion_coefficients'] = [0.0, 0.0, 0.0, 0.0, 0.0]
    intr_path.write_text(json.dumps(raw), encoding='utf-8')

    R_true = _euler_xyz_deg_to_rot(10.0, -15.0, 25.0)
    t_true = np.array([180.0, -40.0, 120.0], dtype=np.float64)

    poses = [
        ([-95.0, -60.0, 330.0], [0.05, -0.05, 0.02], 'train'),
        ([-75.0, -50.0, 360.0], [-0.08, 0.06, -0.04], 'train'),
        ([-105.0, -40.0, 310.0], [0.10, 0.05, 0.08], 'train'),
        ([-80.0, -70.0, 380.0], [-0.05, -0.08, 0.03], 'train'),
        ([-90.0, -55.0, 345.0], [0.04, 0.07, -0.06], 'holdout'),
        ([-78.0, -62.0, 320.0], [-0.06, -0.04, 0.05], 'holdout'),
        ([-100.0, -48.0, 370.0], [0.08, -0.06, -0.02], 'holdout'),
    ]
    current = {'idx': 0}

    def fetcher():
        tvec, rvec, _ = poses[current['idx']]
        bgr = _render_synthetic_charuco_640(K, D_zero, np.array(rvec), np.array(tvec))
        ok, enc = cv2.imencode('.jpg', bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        assert ok
        return {'jpeg': bytes(enc), 'frame_id': current['idx'] + 1, 'age_s': 0.02}

    svc = HandEyeService(storage_root=tmp_path / 'he', intrinsics_path=intr_path,
                         frame_fetcher=fetcher)
    for i, (tvec, _, split) in enumerate(poses):
        current['idx'] = i
        base_pt = R_true @ np.array(tvec) + t_true
        det = svc.detect(board_type='charuco_7x5', square_mm=25.624)
        assert det['detected'] is True
        svc.add_sample(mode='eye_to_hand', split=split,
                       x_mm=float(base_pt[0]), y_mm=float(base_pt[1]), z_mm=float(base_pt[2]))

    solved = svc.solve(mode='eye_to_hand')
    assert solved['holdout_gate'] is not None
    assert solved['holdout_gate']['passed'] is True
    assert solved['holdout_gate']['median_err_mm'] <= 2.0
    assert solved['holdout_gate']['max_err_mm'] <= 3.0
    assert solved['motion_enabled'] is False


def test_hand_eye_hub_routes_and_session_gate(tmp_path, recorder):
    svc = HandEyeService(storage_root=tmp_path / 'he', frame_fetcher=lambda: {
        'jpeg': cv2.imencode('.jpg', np.full((480, 640, 3), 120, np.uint8))[1].tobytes(),
        'frame_id': 9, 'age_s': 0.03,
    })
    services = ServiceManager(
        recorder,
        port_probe=lambda m: False,
        health_probe=lambda m: True,
        clock=lambda: 100.0, sleep=lambda s: None, wait_s=0.01,
    )
    hub = make_hub(services=services, host='127.0.0.1', port=0,
                   reports=tmp_path / 'reports', hand_eye=svc)
    server = hub.server()
    thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': 0.02}, daemon=True)
    thread.start()
    base = f'http://127.0.0.1:{server.server_port}'
    try:
        # Page loads with 200 OK
        with urllib.request.urlopen(base + '/calibration/hand-eye/', timeout=5) as r:
            html = r.read().decode('utf-8')
            assert r.status == 200 and 'ChArUco' in html and 'btn-solve' in html

        # Home page links to hand-eye calibration
        with urllib.request.urlopen(base + '/', timeout=5) as r:
            assert '/calibration/hand-eye/' in r.read().decode('utf-8')

        # State endpoint works read-only
        with urllib.request.urlopen(base + '/api/hand-eye/state', timeout=5) as r:
            st = json.loads(r.read().decode('utf-8'))
            assert st['intrinsics']['loaded'] is True and st['motion_enabled'] is False

        # Mutating detect requires session token
        req_unauth = urllib.request.Request(
            base + '/api/hand-eye/detect',
            data=b'{}', headers={'Content-Type': 'application/json'}, method='POST')
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(req_unauth, timeout=5)
        assert exc.value.code == 403

        # With valid session token, detect runs and produces preview JPEG
        req_sess = urllib.request.Request(
            base + '/api/session', data=b'{}',
            headers={'Content-Type': 'application/json'}, method='POST')
        with urllib.request.urlopen(req_sess, timeout=5) as r:
            token = json.loads(r.read().decode('utf-8'))['session']

        req_det = urllib.request.Request(
            base + '/api/hand-eye/detect',
            data=json.dumps({'session': token}).encode('utf-8'),
            headers={'Content-Type': 'application/json'}, method='POST')
        with urllib.request.urlopen(req_det, timeout=5) as r:
            det = json.loads(r.read().decode('utf-8'))
            assert det['frame_id'] == 9 and det['detected'] is False

        with urllib.request.urlopen(base + '/api/hand-eye/preview', timeout=5) as r:
            assert r.status == 200 and r.headers['Content-Type'].startswith('image/jpeg')
            assert len(r.read()) > 500
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_hand_eye_page_renders_nonempty_html():
    html = hand_eye_page()
    assert 'HC070-3.75' in html
    assert '现场手眼标定操作方案' in html
    assert '/api/hand-eye/detect' in html
    assert '/api/hand-eye/solve' in html


def test_detect_hc070_375_circle_grid_recovers_center_origin_pose():
    intr = load_intrinsics_640()
    K = intr['K']
    D_zero = np.zeros(5, dtype=np.float64)
    pitch = 7.5
    # Render a clean 70x70mm HC070-3.75 texture (white plate, black border, 7x7 dark dots)
    px_per_mm = 10
    tex_s = 70 * px_per_mm
    tex = np.full((tex_s, tex_s, 3), 245, dtype=np.uint8)
    cv2.rectangle(tex, (20, 20), (tex_s - 20, tex_s - 20), (20, 20, 20), 18)
    for r in range(7):
        for c in range(7):
            u = int(round((35.0 + (c - 3) * pitch) * px_per_mm))
            v = int(round((35.0 + (r - 3) * pitch) * px_per_mm))
            cv2.circle(tex, (u, v), int(round(3.75 / 2.0 * px_per_mm)), (15, 15, 15), -1, cv2.LINE_AA)

    rvec_true = np.array([0.14, -0.10, 0.04], dtype=np.float64)
    tvec_true = np.array([15.0, -10.0, 280.0], dtype=np.float64)
    obj_quad = np.array([
        [-35.0, -35.0, 0.0], [35.0, -35.0, 0.0],
        [35.0, 35.0, 0.0], [-35.0, 35.0, 0.0],
    ], dtype=np.float64)
    src_quad = np.array([[0, 0], [tex_s, 0], [tex_s, tex_s], [0, tex_s]], dtype=np.float32)
    proj, _ = cv2.projectPoints(obj_quad, rvec_true, tvec_true, K, D_zero)
    H = cv2.getPerspectiveTransform(src_quad, proj.reshape(4, 2).astype(np.float32))
    canvas = np.full((480, 640, 3), 140, dtype=np.uint8)
    warped = cv2.warpPerspective(tex, H, (640, 480), dst=canvas, borderMode=cv2.BORDER_TRANSPARENT)

    res = detect_circle_grid_pose(warped, K=K, D=D_zero, pitch_mm=7.5)
    assert res['detected'] is True
    assert res['corners'] == 49
    assert res['rms_px'] < 1.0
    assert np.allclose(res['tvec_mm'], tvec_true, atol=2.0)

