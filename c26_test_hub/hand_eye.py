"""640x480 ChArUco hand-eye calibration backend for the C26 unified test hub.

Strictly observation-only (``motion_enabled=False``, ``hardware_io=False``):
reads native 640x480 frames from the local OpenMV bridge (``127.0.0.1:8092``),
records labelled calibration/holdout samples, and solves either:

  * ``eye_to_hand``: camera-to-base rigid transform (Kabsch SVD) with an
    independent 2-3 mm base-frame localization accuracy gate.
  * ``eye_in_hand``: camera-to-gripper transform via the shared OpenCV Tsai-Lenz
    (``CALIB_HAND_EYE_TSAI``) solver in ``calibration.arm_hand_eye_tool``.

The 7x5 ChArUco / 7x7 HC070-3.75 detection primitives and their SE(3) helpers
also live in ``calibration.arm_hand_eye_tool`` and are re-exported here for the
hub's own routes and tests.  The dependency direction is strictly hub ->
calibration; the station never imports this module, so there is no circular
import between ``c26_test_hub`` and ``calibration``.
"""
from __future__ import annotations

import json
import math
import threading
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from calibration.arm_hand_eye_tool import (  # noqa: F401 - re-exported for the hub
    BOARD_SQUARES_X,
    BOARD_SQUARES_Y,
    CIRCLE_COLS,
    CIRCLE_ROWS,
    DEFAULT_BOARD_TYPE,
    DEFAULT_CIRCLE_PITCH_MM,
    DEFAULT_EYE_IN_HAND,
    DEFAULT_INTRINSICS,
    DEFAULT_MARKER_RATIO,
    DEFAULT_SQUARE_MM,
    GAMMAS,
    MAX_MEDIAN_ERR_MM,
    MAX_WORST_ERR_MM,
    MIN_CORNERS,
    _default_frame_fetcher,
    _euler_xyz_deg_to_rot,
    _invert_se3,
    _make_charuco_board,
    _pose6_to_matrix,
    _rot_angle_deg,
    _rot_to_euler_xyz_deg,
    detect_charuco_pose,
    detect_circle_grid_pose,
    evaluate_base_frame_accuracy,
    load_eye_in_hand_calibration,
    load_intrinsics_640,
    solve_hand_eye_tsai,
    solve_rigid_transform_mm,
)


class HandEyeService:
    """Stateful session service for interactive 640x480 hand-eye calibration."""

    def __init__(self, *, storage_root, intrinsics_path=DEFAULT_INTRINSICS,
                 frame_fetcher=None, camera_base='http://127.0.0.1:8092'):
        self.storage_root = Path(storage_root)
        self.intrinsics_path = Path(intrinsics_path)
        self._fetch = frame_fetcher or _default_frame_fetcher(camera_base)
        self._lock = threading.RLock()

        self._intrinsics = None
        self._intrinsics_error = None
        self._load_intrinsics()

        self.session_id = datetime.now(timezone.utc).strftime('he_%Y%m%dT%H%M%SZ')
        self.mode = 'eye_to_hand'
        self.board_type = DEFAULT_BOARD_TYPE
        self.pitch_mm = DEFAULT_CIRCLE_PITCH_MM
        self.square_mm = DEFAULT_SQUARE_MM
        self.marker_ratio = DEFAULT_MARKER_RATIO
        self.samples = []
        self.next_id = 1
        self.latest_result = None

        self._last_detection = None
        self._last_raw_jpeg = None
        self._last_preview_jpeg = None
        self._last_frame_id = None
        self._load_latest_session_if_present()

    def _load_intrinsics(self):
        try:
            self._intrinsics = load_intrinsics_640(self.intrinsics_path)
            self._intrinsics_error = None
        except Exception as exc:  # noqa: BLE001
            self._intrinsics = None
            self._intrinsics_error = str(exc)

    def _session_dir(self):
        return self.storage_root / self.session_id

    def _persist(self):
        try:
            sdir = self._session_dir()
            sdir.mkdir(parents=True, exist_ok=True)
            payload = {
                'schema': 'c26-hand-eye-session-v1',
                'session_id': self.session_id,
                'mode': self.mode,
                'board_type': self.board_type,
                'pitch_mm': self.pitch_mm,
                'square_mm': self.square_mm,
                'marker_ratio': self.marker_ratio,
                'next_id': self.next_id,
                'samples': self.samples,
                'latest_result': self.latest_result,
                'motion_enabled': False,
                'hardware_io': False,
            }
            (sdir / 'session.json').write_text(
                json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')
            if self.latest_result is not None:
                (sdir / 'hand_eye_result.json').write_text(
                    json.dumps(self.latest_result, indent=2, ensure_ascii=False), encoding='utf-8')
        except OSError:
            # Never crash live detection if storage is temporarily read-only
            pass

    def _load_latest_session_if_present(self):
        if not self.storage_root.is_dir():
            return
        candidates = sorted(
            [p for p in self.storage_root.iterdir()
             if p.is_dir() and (p / 'session.json').is_file()],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if not candidates:
            return
        try:
            data = json.loads((candidates[0] / 'session.json').read_text(encoding='utf-8'))
            self.session_id = data.get('session_id', candidates[0].name)
            self.mode = data.get('mode', 'eye_to_hand')
            self.board_type = data.get('board_type', DEFAULT_BOARD_TYPE)
            self.pitch_mm = float(data.get('pitch_mm', DEFAULT_CIRCLE_PITCH_MM))
            self.square_mm = float(data.get('square_mm', DEFAULT_SQUARE_MM))
            self.marker_ratio = float(data.get('marker_ratio', DEFAULT_MARKER_RATIO))
            self.samples = list(data.get('samples', []))
            self.next_id = int(data.get('next_id', len(self.samples) + 1))
            self.latest_result = data.get('latest_result')
        except (OSError, json.JSONDecodeError, ValueError, TypeError):
            pass

    def _predict_base_from_result(self, tvec_mm):
        if not tvec_mm or not self.latest_result:
            return None
        T = self.latest_result.get('T_cam2base_mm')
        if not T:
            return None
        mat = np.asarray(T, dtype=np.float64)
        pt = mat[:3, :3] @ np.asarray(tvec_mm, dtype=np.float64) + mat[:3, 3]
        return [round(float(v), 2) for v in pt]

    def state(self):
        with self._lock:
            intr = None
            if self._intrinsics is not None:
                intr = {
                    'loaded': True,
                    'image_size': list(self._intrinsics['image_size']),
                    'rms_px': round(self._intrinsics['rms_px'], 4),
                    'rotation_degrees': self._intrinsics['rotation_degrees'],
                    'path': str(self.intrinsics_path),
                }
            else:
                intr = {'loaded': False, 'error': self._intrinsics_error}
            verified_eih = None
            try:
                cal = load_eye_in_hand_calibration(DEFAULT_EYE_IN_HAND, require_passed=True)
                gate = cal.get('stationary_board_gate') or {}
                verified_eih = {
                    'loaded': True,
                    'session_id': cal['session_id'],
                    'median_err_mm': gate.get('median_err_mm'),
                    'max_err_mm': gate.get('max_err_mm'),
                    'passed': bool(gate.get('passed')),
                    'translation_mm': [round(float(v), 3) for v in cal['translation_mm']],
                    'euler_xyz_deg': cal['euler_xyz_deg'],
                    'desk_z_mm': round(cal['desk_z_mm'], 2),
                }
            except Exception:  # noqa: BLE001
                verified_eih = {'loaded': False}
            return {
                'schema': 'c26-hand-eye-state-v1',
                'session_id': self.session_id,
                'mode': self.mode,
                'board_type': self.board_type,
                'pitch_mm': self.pitch_mm,
                'square_mm': self.square_mm,
                'marker_ratio': self.marker_ratio,
                'intrinsics': intr,
                'verified_eye_in_hand': verified_eih,
                'samples': list(self.samples),
                'counts': {
                    'total': len(self.samples),
                    'train': sum(1 for s in self.samples if s.get('split') == 'train'),
                    'holdout': sum(1 for s in self.samples if s.get('split') == 'holdout'),
                },
                'latest_detection': self._last_detection,
                'latest_result': self.latest_result,
                'motion_enabled': False,
                'hardware_io': False,
            }

    def preview_jpeg(self):
        with self._lock:
            return self._last_preview_jpeg

    def detect(self, *, board_type=None, pitch_mm=None, square_mm=None, marker_ratio=None):
        with self._lock:
            if self._intrinsics is None:
                self._load_intrinsics()
            if self._intrinsics is None:
                raise RuntimeError(f'640 intrinsics unavailable: {self._intrinsics_error}')
            if board_type is not None:
                if board_type not in ('circles_7x7', 'charuco_7x5'):
                    raise ValueError('board_type must be circles_7x7 or charuco_7x5')
                self.board_type = board_type
            if pitch_mm is not None:
                pm = float(pitch_mm)
                if not (1.0 <= pm <= 50.0):
                    raise ValueError('pitch_mm must be within 1.0..50.0 mm')
                self.pitch_mm = pm
            if square_mm is not None:
                sq = float(square_mm)
                if not (5.0 <= sq <= 200.0):
                    raise ValueError('square_mm must be within 5..200 mm')
                self.square_mm = sq
            if marker_ratio is not None:
                mr = float(marker_ratio)
                if not (0.4 <= mr <= 0.9):
                    raise ValueError('marker_ratio must be within 0.4..0.9')
                self.marker_ratio = mr
            active_board = self.board_type
            active_pitch = self.pitch_mm
            active_square = self.square_mm
            active_ratio = self.marker_ratio

        cap = self._fetch()
        jpeg = cap.get('jpeg') or b''
        bgr = cv2.imdecode(np.frombuffer(bytes(jpeg), np.uint8), cv2.IMREAD_COLOR)
        if bgr is None or bgr.shape[:2] != (480, 640):
            raise RuntimeError('camera did not return a valid 640x480 JPEG frame')

        if active_board == 'circles_7x7':
            det = detect_circle_grid_pose(
                bgr, K=self._intrinsics['K'], D=self._intrinsics['D'], pitch_mm=active_pitch,
            )
            det['pitch_mm'] = active_pitch
        else:
            det = detect_charuco_pose(
                bgr,
                K=self._intrinsics['K'],
                D=self._intrinsics['D'],
                square_mm=active_square,
                marker_ratio=active_ratio,
                legacy_pattern=bool(self._intrinsics.get('board', {}).get('legacy_pattern', True)),
            )
            det['board_type'] = 'charuco_7x5'
            det['square_mm'] = active_square
        preview = det.pop('preview_jpeg')
        det['frame_id'] = cap.get('frame_id')
        det['frame_age_s'] = cap.get('age_s')
        det['timestamp_utc'] = datetime.now(timezone.utc).isoformat()
        with self._lock:
            det['predicted_base_mm'] = self._predict_base_from_result(det.get('tvec_mm'))
            self._last_detection = dict(det)
            self._last_raw_jpeg = bytes(jpeg)
            self._last_preview_jpeg = bytes(preview)
            self._last_frame_id = cap.get('frame_id')
        return det

    def add_sample(self, *, mode=None, split='train', x_mm=0.0, y_mm=0.0, z_mm=0.0,
                   roll_deg=0.0, pitch_deg=0.0, yaw_deg=0.0, note='',
                   redetect=False, board_type=None, pitch_mm=None, square_mm=None):
        if redetect or self._last_detection is None:
            self.detect(board_type=board_type, pitch_mm=pitch_mm, square_mm=square_mm)
        with self._lock:
            det = self._last_detection
            if not det or not det.get('detected'):
                raise ValueError('当前帧未检测到标定板（圆点板需完整露出 7×7=49 个点；ChArUco 需 ≥6 角点），请调整位置后重新识别')
            if split not in ('train', 'holdout'):
                raise ValueError('split must be train or holdout')
            if mode is not None:
                if mode not in ('eye_to_hand', 'eye_in_hand'):
                    raise ValueError('mode must be eye_to_hand or eye_in_hand')
                self.mode = mode
            coords = [float(x_mm), float(y_mm), float(z_mm),
                      float(roll_deg), float(pitch_deg), float(yaw_deg)]
            if not all(math.isfinite(v) for v in coords):
                raise ValueError('all pose coordinates must be finite numbers')

            sid = self.next_id
            self.next_id += 1
            frame_rel = None
            if self._last_raw_jpeg:
                try:
                    fdir = self._session_dir() / 'frames'
                    fdir.mkdir(parents=True, exist_ok=True)
                    fname = f'sample_{sid:03d}.jpg'
                    (fdir / fname).write_bytes(self._last_raw_jpeg)
                    frame_rel = f'frames/{fname}'
                except OSError:
                    frame_rel = None

            row = {
                'id': sid,
                'split': split,
                'mode': self.mode,
                'frame_id': det.get('frame_id'),
                'corners': det['corners'],
                'rms_px': det['rms_px'],
                'gamma': det['gamma'],
                'board_type': det.get('board_type', self.board_type),
                'pitch_mm': det.get('pitch_mm'),
                'square_mm': det.get('square_mm'),
                'cam_tvec_mm': list(det['tvec_mm']),
                'cam_rvec': list(det['rvec']),
                'T_board2cam': det['T_board2cam'],
                'base_xyz_mm': [round(coords[0], 3), round(coords[1], 3), round(coords[2], 3)],
                'gripper_rpy_deg': [round(coords[3], 3), round(coords[4], 3), round(coords[5], 3)],
                'T_gripper2base': _pose6_to_matrix(*coords).tolist(),
                'note': str(note or '')[:120],
                'frame_file': frame_rel,
                'timestamp_utc': datetime.now(timezone.utc).isoformat(),
            }
            self.samples.append(row)
            self._persist()
            return {'sample': row, 'state': self.state()}

    def toggle_split(self, sample_id):
        with self._lock:
            sid = int(sample_id)
            for row in self.samples:
                if row['id'] == sid:
                    row['split'] = 'holdout' if row['split'] == 'train' else 'train'
                    self._persist()
                    return self.state()
            raise ValueError(f'sample {sid} not found')

    def delete_sample(self, sample_id):
        with self._lock:
            sid = int(sample_id)
            before = len(self.samples)
            self.samples = [r for r in self.samples if r['id'] != sid]
            if len(self.samples) == before:
                raise ValueError(f'sample {sid} not found')
            self._persist()
            return self.state()

    def reset_session(self, *, mode=None):
        with self._lock:
            if mode in ('eye_to_hand', 'eye_in_hand'):
                self.mode = mode
            self.session_id = datetime.now(timezone.utc).strftime('he_%Y%m%dT%H%M%SZ')
            self.samples = []
            self.next_id = 1
            self.latest_result = None
            self._persist()
            return self.state()

    def solve(self, *, mode=None):
        with self._lock:
            use_mode = mode or self.mode
            if use_mode not in ('eye_to_hand', 'eye_in_hand'):
                raise ValueError('mode must be eye_to_hand or eye_in_hand')
            self.mode = use_mode

            train_rows = [s for s in self.samples if s.get('split') == 'train']
            hold_rows = [s for s in self.samples if s.get('split') == 'holdout']

            if use_mode == 'eye_to_hand':
                if len(train_rows) < 3:
                    raise ValueError('固定相机标定至少需要 3 组 train 样本（建议 6–10 组非共线位置）')
                cam_train = [r['cam_tvec_mm'] for r in train_rows]
                base_train = [r['base_xyz_mm'] for r in train_rows]
                T = solve_rigid_transform_mm(cam_train, base_train)

                def _err_list(rows):
                    out = []
                    for r in rows:
                        p = np.asarray(r['cam_tvec_mm'], dtype=np.float64)
                        q = np.asarray(r['base_xyz_mm'], dtype=np.float64)
                        pred = T[:3, :3] @ p + T[:3, 3]
                        err = float(np.linalg.norm(pred - q))
                        out.append({'id': r['id'], 'err_mm': round(err, 3),
                                    'pred_base_mm': [round(float(v), 2) for v in pred]})
                    return out

                train_errs = _err_list(train_rows)
                train_vals = [e['err_mm'] for e in train_errs]
                hold_gate = None
                hold_errs = []
                if len(hold_rows) >= 3:
                    hold_gate = evaluate_base_frame_accuracy(
                        T,
                        [r['cam_tvec_mm'] for r in hold_rows],
                        [r['base_xyz_mm'] for r in hold_rows],
                        max_median_mm=MAX_MEDIAN_ERR_MM,
                        max_worst_mm=MAX_WORST_ERR_MM,
                    )
                    hold_errs = _err_list(hold_rows)
                elif hold_rows:
                    hold_errs = _err_list(hold_rows)

                result = {
                    'schema': 'c26-hand-eye-result-v1',
                    'mode': 'eye_to_hand',
                    'session_id': self.session_id,
                    'solved_at_utc': datetime.now(timezone.utc).isoformat(),
                    'image_size': [640, 480],
                    'square_mm': self.square_mm,
                    'train_count': len(train_rows),
                    'holdout_count': len(hold_rows),
                    'T_cam2base_mm': T.tolist(),
                    'translation_mm': [round(float(v), 3) for v in T[:3, 3]],
                    'euler_xyz_deg': _rot_to_euler_xyz_deg(T[:3, :3]),
                    'train_fit': {
                        'median_err_mm': round(float(np.median(train_vals)), 3),
                        'max_err_mm': round(float(np.max(train_vals)), 3),
                        'per_sample': train_errs,
                    },
                    'holdout_gate': hold_gate,
                    'holdout_per_sample': hold_errs,
                    'holdout_note': (
                        None if hold_gate is not None
                        else '再采集至少 3 组独立验收样本 (holdout) 即可触发 2–3 mm 自动放行门禁'
                    ),
                    'motion_enabled': False,
                    'hardware_io': False,
                }
            else:
                if len(train_rows) < 4:
                    raise ValueError('眼在手上 Tsai-Lenz 标定至少需要 4 组不同旋转姿态的 train 样本（建议 8–12 组）')
                G_list = [np.asarray(r['T_gripper2base'], dtype=np.float64) for r in train_rows]
                C_list = [np.asarray(r['T_board2cam'], dtype=np.float64) for r in train_rows]
                X = solve_hand_eye_tsai(G_list, C_list)

                # Evaluate AX = XB pairwise consistency across adjacent pose pairs
                trans_errs, rot_errs = [], []
                for i in range(len(G_list) - 1):
                    A = _invert_se3(G_list[i]) @ G_list[i + 1]
                    B = C_list[i] @ _invert_se3(C_list[i + 1])
                    AX = A @ X
                    XB = X @ B
                    trans_errs.append(float(np.linalg.norm(AX[:3, 3] - XB[:3, 3])))
                    rot_errs.append(_rot_angle_deg(AX[:3, :3].T @ XB[:3, :3]))

                result = {
                    'schema': 'c26-hand-eye-result-v1',
                    'mode': 'eye_in_hand',
                    'session_id': self.session_id,
                    'solved_at_utc': datetime.now(timezone.utc).isoformat(),
                    'image_size': [640, 480],
                    'square_mm': self.square_mm,
                    'train_count': len(train_rows),
                    'T_cam2gripper_mm': X.tolist(),
                    'translation_mm': [round(float(v), 3) for v in X[:3, 3]],
                    'euler_xyz_deg': _rot_to_euler_xyz_deg(X[:3, :3]),
                    'ax_xb_consistency': {
                        'pairs': len(trans_errs),
                        'median_trans_err_mm': round(float(np.median(trans_errs)), 3),
                        'max_trans_err_mm': round(float(np.max(trans_errs)), 3),
                        'median_rot_err_deg': round(float(np.median(rot_errs)), 3),
                        'max_rot_err_deg': round(float(np.max(rot_errs)), 3),
                    },
                    'motion_enabled': False,
                    'hardware_io': False,
                }

            self.latest_result = result
            self._persist()
            return result
