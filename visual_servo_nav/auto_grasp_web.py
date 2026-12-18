"""Supervised web console for C26 autonomous search -> orbit -> grasp (127.0.0.1:8099).

Strictly loopback-only and fail-closed on startup:
  * Starts idle and locked (zero serial I/O, zero motor/servo writes).
  * Stage 1 (``dry_run``): pulls live frames from 8092 + detections from 8098 and
    runs the full state machine + Scheme-3 orbit/grasp math without touching
    /dev/ttyUSB0.
  * Stage 2/3 (``align_only``) & Stage 4 (``full_grasp``): require onsite operator
    confirmation, 8095 locked (port free), calibrated chassis config
    (``calibrated: true``), and (for ``full_grasp``) persisted gripper calibration.
  * Sticky red E-stop button and Esc key immediately halt the worker, send
    zero wheels + ``$DST!``, and release /dev/ttyUSB0.
"""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import threading
import time
from urllib.parse import parse_qs, urlparse
from urllib.request import ProxyHandler, Request, build_opener

import cv2
import numpy as np

from calibration.arm_hand_eye_tool import (
    DEFAULT_EYE_IN_HAND,
    DEFAULT_INTRINSICS,
    EyeInHandKinematics,
    load_eye_in_hand_calibration,
    load_intrinsics_640,
    validate_gripper_calibration,
)
from visual_servo_nav.arm_executor import ArmExecutor, build_servo_config
from visual_servo_nav.auto_grasp_controller import (
    AutoGraspConfig,
    AutoGraspController,
    AutoGraspState,
    GRIPPER_CHANNEL,
)
from visual_servo_nav.config import load_config
from visual_servo_nav.cube_yaw_estimator import (
    ALIGN_POSE_PWMS,
    DEFAULT_DETECTOR_URL,
    SEARCH_POSE_PWMS,
    analyze_cube_scene,
)
from visual_servo_nav.hand_eye_bridge import (
    DEFAULT_SERVO_CALIBRATION_PATH,
    HandEyeGraspBridge,
)
from visual_servo_nav.mission_kpi import (
    CSV_FIELDS,
    DEFAULT_KPI_LOG_PATH,
    TERMINAL_STATES,
    MissionKpiStore,
)

DEFAULT_CALIB_CHASSIS_CONFIG = Path('/home/zh3/c26_deploy/visual_servo_config_calibrated.json')
DEFAULT_STM32_BY_ID = '/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0'
WHEEL_BASE, TRACK_WIDTH, MAX_SPEED = 0.225, 0.205, 0.30


def _loopback_opener():
    return build_opener(ProxyHandler({})).open


def make_8092_frame_source(camera_base='http://127.0.0.1:8092', *, timeout_s=2.0):
    """Return a callable yielding ``{'bgr', 'frame_id', 'age_s'}`` from Pi 8092 bridge."""
    opener = _loopback_opener()
    base = camera_base.rstrip('/')

    def _fetch():
        with opener(Request(f'{base}/status'), timeout=timeout_s) as r:
            st = json.loads(r.read().decode('utf-8'))
        with opener(Request(f'{base}/frame'), timeout=timeout_s) as r:
            jpg = r.read()
        arr = np.frombuffer(jpg, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError('8092 returned undecodable JPEG frame')
        return {
            'bgr': bgr,
            'frame_id': st.get('frame_id'),
            'age_s': float(st.get('frame_age_s', 0.0) or 0.0),
            'rotation_degrees': st.get('rotation_degrees'),
        }

    return _fetch


def _check_8095_locked(url='http://127.0.0.1:8095/healthz'):
    opener = _loopback_opener()
    try:
        with opener(Request(url), timeout=1.5) as r:
            hz = json.loads(r.read().decode('utf-8'))
    except Exception:  # noqa: BLE001 - 8095 not running means port is not held by it
        return True, None
    if hz.get('unlocked'):
        return False, '8095 机械臂页面当前处于解锁状态并占用串口，请先在 8095 点「急停锁停」释放 /dev/ttyUSB0'
    return True, None


def _open_armed_hardware_link(port, servo_config, *, arm_timeout_s=1.2):
    """Open verified STM32 port using 8095's glitch-free DTR/RTS=False opener, arm, and return link."""
    import os
    import serial
    from c26_isaac.control_link import MotionLink

    # Mirror 8095 real_hardware_opener: disable HUPCL and keep DTR/RTS low so CH340
    # never triggers an unintended STM32 reset glitch when opening the port.
    try:
        import termios
        fd = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        try:
            attrs = termios.tcgetattr(fd)
            attrs[2] = attrs[2] & ~termios.HUPCL
            termios.tcsetattr(fd, termios.TCSANOW, attrs)
        finally:
            os.close(fd)
    except Exception:  # noqa: BLE001
        pass

    wire = serial.Serial(port=None, baudrate=115200, timeout=0, write_timeout=0.2, exclusive=True)
    wire.dtr = False
    wire.rts = False
    wire.port = port
    last_open_err = None
    for attempt in range(3):
        try:
            wire.open()
            last_open_err = None
            break
        except OSError as exc:
            last_open_err = exc
            if attempt < 2:
                time.sleep(0.12)
    if last_open_err is not None:
        raise last_open_err

    link = MotionLink(
        wire,
        wheel_base=WHEEL_BASE,
        track_width=TRACK_WIDTH,
        max_speed=MAX_SPEED,
        servo_config=servo_config,
    )
    link.start()
    time.sleep(0.25)
    if not link.request_arm():
        _close_hardware_link(link)
        raise RuntimeError('STM32 拒绝 $C26ARM! 握手（请检查电源与急停状态）')
    deadline = time.monotonic() + arm_timeout_s
    while not link.armed:
        if time.monotonic() >= deadline:
            _close_hardware_link(link)
            raise RuntimeError('STM32 未在超时内回复 @C26:ARMED:1!（请检查 USB 连接）')
        time.sleep(0.02)
    link.submit_twist(0.0, 0.0, 0.0)
    return link


def _close_hardware_link(link):
    if link is None:
        return
    try:
        link.close()
    except Exception:  # noqa: BLE001
        pass
    wire = getattr(link, 'wire', None)
    if wire is not None:
        try:
            wire.close()
        except Exception:  # noqa: BLE001
            pass


class AutoGraspSessionManager:
    """Thread-safe coordinator owning at most one AutoGraspController mission."""

    def __init__(
        self,
        *,
        chassis_config_path=DEFAULT_CALIB_CHASSIS_CONFIG,
        servo_calibration_path=DEFAULT_SERVO_CALIBRATION_PATH,
        eye_in_hand_path=DEFAULT_EYE_IN_HAND,
        intrinsics_path=DEFAULT_INTRINSICS,
        serial_port=DEFAULT_STM32_BY_ID,
        camera_base='http://127.0.0.1:8092',
        detector_url=DEFAULT_DETECTOR_URL,
        frame_source=None,
        detector_fetch=None,
        link_factory=None,
        check_8095_fn=None,
        kpi_store=None,
        kpi_log_path=None,
        kpi_path=None,
    ):
        self.chassis_config_path = Path(chassis_config_path)
        self.servo_calibration_path = Path(servo_calibration_path)
        self.eye_in_hand_path = Path(eye_in_hand_path)
        self.intrinsics_path = Path(intrinsics_path)
        self.serial_port = str(serial_port)
        self.camera_base = camera_base
        self.detector_url = detector_url
        self._frame_source = frame_source or make_8092_frame_source(camera_base)
        self._detector_fetch = detector_fetch
        self._link_factory = link_factory
        self._check_8095 = check_8095_fn or _check_8095_locked

        self._lock = threading.RLock()
        self._worker = None
        self._controller: AutoGraspController | None = None
        self._active_link = None
        self._last_snapshot = None
        self._last_preview_jpeg = None
        self._last_error = None
        self._running = False
        self._busy_manual = False
        self._motion_enabled = False
        self._serial_lock = threading.Lock()
        self._manual_abort = threading.Event()
        self._manual_pwms = {0: 1500, 1: 1856, 2: 2100, 3: 900, 5: 1250}
        self._last_preview_info = None
        self._last_live_at = -1e9
        self._last_live_key = None
        self._cached_bridge = None
        self._cached_servo_sig = None
        self._cached_chassis = (None, None)
        self._cached_chassis_sig = None
        self._cached_8095 = (True, None)
        self._cached_8095_at = -1e9
        self._preview_lock = threading.Lock()
        self._kpi_lock = threading.RLock()
        self._mission_counter = 0
        self._active_run = None
        self._last_kpi_error = None
        if kpi_store is not None:
            self.kpi_store = kpi_store
        elif kpi_log_path is not None or kpi_path is not None:
            self.kpi_store = MissionKpiStore(
                kpi_log_path if kpi_log_path is not None else kpi_path)
        else:
            env_kpi_path = (
                os.environ.get('C26_MISSION_KPI_LOG')
                or os.environ.get('C26_KPI_LOG_PATH')
            )
            # Direct construction stays hermetic; main() passes the persistent
            # --kpi-log path (DEFAULT_KPI_LOG_PATH) for the 8099 service.
            self.kpi_store = (
                MissionKpiStore(env_kpi_path)
                if env_kpi_path else MissionKpiStore.in_memory()
            )
        self.kpi = self.kpi_store
        self._kpi_brief_cache = self._empty_kpi_brief()
        self._refresh_kpi_brief_cache()

        calib = load_eye_in_hand_calibration(self.eye_in_hand_path, require_passed=True)
        intr = load_intrinsics_640(self.intrinsics_path)
        self.kin = EyeInHandKinematics(calib=calib, intrinsics=intr)

    @staticmethod
    def _empty_kpi_brief():
        return {
            'total_runs': 0,
            'real_runs': 0,
            'success_count': 0,
            'success_rate': 0.0,
            'avg_duration_s': 0.0,
            'avg_retries': 0.0,
            'solver_breakdown': {},
        }

    @staticmethod
    def _empty_kpi_summary():
        summary = AutoGraspSessionManager._empty_kpi_brief()
        summary['recent_runs'] = []
        return summary

    @classmethod
    def _brief_from_summary(cls, summary):
        brief = cls._empty_kpi_brief()
        if isinstance(summary, dict):
            for key in ('total_runs', 'real_runs', 'success_count'):
                try:
                    brief[key] = max(0, int(summary.get(key, 0) or 0))
                except (TypeError, ValueError):
                    brief[key] = 0
            for key in ('success_rate', 'avg_duration_s', 'avg_retries'):
                val = summary.get(key, 0.0)
                try:
                    val = float(val)
                except (TypeError, ValueError):
                    val = 0.0
                brief[key] = val if isinstance(val, (int, float)) and math.isfinite(val) else 0.0
            sb = summary.get('solver_breakdown')
            if isinstance(sb, dict):
                brief['solver_breakdown'] = {
                    str(k): int(v) for k, v in sb.items()
                    if isinstance(v, (int, float)) and not isinstance(v, bool)
                }
        return brief

    def _refresh_kpi_brief_cache(self):
        try:
            summary = self.kpi_store.summary(limit=0)
            brief = self._brief_from_summary(summary)
        except Exception as exc:  # noqa: BLE001 - blackbox must never break control
            self._last_kpi_error = str(exc)
            brief = self._empty_kpi_brief()
        with self._kpi_lock:
            self._kpi_brief_cache = brief
        return brief

    def kpi_brief(self):
        with self._kpi_lock:
            brief = dict(self._kpi_brief_cache)
        brief['solver_breakdown'] = dict(brief.get('solver_breakdown') or {})
        return brief

    def kpi_summary(self, limit=15):
        try:
            limit_int = int(limit)
        except (TypeError, ValueError):
            limit_int = 15
        limit_int = max(0, min(limit_int, 200))
        try:
            summary = self.kpi_store.summary(limit=limit_int)
            if not isinstance(summary, dict):
                summary = self._empty_kpi_summary()
        except Exception as exc:  # noqa: BLE001
            self._last_kpi_error = str(exc)
            summary = self._empty_kpi_summary()
        with self._kpi_lock:
            self._kpi_brief_cache = self._brief_from_summary(summary)
        return summary

    get_kpi_summary = kpi_summary

    def kpi_export_csv_bytes(self):
        try:
            if hasattr(self.kpi_store, 'export_csv_bytes'):
                raw = self.kpi_store.export_csv_bytes()
            else:
                raw = self.kpi_store.export_csv().encode('utf-8')
            if not isinstance(raw, (bytes, bytearray)):
                raw = str(raw).encode('utf-8')
            return bytes(raw)
        except Exception as exc:  # noqa: BLE001
            self._last_kpi_error = str(exc)
            return (','.join(CSV_FIELDS) + '\n').encode('utf-8')

    def kpi_export_csv(self):
        return self.kpi_export_csv_bytes()

    export_kpi_csv = kpi_export_csv_bytes
    kpi_csv = kpi_export_csv_bytes

    def _next_mission_id(self):
        with self._kpi_lock:
            self._mission_counter += 1
            return self._mission_counter

    @staticmethod
    def _instrument_controller_for_kpi(ctrl, run_ctx):
        step_fn = getattr(ctrl, 'step', None)
        if not callable(step_fn):
            return

        def _observed_step(*args, **kwargs):
            result = step_fn(*args, **kwargs)
            try:
                if bool(getattr(ctrl, 'orbiting', False)):
                    run_ctx['orbit_used'] = True
                detail = str(getattr(ctrl, 'last_detail', '') or '')
                if 'orbit' in detail.lower():
                    run_ctx['orbit_used'] = True
                grasp_xy = getattr(ctrl, 'last_grasp_xy_mm', None)
                if isinstance(grasp_xy, (list, tuple)) and len(grasp_xy) >= 2:
                    if run_ctx.get('grasp_xy_mm') is None:
                        run_ctx['grasp_xy_mm'] = [grasp_xy[0], grasp_xy[1]]
                    if run_ctx.get('theta_deg') is None:
                        scene = getattr(ctrl, 'last_scene', None)
                        best = scene.get('best') if isinstance(scene, dict) else None
                        if isinstance(best, dict) and best.get('theta_deg') is not None:
                            run_ctx['theta_deg'] = best.get('theta_deg')
            except Exception:  # noqa: BLE001
                pass
            return result

        try:
            ctrl.step = _observed_step
        except Exception:  # noqa: BLE001
            pass

    def _enrich_kpi_snapshot(self, run_ctx, snapshot):
        enriched = dict(snapshot)
        ctrl = run_ctx.get('controller')
        cfg = getattr(ctrl, 'config', None) or run_ctx.get('config')
        if cfg is not None:
            for key in ('mode', 'color', 'solver'):
                if not enriched.get(key):
                    val = getattr(cfg, key, None)
                    if val is not None:
                        enriched[key] = val
        if enriched.get('fault_reason') is None and ctrl is not None:
            fr = getattr(ctrl, 'fault_reason', None)
            if fr is not None:
                enriched['fault_reason'] = fr

        history = enriched.get('history')
        last_t = None
        if isinstance(history, list):
            for row in history:
                if not isinstance(row, dict):
                    continue
                val = row.get('t')
                if isinstance(val, bool) or not isinstance(val, (int, float)):
                    continue
                if val == val and val >= 0.0:
                    last_t = float(val) if last_t is None else max(last_t, float(val))
        if enriched.get('total_duration_s') is None:
            try:
                started = time.monotonic()
                elapsed_wall = max(0.0, started - float(run_ctx.get('started_monotonic', started)))
            except Exception:  # noqa: BLE001
                elapsed_wall = 0.0
            total = max(last_t or 0.0, elapsed_wall)
            enriched['total_duration_s'] = round(total, 3)

        if enriched.get('grasp_xy_mm') is None:
            grasp_xy = run_ctx.get('grasp_xy_mm')
            if grasp_xy is None and ctrl is not None:
                grasp_xy = getattr(ctrl, 'last_grasp_xy_mm', None)
            if grasp_xy is not None:
                enriched['grasp_xy_mm'] = grasp_xy
        if enriched.get('theta_deg') is None:
            theta = run_ctx.get('theta_deg')
            if theta is None and ctrl is not None:
                scene = getattr(ctrl, 'last_scene', None)
                best = scene.get('best') if isinstance(scene, dict) else None
                if isinstance(best, dict):
                    theta = best.get('theta_deg')
            if theta is not None:
                enriched['theta_deg'] = theta
        if 'orbit_used' not in enriched:
            orbit_used = bool(run_ctx.get('orbit_used'))
            if ctrl is not None:
                attr_orbit = getattr(ctrl, 'orbit_used', None)
                if attr_orbit is not None:
                    orbit_used = bool(attr_orbit) or orbit_used
                if 'orbit' in str(getattr(ctrl, 'last_detail', '') or '').lower():
                    orbit_used = True
            enriched['orbit_used'] = orbit_used
        if enriched.get('grasp_x_offset_mm') is None:
            val = getattr(cfg, 'grasp_x_offset_mm', 0.0) if cfg is not None else 0.0
            enriched['grasp_x_offset_mm'] = 0.0 if val is None else val
        if enriched.get('grasp_y_offset_mm') is None:
            val = getattr(cfg, 'grasp_y_offset_mm', 0.0) if cfg is not None else 0.0
            enriched['grasp_y_offset_mm'] = 0.0 if val is None else val
        if enriched.get('final_odometry') is None and enriched.get('odometry') is None:
            odom = getattr(ctrl, 'odometry', None) if ctrl is not None else None
            if odom is not None and hasattr(odom, 'pose'):
                try:
                    enriched['final_odometry'] = odom.pose()
                except Exception:  # noqa: BLE001
                    pass
        if enriched.get('last_verify') is None and ctrl is not None:
            verify = getattr(ctrl, 'last_verify', None)
            if verify is not None:
                enriched['last_verify'] = verify
        return enriched

    def _log_terminal_run(self, run_ctx, snapshot, *, force=False):
        try:
            if not isinstance(run_ctx, dict) or not isinstance(snapshot, dict):
                return None
            state = str(snapshot.get('state') or '')
            if not force and state not in TERMINAL_STATES:
                return None
            with self._kpi_lock:
                if run_ctx.get('logged'):
                    return None
                run_ctx['logged'] = True
            try:
                payload = self._enrich_kpi_snapshot(run_ctx, snapshot)
                rec = self.kpi_store.record(payload)
            except Exception as exc:  # noqa: BLE001
                self._last_kpi_error = str(exc)
                rec = None
            self._refresh_kpi_brief_cache()
            return rec
        except Exception as exc:  # noqa: BLE001
            self._last_kpi_error = str(exc)
            return None

    @staticmethod
    def _file_sig(path: Path):
        try:
            st = path.stat()
            return (True, st.st_mtime_ns, st.st_size)
        except OSError:
            return (False, 0, 0)

    def _load_runtime_deps(self, *, force_reload=False):
        with self._lock:
            s_sig = self._file_sig(self.servo_calibration_path)
            if force_reload or self._cached_bridge is None or s_sig != self._cached_servo_sig:
                self._cached_bridge = HandEyeGraspBridge(
                    kin=self.kin,
                    servo_calibration_path=self.servo_calibration_path,
                )
                self._cached_servo_sig = s_sig
            c_sig = self._file_sig(self.chassis_config_path)
            if force_reload or c_sig != self._cached_chassis_sig:
                chassis_cfg = None
                chassis_err = None
                if self.chassis_config_path.is_file():
                    try:
                        chassis_cfg = load_config(self.chassis_config_path)
                    except Exception as exc:  # noqa: BLE001
                        chassis_err = str(exc)
                else:
                    chassis_err = f'missing {self.chassis_config_path}'
                self._cached_chassis = (chassis_cfg, chassis_err)
                self._cached_chassis_sig = c_sig
            return self._cached_bridge, self._cached_chassis[0], self._cached_chassis[1]

    def _check_8095_cached(self, *, fresh=False):
        now = time.monotonic()
        if (not fresh) and (now - self._cached_8095_at) < 1.5:
            return self._cached_8095
        res = self._check_8095()
        self._cached_8095 = res
        self._cached_8095_at = now
        return res

    def healthz(self):
        with self._lock:
            return {
                'ok': True,
                'port': 8099,
                'running': bool(self._running),
                'motion_enabled': bool(self._motion_enabled),
                'unlocked': bool(self._running and self._motion_enabled),
            }

    def status(self):
        bridge, chassis_cfg, chassis_err = self._load_runtime_deps()
        ok8095, msg8095 = self._check_8095_cached(fresh=False)
        kpi_brief = self.kpi_brief()
        with self._lock:
            snap = self._controller.snapshot() if self._controller is not None else self._last_snapshot
            return {
                'running': bool(self._running),
                'busy': bool(self._running or self._busy_manual),
                'motion_enabled': bool(self._motion_enabled),
                'last_error': self._last_error,
                'live_preview': self._last_preview_info,
                'readiness': {
                    'chassis_config_path': str(self.chassis_config_path),
                    'chassis_calibrated': bool(chassis_cfg and chassis_cfg.calibrated),
                    'chassis_signs': None if chassis_cfg is None else {
                        'vx': chassis_cfg.vx_sign,
                        'vy': chassis_cfg.vy_sign,
                        'omega': chassis_cfg.omega_sign,
                    },
                    'chassis_error': chassis_err,
                    'gripper_calibrated': bool(bridge.gripper_calibrated),
                    'gripper_source': bridge.gripper_source,
                    'gripper': dict(bridge.gripper_cfg),
                    'port_8095_locked': ok8095,
                    'port_8095_msg': msg8095,
                    'serial_port': self.serial_port,
                    'search_pose_pwms': dict(SEARCH_POSE_PWMS),
                    'align_pose_pwms': dict(ALIGN_POSE_PWMS),
                    'manual_pwms': dict(self._manual_pwms),
                },
                'kpi': kpi_brief,
                'mission': snap,
            }

    def preview_jpeg(self):
        with self._lock:
            if self._controller is not None:
                jpg = self._controller.overlay_jpeg()
                if jpg:
                    return jpg
            return self._last_preview_jpeg

    def preview_once(self, *, color='any', pose_name='align', allow_hsv_fallback=False,
                     orbit_trigger_deg=10.0):
        """Strictly read-only one-shot preview (never opens /dev/ttyUSB0)."""
        if pose_name == 'search':
            pose = dict(SEARCH_POSE_PWMS)
        elif pose_name == 'current':
            with self._lock:
                pose = {k: int(self._manual_pwms.get(k, ALIGN_POSE_PWMS[k])) for k in (0, 1, 2, 3)}
        else:
            pose = dict(ALIGN_POSE_PWMS)
        with self._preview_lock:
            frame = self._frame_source()
            bgr = frame['bgr']
            h, w = bgr.shape[:2]
            scene = analyze_cube_scene(
                bgr,
                pose,
                self.kin,
                fetch=self._detector_fetch,
                url=self.detector_url,
                model='grasp320',
                color=color,
                allow_hsv_fallback=bool(allow_hsv_fallback),
                image_size=(w, h),
                object_height_mm=30.0,
                orbit_trigger_deg=float(orbit_trigger_deg),
            )
            ok, enc = cv2.imencode('.jpg', scene['overlay_bgr'], [int(cv2.IMWRITE_JPEG_QUALITY), 68])
            info = {
                'frame_id': frame.get('frame_id'),
                'pose_name': pose_name,
                'cube_count': len(scene['cubes']),
                'best': None if scene['best'] is None else {
                    'color': scene['best'].get('color'),
                    'center_xy_mm': scene['best'].get('center_xy_mm'),
                    'theta_deg': scene['best'].get('theta_deg'),
                    'yaw_confident': scene['best'].get('yaw_confident'),
                },
            }
            if ok:
                with self._lock:
                    self._last_preview_jpeg = enc.tobytes()
                    self._last_preview_info = info
        return {
            'ok': True,
            'motion_enabled': False,
            'pose_name': pose_name,
            'frame_id': frame.get('frame_id'),
            'frame_age_s': frame.get('age_s'),
            'detector': scene['detector'],
            'best': scene['best'],
            'cubes': scene['cubes'],
        }

    def live_jpeg(self, *, color='any', pose_name='align', orbit_trigger_deg=10.0):
        """Single-round-trip read-only live JPEG + cube info for smooth browser streaming."""
        if self._running:
            jpg = self.preview_jpeg()
            return jpg, {'running': True}
        key = (str(color), str(pose_name), round(float(orbit_trigger_deg), 1))
        now = time.monotonic()
        with self._lock:
            if (self._last_preview_jpeg is not None
                    and self._last_live_key == key
                    and (now - self._last_live_at) < 0.15):
                return self._last_preview_jpeg, dict(self._last_preview_info or {})
        self.preview_once(
            color=color,
            pose_name=pose_name,
            orbit_trigger_deg=orbit_trigger_deg,
        )
        with self._lock:
            self._last_live_at = time.monotonic()
            self._last_live_key = key
            return self._last_preview_jpeg, dict(self._last_preview_info or {})

    def start_mission(self, body: dict):
        with self._lock:
            if self._running or self._busy_manual:
                raise ValueError('已有任务或机械臂动作正在执行，请稍候或先急停')

        mode = str(body.get('mode', 'dry_run'))
        color = str(body.get('color', 'any'))
        solver = str(body.get('solver', 'analytic_ik'))
        preferred_pitch_deg = float(body.get('preferred_pitch_deg', 180.0))
        grasp_x_offset_mm = float(body.get('grasp_x_offset_mm', 0.0))
        grasp_y_offset_mm = float(body.get('grasp_y_offset_mm', 0.0))
        orbit_trigger_deg = float(body.get('orbit_trigger_deg', 10.0))
        orbit_exit_deg = float(body.get('orbit_exit_deg', 7.0))
        onsite = body.get('onsite_confirmed') is True
        allow_no_lidar = bool(body.get('allow_no_lidar', True))
        allow_hsv_fallback = bool(body.get('allow_hsv_fallback', False))
        require_gripper_calibrated = bool(body.get('require_gripper_calibrated', True))
        return_to_drop = bool(body.get('return_to_drop', False))
        drop_x = float(body.get('drop_x_m', 0.0))
        drop_y = float(body.get('drop_y_m', 0.0))
        target_cubes = int(body.get('target_cubes', 1))
        max_steps = int(body.get('max_steps', 600))
        smart_search = body.get('smart_search', True)
        if type(smart_search) is not bool:
            raise ValueError('smart_search must be boolean (true/false)')

        if mode != 'dry_run' and not onsite:
            raise PermissionError('实机运行必须勾选“我已确认车周围安全且本人在现场监护”')

        cfg = AutoGraspConfig(
            color=color,
            mode=mode,
            solver=solver,
            preferred_pitch_deg=preferred_pitch_deg,
            grasp_x_offset_mm=grasp_x_offset_mm,
            grasp_y_offset_mm=grasp_y_offset_mm,
            orbit_trigger_deg=orbit_trigger_deg,
            orbit_exit_deg=orbit_exit_deg,
            allow_no_lidar=allow_no_lidar,
            allow_hsv_fallback=allow_hsv_fallback,
            require_gripper_calibrated=require_gripper_calibrated,
            return_to_drop=return_to_drop,
            drop_zone_xy_m=(drop_x, drop_y),
            target_cubes=target_cubes,
            smart_search=smart_search,
        )
        bridge, chassis_cfg, chassis_err = self._load_runtime_deps()
        signs = {'vx': 1, 'vy': 1, 'omega': 1}
        calibrated = False
        if chassis_cfg is not None:
            signs = {
                'vx': chassis_cfg.vx_sign,
                'vy': chassis_cfg.vy_sign,
                'omega': chassis_cfg.omega_sign,
            }
            calibrated = bool(chassis_cfg.calibrated)

        link = None
        arm = None
        acquired_serial = False
        if mode != 'dry_run':
            if not calibrated:
                raise ValueError(f'底盘标定配置无效或未标定：{chassis_err or "calibrated=false"}')
            if mode == 'full_grasp' and cfg.require_gripper_calibrated and not bridge.gripper_calibrated:
                raise ValueError(
                    '夹爪尚未标定落盘（当前为 default_fallback），'
                    '请先在 Tab ② 保存夹爪参数后再启动自动实抓')
            if not self._serial_lock.acquire(blocking=False):
                raise ValueError('上一条机械臂动作正在占用串口，请稍候 1 秒再启动')
            acquired_serial = True
            try:
                ok8095, msg8095 = self._check_8095_cached(fresh=True)
                if not ok8095:
                    raise PermissionError(msg8095)
                servo_cfg = build_servo_config(
                    self.kin.calib['servo_calibration'],
                    installation_id='c26-auto-grasp-8099',
                )
                if self._link_factory is not None:
                    link = self._link_factory(self.serial_port, servo_cfg)
                else:
                    link = _open_armed_hardware_link(self.serial_port, servo_cfg)
                arm = ArmExecutor(
                    link,
                    motion_enabled=True,
                    servo_config=servo_cfg,
                    reinforce_delay_s=0.22,
                )
            except Exception:
                _close_hardware_link(link)
                self._serial_lock.release()
                raise

        try:
            ctrl = AutoGraspController(
                config=cfg,
                kin=self.kin,
                bridge=bridge,
                frame_source=self._frame_source,
                detector_fetch=self._detector_fetch,
                detector_url=self.detector_url,
                chassis_signs=signs,
                chassis_calibrated=calibrated,
                link=link,
                arm=arm,
            )
        except Exception:
            _close_hardware_link(link)
            if acquired_serial:
                self._serial_lock.release()
            raise

        run_ctx = {
            'id': self._next_mission_id(),
            'controller': ctrl,
            'config': cfg,
            'started_monotonic': time.monotonic(),
            'logged': False,
            'orbit_used': False,
            'grasp_xy_mm': None,
            'theta_deg': None,
        }
        self._instrument_controller_for_kpi(ctrl, run_ctx)

        def _worker():
            run_snapshot = None
            try:
                snap = ctrl.run(max_steps=max_steps)
                run_snapshot = snap
                with self._lock:
                    self._last_snapshot = snap
                    jpg = ctrl.overlay_jpeg()
                    if jpg:
                        self._last_preview_jpeg = jpg
                self._log_terminal_run(run_ctx, snap)
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    self._last_error = str(exc)
                try:
                    snap = run_snapshot if run_snapshot is not None else ctrl.snapshot()
                    if isinstance(snap, dict) and snap.get('state') not in TERMINAL_STATES:
                        snap = dict(snap)
                        snap['state'] = 'FAULT_STOP'
                        snap['terminal'] = True
                        snap['fault_reason'] = (
                            snap.get('fault_reason') or f'worker_exception:{exc}'
                        )
                    self._log_terminal_run(run_ctx, snap, force=True)
                except Exception:  # noqa: BLE001
                    pass
            finally:
                _close_hardware_link(link)
                with self._lock:
                    self._active_link = None
                    self._running = False
                    self._motion_enabled = False
                with self._kpi_lock:
                    if self._active_run is run_ctx:
                        self._active_run = None
                if acquired_serial:
                    try:
                        self._serial_lock.release()
                    except RuntimeError:
                        pass

        with self._kpi_lock:
            self._active_run = run_ctx
        with self._lock:
            self._controller = ctrl
            self._active_link = link
            self._last_error = None
            self._running = True
            self._motion_enabled = mode != 'dry_run'
            t = threading.Thread(target=_worker, daemon=True, name='c26-auto-grasp-worker')
            self._worker = t
            t.start()
        return self.status()

    def _hold_zero_wheels_until(self, link, duration_s: float):
        """Feed zero-wheel keepalive while a supervised manual servo move finishes."""
        end = time.monotonic() + float(duration_s)
        while time.monotonic() < end and not self._manual_abort.is_set():
            try:
                link.submit_twist(0.0, 0.0, 0.0)
            except Exception:  # noqa: BLE001
                break
            time.sleep(0.08)

    def release_gripper(self, *, onsite_confirmed=False):
        """Supervised single action: open gripper to release a held cube, then lock."""
        if onsite_confirmed is not True:
            raise PermissionError('松爪释放必须勾选现场安全确认')
        with self._lock:
            if self._running or self._busy_manual:
                raise ValueError('任务或机械臂动作执行中，请等 1–2 秒完成后再试')
        if not self._serial_lock.acquire(blocking=False):
            raise ValueError('上一条机械臂动作正在占用串口，请稍候 1 秒再试')
        link = None
        try:
            self._manual_abort.clear()
            with self._lock:
                self._busy_manual = True
            ok8095, msg8095 = self._check_8095_cached(fresh=True)
            if not ok8095:
                raise PermissionError(msg8095)
            bridge, _, _ = self._load_runtime_deps()
            open_pwm = int(bridge.gripper_cfg['open_pwm'])
            servo_cfg = build_servo_config(
                self.kin.calib['servo_calibration'],
                installation_id='c26-auto-grasp-release',
            )
            link = (
                self._link_factory(self.serial_port, servo_cfg)
                if self._link_factory is not None
                else _open_armed_hardware_link(self.serial_port, servo_cfg)
            )
            with self._lock:
                self._active_link = link
            try:
                arm = ArmExecutor(
                    link,
                    motion_enabled=True,
                    servo_config=servo_cfg,
                    reinforce_delay_s=0.22,
                )
                arm.execute_step('manual_release', {GRIPPER_CHANNEL: open_pwm}, 700)
                self._hold_zero_wheels_until(link, 0.80)
            finally:
                _close_hardware_link(link)
                with self._lock:
                    if self._active_link is link:
                        self._active_link = None
            with self._lock:
                self._manual_pwms[GRIPPER_CHANNEL] = open_pwm
            return {'ok': True, 'released': True, 'open_pwm': open_pwm}
        finally:
            with self._lock:
                self._busy_manual = False
            self._serial_lock.release()

    def reset_arm_pose(self, *, pose_name='search', onsite_confirmed=False):
        """Supervised single action: move arm back to initial SEARCH or ALIGN pose, then lock."""
        if onsite_confirmed is not True:
            raise PermissionError('机械臂回初始姿必须勾选现场安全确认')
        if pose_name not in ('search', 'align'):
            raise ValueError("pose_name 必须为 'search' 或 'align'")
        with self._lock:
            if self._running or self._busy_manual:
                raise ValueError('任务或机械臂动作执行中，请等 1–2 秒完成后再试')
        if not self._serial_lock.acquire(blocking=False):
            raise ValueError('上一条机械臂动作正在占用串口，请稍候 1 秒再试')
        link = None
        try:
            self._manual_abort.clear()
            with self._lock:
                self._busy_manual = True
            ok8095, msg8095 = self._check_8095_cached(fresh=True)
            if not ok8095:
                raise PermissionError(msg8095)
            bridge, _, _ = self._load_runtime_deps()
            open_pwm = int(bridge.gripper_cfg['open_pwm'])
            base_pose = SEARCH_POSE_PWMS if pose_name == 'search' else ALIGN_POSE_PWMS
            target_pwms = {int(ch): int(pwm) for ch, pwm in base_pose.items()}
            target_pwms[GRIPPER_CHANNEL] = open_pwm
            servo_cfg = build_servo_config(
                self.kin.calib['servo_calibration'],
                installation_id='c26-auto-grasp-reset',
            )
            link = (
                self._link_factory(self.serial_port, servo_cfg)
                if self._link_factory is not None
                else _open_armed_hardware_link(self.serial_port, servo_cfg)
            )
            with self._lock:
                self._active_link = link
            try:
                arm = ArmExecutor(
                    link,
                    motion_enabled=True,
                    servo_config=servo_cfg,
                    reinforce_delay_s=0.22,
                )
                arm.execute_step(f'manual_reset_{pose_name}', target_pwms, 1000)
                self._hold_zero_wheels_until(link, 1.10)
            finally:
                _close_hardware_link(link)
                with self._lock:
                    if self._active_link is link:
                        self._active_link = None
            with self._lock:
                self._manual_pwms.update(target_pwms)
            return {'ok': True, 'reset': True, 'pose_name': pose_name, 'pwms': target_pwms}
        finally:
            with self._lock:
                self._busy_manual = False
            self._serial_lock.release()

    def manual_jog(self, *, pwms: dict, duration_ms=1000, onsite_confirmed=False):
        """Supervised manual single/multi-axis servo move inside unified 8099 (excludes ID 4)."""
        if onsite_confirmed is not True:
            raise PermissionError('手动点动机械臂必须勾选现场安全确认')
        if not isinstance(pwms, dict) or not pwms:
            raise ValueError('pwms 不能为空')
        dur = int(duration_ms)
        if not (500 <= dur <= 3000):
            raise ValueError('duration_ms 必须在 500..3000 ms 内')
        clean = {}
        for ch_raw, pwm_raw in pwms.items():
            ch = int(ch_raw)
            pwm = int(pwm_raw)
            if ch == 4:
                raise ValueError('ID 4 (wrist_roll) 硬件已损坏并永久禁用，禁止发送')
            if ch not in (0, 1, 2, 3, 5):
                raise ValueError(f'无效舵机通道: {ch}')
            if not (900 <= pwm <= 2100):
                raise ValueError(f'通道 {ch} PWM={pwm} 超出安全软限位 [900, 2100]')
            clean[ch] = pwm
        with self._lock:
            if self._running or self._busy_manual:
                raise ValueError('任务或机械臂动作执行中，请等 1–2 秒完成后再试')
        if not self._serial_lock.acquire(blocking=False):
            raise ValueError('上一条机械臂动作正在占用串口，请稍候 1 秒再试')
        link = None
        try:
            self._manual_abort.clear()
            with self._lock:
                self._busy_manual = True
            ok8095, msg8095 = self._check_8095_cached(fresh=True)
            if not ok8095:
                raise PermissionError(msg8095)
            servo_cfg = build_servo_config(
                self.kin.calib['servo_calibration'],
                installation_id='c26-auto-grasp-manual-jog',
            )
            link = (
                self._link_factory(self.serial_port, servo_cfg)
                if self._link_factory is not None
                else _open_armed_hardware_link(self.serial_port, servo_cfg)
            )
            with self._lock:
                self._active_link = link
            try:
                arm = ArmExecutor(
                    link,
                    motion_enabled=True,
                    servo_config=servo_cfg,
                    reinforce_delay_s=0.22,
                )
                arm.execute_step('manual_jog', clean, dur)
                self._hold_zero_wheels_until(link, (dur / 1000.0) + 0.10)
            finally:
                _close_hardware_link(link)
                with self._lock:
                    if self._active_link is link:
                        self._active_link = None
            with self._lock:
                self._manual_pwms.update(clean)
            return {'ok': True, 'pwms': clean, 'duration_ms': dur, 'manual_pwms': dict(self._manual_pwms)}
        finally:
            with self._lock:
                self._busy_manual = False
            self._serial_lock.release()

    def save_gripper_cfg(self, *, open_pwm, close_pwm, tip_z_offset_mm):
        """Validate and persist gripper open/close PWM & tip offset to servo_calibration.json."""
        validated = validate_gripper_calibration({
            'open_pwm': int(open_pwm),
            'close_pwm': int(close_pwm),
            'tip_z_offset_mm': float(tip_z_offset_mm),
        })
        p = self.servo_calibration_path
        if p.is_file():
            data = json.loads(p.read_text(encoding='utf-8'))
        else:
            p.parent.mkdir(parents=True, exist_ok=True)
            data = {
                'schema': 'c26-arm-servo-calib-v1',
                'verified_by_operator': True,
                'channels': dict(self.kin.calib['servo_calibration']['channels']),
            }
        data['gripper'] = validated
        p.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        self._load_runtime_deps(force_reload=True)
        return {'ok': True, 'gripper': validated, 'path': str(p)}

    def read_stm32_diag(self):
        """Strictly read-only $C26DIAG! probe (never arms or moves anything)."""
        with self._lock:
            if self._running or self._busy_manual:
                raise ValueError('任务或机械臂动作执行中，请稍候再诊断串口')
        if not self._serial_lock.acquire(blocking=False):
            raise ValueError('串口正忙，请稍候 1 秒再试')
        try:
            ok8095, msg8095 = self._check_8095_cached(fresh=True)
            if not ok8095:
                raise PermissionError(msg8095)
            import serial
            w = serial.Serial(port=None, baudrate=115200, timeout=0.3, write_timeout=0.2, exclusive=True)
            w.dtr = False
            w.rts = False
            w.port = self.serial_port
            w.open()
            try:
                time.sleep(0.15)
                w.reset_input_buffer()
                w.write(b'$C26DIAG!')
                time.sleep(0.22)
                raw = w.read(512).decode('ascii', 'replace').strip()
            finally:
                w.close()
            return {'ok': True, 'reply': raw or '(empty)'}
        finally:
            self._serial_lock.release()

    def lock_8095(self, url='http://127.0.0.1:8095/api/estop'):
        """Send E-stop lock to legacy 8095 station so /dev/ttyUSB0 is immediately released."""
        opener = _loopback_opener()
        req = Request(url, data=b'{}', headers={'Content-Type': 'application/json'}, method='POST')
        try:
            with opener(req, timeout=2.0) as r:
                r.read()
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f'无法通知 8095 锁停：{exc}') from None
        self._check_8095_cached(fresh=True)
        return self.status()

    def estop(self):
        self._manual_abort.set()
        with self._lock:
            ctrl = self._controller
            link = self._active_link
        with self._kpi_lock:
            run_ctx = self._active_run
        if ctrl is not None:
            snap = ctrl.request_estop('operator_web_estop')
            with self._lock:
                self._last_snapshot = snap
            self._log_terminal_run(run_ctx, snap)
        _close_hardware_link(link)
        with self._lock:
            self._active_link = None
            self._running = False
            self._motion_enabled = False
        return self.status()


AutoGraspManager = AutoGraspSessionManager


HTML_PAGE = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>C26 · 一体化全自动抓取 + 手动机械臂控台 (8099)</title>
<style>
body{margin:0;padding:16px;background:#0b1117;color:#e6edf3;font-family:system-ui,-apple-system,sans-serif;max-width:1180px;margin:auto}
.estop-bar{position:sticky;top:0;z-index:20;background:#381214;border:2px solid #ff5c5c;border-radius:12px;padding:12px 16px;margin-bottom:14px;display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;box-shadow:0 6px 18px rgba(0,0,0,.45)}
.btn-estop{background:#ff3b3b;color:#fff;border:none;border-radius:8px;padding:10px 20px;font-size:1.05rem;font-weight:800;cursor:pointer}
.btn-estop:hover{background:#ff1f1f}
.tabs{display:flex;gap:8px;margin-bottom:12px;flex-wrap:wrap}
.tab-btn{background:#121b24;color:#93a8ba;border:1px solid #26384a;border-radius:10px;padding:9px 16px;font-weight:700;cursor:pointer}
.tab-btn.active{background:#1b3b36;color:#4be8b0;border-color:#2fd4a2}
.tab-pane{display:none}.tab-pane.active{display:block}
.slider-row{display:grid;grid-template-columns:130px 1fr 72px 68px;gap:8px;align-items:center;margin:8px 0;font-size:.88rem}
.grid{display:grid;grid-template-columns:1.2fr 1fr;gap:14px;align-items:start}
@media(max-width:920px){.grid{grid-template-columns:1fr}}
.card{background:#121b24;border:1px solid #26384a;border-radius:12px;padding:14px 16px;margin-bottom:14px}
.row{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
button{background:#1d2b38;color:#e6edf3;border:1px solid #355068;border-radius:8px;padding:8px 14px;cursor:pointer;font-weight:600}
button:hover{background:#273a4c}
button.primary{background:#2fd4a2;color:#082019;border-color:#2fd4a2}
button.warn{background:#f59e0b;color:#1b1202;border-color:#f59e0b}
button:disabled{opacity:.45;cursor:not-allowed}
select,input{background:#0b1117;color:#e6edf3;border:1px solid #355068;border-radius:6px;padding:6px 8px}
.mono{font-family:ui-monospace,monospace}
.badge{display:inline-block;padding:3px 9px;border-radius:999px;font-size:.8rem;font-weight:700;background:#1f2f3f}
.badge.ok{background:#103828;color:#4be8b0}
.badge.bad{background:#3c1618;color:#ff8a8a}
.badge.warn{background:#3b2c10;color:#ffd166}
img.frame{width:100%;aspect-ratio:4/3;object-fit:contain;background:#070b10;border-radius:8px;border:1px solid #26384a}
canvas#tactical-map{width:100%;height:auto;display:block;background:#070b10;border:1px solid #26384a;border-radius:8px}
.map-legend{display:flex;gap:6px 14px;flex-wrap:wrap;font-size:.74rem;color:#93a8ba;margin-top:7px}
.kpi-stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(145px,1fr));gap:8px;margin:10px 0}
.kpi-stat{background:#0b1117;border:1px solid #243445;border-radius:8px;padding:8px 10px}
.kpi-stat .label{font-size:.72rem;color:#93a8ba}
.kpi-stat .val{font-size:1.12rem;font-weight:800;margin-top:2px}
.kpi-table{width:100%;border-collapse:collapse;font-size:.78rem}
.kpi-table th,.kpi-table td{padding:5px 6px;border-bottom:1px solid #243445;text-align:left;vertical-align:top}
.kpi-table th{color:#93a8ba;font-weight:600;white-space:nowrap}
.btn-link{display:inline-block;background:#1d2b38;color:#e6edf3;border:1px solid #355068;border-radius:8px;padding:7px 12px;text-decoration:none;font-weight:700;font-size:.84rem}
.btn-link:hover{background:#273a4c}
pre{background:#0b1117;border:1px solid #243445;border-radius:8px;padding:10px;overflow-x:auto;font-size:.8rem;max-height:240px}
.err{color:#ff7b72;font-weight:700}
dl{display:grid;grid-template-columns:130px 1fr;gap:6px 10px;margin:8px 0;font-size:.86rem}
dt{color:#93a8ba}dd{margin:0}
</style></head><body>

<div class="estop-bar">
  <div class="row">
    <button class="btn-estop" id="btn-estop">🛑 急停锁停 ($DST! · Esc 键)</button>
    <label style="cursor:pointer;font-size:.9rem">
      <input type="checkbox" id="chk-onsite"> 我已确认车周围安全、无碰撞风险且本人在现场监护
    </label>
  </div>
  <div id="top-status" class="mono" style="font-size:.88rem;color:#ffd0c9">🔒 空闲（未打开串口）</div>
  <div id="err" class="err" style="width:100%"></div>
</div>

<h1 style="margin:0 0 6px;font-size:1.35rem">C26 一体化抓取 + 机械臂控台（<code>127.0.0.1:8099</code>）</h1>
<p style="margin:0 0 10px;color:#93a8ba;font-size:.86rem">单一网页统一管理串口：<strong>Tab ① 全自动寻块/绕角/抓取</strong> 与 <strong>Tab ② 手动五轴点动/夹爪标定</strong>（共享串口互斥，不再需要切去 8095）。</p>

<div class="tabs">
  <button class="tab-btn active" id="tab-btn-auto">🤖 ① 全自动寻块 + 绕角 + 抓取</button>
  <button class="tab-btn" id="tab-btn-manual">🦾 ② 手动机械臂点动 + 夹爪标定（合并原 8095）</button>
</div>

<div class="tab-pane active" id="pane-auto">
<div class="grid">
  <div>
    <section class="card">
      <div class="row" style="justify-content:space-between;margin-bottom:8px">
        <h2 style="margin:0;font-size:1.05rem">实时感知与状态叠加画面</h2>
        <div class="row">
          <label style="font-size:.82rem;color:#4be8b0;cursor:pointer"><input type="checkbox" id="chk-live-preview" checked> 实时画面+识别</label>
          <select id="sel-preview-pose" style="font-size:.8rem;padding:4px 6px">
            <option value="align" selected>按低头姿(ALIGN)</option>
            <option value="search">按抬头姿(SEARCH)</option>
            <option value="current">按当前滑块姿</option>
          </select>
          <button id="btn-snap-align" style="padding:5px 9px;font-size:.8rem">📷 ALIGN</button>
          <button id="btn-snap-search" style="padding:5px 9px;font-size:.8rem">📷 SEARCH</button>
        </div>
      </div>
      <img id="preview" class="frame" alt="C26 自动抓取实时画面">
      <div id="preview-meta" class="mono" style="font-size:.76rem;color:#93a8ba;margin:4px 0 6px">画面等待连接…</div>
      <dl>
        <dt>当前状态</dt><dd id="m-state" class="mono">IDLE</dd>
        <dt>运行模式</dt><dd id="m-mode" class="mono">dry_run</dd>
        <dt>最新指令速度</dt><dd id="m-twist" class="mono">[0, 0, 0]</dd>
        <dt>最佳方块 / θ</dt><dd id="m-cube" class="mono">—</dd>
        <dt>编码器里程计</dt><dd id="m-odom" class="mono">x=0.00 m, y=0.00 m, yaw=0.0°</dd>
        <dt>搬运进度</dt><dd id="m-progress" class="mono">0 / 1 块</dd>
        <dt>视觉抓取确认</dt><dd id="m-verify" class="mono">—</dd>
        <dt>搜索阶段</dt><dd id="m-scan" class="mono">—</dd>
        <dt>详情</dt><dd id="m-detail" class="mono">—</dd>
      </dl>
    </section>

    <section class="card" id="tactical-map-card">
      <div class="row" style="justify-content:space-between;margin-bottom:8px">
        <h2 style="margin:0;font-size:1.05rem">🗺️ 2D 实时战术小地图（俯视）</h2>
        <span id="tactical-map-meta" class="mono" style="font-size:.74rem;color:#93a8ba">等待任务…</span>
      </div>
      <canvas id="tactical-map" width="640" height="460" aria-label="C26 2D 战术小地图">
        您的浏览器不支持 Canvas 2D 战术小地图。
      </canvas>
      <div class="map-legend mono">
        <span>机器人轮廓 + 朝向箭头</span>
        <span>编码器里程计轨迹（≤120 点）</span>
        <span>检测方块 30 mm + θ</span>
        <span>抓取十字准星 (170, 0 mm)</span>
        <span>方案三绕角弧</span>
        <span>投放区标记</span>
      </div>
    </section>
  </div>

  <div>
    <section class="card">
      <h2 style="margin:0 0 10px;font-size:1.05rem">① 硬件就绪门禁检查</h2>
      <div class="row" style="margin-bottom:8px">
        <span id="b-chassis" class="badge">底盘标定检查中…</span>
        <span id="b-gripper" class="badge">夹爪标定检查中…</span>
        <span id="b-8095" class="badge">8095 锁停检查中…</span>
        <button id="btn-lock-8095" class="warn" style="display:none;padding:4px 10px;font-size:.8rem">🔓→🔒 一键释放 8095 串口</button>
      </div>
      <div id="readiness-msg" class="mono" style="font-size:.8rem;color:#93a8ba">—</div>
    </section>

    <section class="card">
      <h2 style="margin:0 0 10px;font-size:1.05rem">② 启动受监督任务</h2>
      <div class="row" style="margin-bottom:10px">
        <label>运行阶段:
          <select id="sel-mode">
            <option value="dry_run" selected>① 干跑预览 dry_run（零硬件写入）</option>
            <option value="align_only">② 仅寻块+绕角对准 align_only（停在抓点不下爪）</option>
            <option value="full_grasp">③ 完整寻块+绕角+垂直抓取 full_grasp</option>
          </select>
        </label>
      </div>
      <div class="row" style="margin-bottom:10px">
        <label>目标颜色:
          <select id="sel-color">
            <option value="any" selected>任意红/蓝 (any)</option>
            <option value="red">仅红色 (red)</option>
            <option value="blue">仅蓝色 (blue)</option>
          </select>
        </label>
        <label>求解器:
          <select id="sel-solver">
            <option value="analytic_ik" selected>analytic_ik (推荐)</option>
            <option value="onnx_4dof">onnx_4dof (v1 策略)</option>
            <option value="onnx_4dof_v2">onnx_4dof_v2 (180° 垂直优先)</option>
            <option value="onnx_4dof_v3">onnx_4dof_v3 (零手调偏置 v3 · 建议 ΔX=0)</option>
          </select>
        </label>
        <label>下抓倾角:
          <select id="sel-pitch">
            <option value="180" selected>180° (垂直优先)</option>
            <option value="175">175° (微前倾 5°)</option>
            <option value="170">170° (前倾 10° 防回勾)</option>
            <option value="165">165° (前倾 15°)</option>
          </select>
        </label>
        <label>角度严格度 (θ):
          <select id="sel-yaw-tol">
            <option value="10,7" selected>严格 ≤10° (绕到 7°，推荐)</option>
            <option value="8,5">超严格 ≤8° (绕到 5°)</option>
            <option value="15,10">宽松 ≤15° (绕到 10°)</option>
          </select>
        </label>
      </div>
      <div class="row" style="margin-bottom:10px;font-size:.84rem;color:#93a8ba">
        <label>前后补偿 ΔX (mm): <input id="grasp-dx" type="number" min="-60" max="60" step="5" value="25" style="width:64px"></label>
        <label>左右补偿 ΔY (mm): <input id="grasp-dy" type="number" min="-40" max="40" step="5" value="0" style="width:64px"></label>
        <span style="font-size:.78rem">（夹在物块前面→加大 ΔX，夹过头→减小 ΔX）</span>
      </div>
      <div class="row" style="margin-bottom:10px;font-size:.84rem;color:#93a8ba">
        <label><input type="checkbox" id="chk-drop"> 抓起后自动送回投放区放下（基于编码器里程计）</label>
      </div>
      <div class="row" style="margin-bottom:10px;font-size:.84rem;color:#93a8ba">
        <label>投放区 X (m): <input id="drop-x" type="number" step="0.05" value="0.0" style="width:68px"></label>
        <label>Y (m): <input id="drop-y" type="number" step="0.05" value="0.0" style="width:68px"></label>
        <label>目标块数 (1–5): <input id="target-cubes" type="number" min="1" max="5" step="1" value="1" style="width:56px"></label>
      </div>
      <div class="row" style="margin-bottom:10px;font-size:.84rem;color:#93a8ba">
        <label><input type="checkbox" id="chk-nolidar" checked> 实验室空地人工监护（无雷达 /scan 允许运行）</label>
      </div>
      <div class="row" style="margin-bottom:10px;font-size:.84rem;color:#93a8ba">
        <label><input type="checkbox" id="chk-smart-search" checked> 智能由近到远搜索（① ALIGN 近距扫描 12–35 cm → ② SEARCH 抬头底座左右摆头 → ③ 分段转盘搜索）</label>
      </div>
      <div class="row">
        <button class="primary" id="btn-start">▶ 启动所选阶段任务</button>
        <button class="warn" id="btn-release">🖐️ 松爪放下 (open_gripper)</button>
        <button id="btn-reset-search">🔄 机械臂回初始姿 (SEARCH)</button>
        <button id="btn-reset-align">📐 回低头对准姿 (ALIGN)</button>
      </div>
    </section>

    <section class="card">
      <h2 style="margin:0 0 8px;font-size:1.05rem">③ 状态迁移日志</h2>
      <pre id="history-log">尚未运行。</pre>
    </section>
  </div>
</div>

<section class="card" id="kpi-card">
  <div class="row" style="justify-content:space-between;margin-bottom:6px">
    <h2 style="margin:0;font-size:1.05rem">📊 Mission Blackbox KPI Dashboard</h2>
    <a class="btn-link" id="kpi-export" href="/api/kpi-export.csv" download="mission_kpi.csv">⬇ 导出 CSV</a>
  </div>
  <div class="kpi-stats mono">
    <div class="kpi-stat"><div class="label">滚动成功率</div><div class="val" id="kpi-success-rate">—</div></div>
    <div class="kpi-stat"><div class="label">平均抓取耗时</div><div class="val" id="kpi-avg-duration">—</div></div>
    <div class="kpi-stat"><div class="label">任务总数 / 实机</div><div class="val" id="kpi-total">0 / 0</div></div>
    <div class="kpi-stat"><div class="label">成功 / 平均重试</div><div class="val" id="kpi-success-retries">0 / 0.00</div></div>
    <div class="kpi-stat"><div class="label">求解器分布</div><div class="val" id="kpi-solvers" style="font-size:.82rem">—</div></div>
  </div>
  <div style="overflow-x:auto">
    <table class="kpi-table mono">
      <thead><tr><th>时间</th><th>求解器</th><th>状态</th><th>耗时</th><th>详情</th></tr></thead>
      <tbody id="kpi-runs-body"><tr><td colspan="5" style="color:#93a8ba">暂无任务记录</td></tr></tbody>
    </table>
  </div>
  <div id="kpi-meta" class="mono" style="font-size:.74rem;color:#93a8ba;margin-top:6px">最近 10 次任务 · 数据源 /api/kpi</div>
</section>
</div>

<div class="tab-pane" id="pane-manual">
  <div class="grid">
    <div>
      <section class="card">
        <div class="row" style="justify-content:space-between;margin-bottom:8px">
          <h2 style="margin:0;font-size:1.05rem">手动五轴点动（单轴错峰驱动，ID 4 永久禁用）</h2>
          <button id="btn-stm32-diag">🔍 诊断 STM32</button>
        </div>
        <p style="margin:0 0 8px;color:#93a8ba;font-size:.82rem">需勾选顶部安全确认。单轴点动一次只动 1 个舵机（电流最稳、不掉电），动作完自动锁停释放串口。</p>
        <div class="slider-row"><span>ID 0 底座旋转</span><input type="range" id="jog-r-0" min="900" max="2100" value="1500"><input type="number" id="jog-n-0" min="900" max="2100" value="1500"><button data-jog-ch="0">单动</button></div>
        <div class="slider-row"><span>ID 1 大臂俯仰</span><input type="range" id="jog-r-1" min="900" max="2100" value="1856"><input type="number" id="jog-n-1" min="900" max="2100" value="1856"><button data-jog-ch="1">单动</button></div>
        <div class="slider-row"><span>ID 2 小臂俯仰</span><input type="range" id="jog-r-2" min="900" max="2100" value="2100"><input type="number" id="jog-n-2" min="900" max="2100" value="2100"><button data-jog-ch="2">单动</button></div>
        <div class="slider-row"><span>ID 3 手腕俯仰</span><input type="range" id="jog-r-3" min="900" max="2100" value="900"><input type="number" id="jog-n-3" min="900" max="2100" value="900"><button data-jog-ch="3">单动</button></div>
        <div class="slider-row" style="opacity:.45"><span>ID 4 腕旋转(坏)</span><input type="range" min="900" max="2100" value="1500" disabled><input type="number" value="1500" disabled><button disabled>禁用</button></div>
        <div class="slider-row"><span>ID 5 夹爪开合</span><input type="range" id="jog-r-5" min="900" max="2100" value="1250"><input type="number" id="jog-n-5" min="900" max="2100" value="1250"><button data-jog-ch="5">单动</button></div>
        <div class="row" style="margin-top:10px">
          <label style="font-size:.84rem;color:#93a8ba">耗时(ms): <input id="jog-dur" type="number" min="500" max="3000" step="100" value="1200" style="width:74px"></label>
          <button class="primary" id="btn-jog-all">慢速移到全部滑块</button>
          <button id="btn-jog-search">🔄 回 SEARCH</button>
          <button id="btn-jog-align">📐 回 ALIGN</button>
        </div>
        <div id="manual-msg" class="mono" style="margin-top:10px;font-size:.82rem;color:#4be8b0">就绪。</div>
      </section>
    </div>

    <div>
      <section class="card">
        <h2 style="margin:0 0 10px;font-size:1.05rem">夹爪开合 PWM 与指尖偏置保存（即时生效）</h2>
        <div class="row" style="margin-bottom:10px;font-size:.86rem">
          <label>张开 PWM: <input id="g-open" type="number" min="500" max="2500" step="10" value="1250" style="width:76px"></label>
          <label>闭合 PWM: <input id="g-close" type="number" min="500" max="2500" step="10" value="1750" style="width:76px"></label>
          <label>指尖偏置 tip_z (mm): <input id="g-tipz" type="number" min="-60" max="60" step="1" value="-15" style="width:72px"></label>
        </div>
        <p style="margin:0 0 10px;color:#93a8ba;font-size:.8rem">负值（如 -15 / -20）= 张开指尖变短，下抓自动多下探对应毫米。保存到 <code>servo_calibration.json</code> 后，Tab ① 自动抓取立即生效。</p>
        <div class="row">
          <button class="primary" id="btn-save-gripper">💾 保存夹爪标定</button>
        </div>
        <div id="gripper-save-msg" class="mono" style="margin-top:8px;font-size:.82rem;color:#4be8b0"></div>
      </section>

      <section class="card">
        <div class="row" style="justify-content:space-between;margin-bottom:8px">
          <h2 style="margin:0;font-size:1.05rem">只读相机检查</h2>
          <button id="btn-manual-snap">📷 拍一帧看看</button>
        </div>
        <img id="preview-manual" class="frame" alt="C26 相机预览">
      </section>
    </div>
  </div>
</div>

<script>
(()=>{'use strict';
const err=document.getElementById('err');
const topStatus=document.getElementById('top-status');
const preview=document.getElementById('preview');
const previewManual=document.getElementById('preview-manual');
const previewMeta=document.getElementById('preview-meta');
const btnStart=document.getElementById('btn-start');
const btnRelease=document.getElementById('btn-release');
const btnResetSearch=document.getElementById('btn-reset-search');
const btnResetAlign=document.getElementById('btn-reset-align');
const btnLock8095=document.getElementById('btn-lock-8095');
const manualMsg=document.getElementById('manual-msg');
const gripperSaveMsg=document.getElementById('gripper-save-msg');
const mapCanvas=document.getElementById('tactical-map');
const mapCtx=(mapCanvas && mapCanvas.getContext)?mapCanvas.getContext('2d'):null;
const mapMeta=document.getElementById('tactical-map-meta');
const kpiRunsBody=document.getElementById('kpi-runs-body');
const kpiExportLink=document.getElementById('kpi-export');
if(kpiExportLink){
  kpiExportLink.setAttribute('href','/api/kpi-export.csv');
  kpiExportLink.setAttribute('download','mission_kpi.csv');
  kpiExportLink.textContent='⬇ 导出 CSV';
}
let lastBlob=null;
let gripperLoaded=false;
let missionRunning=false;
let activeTab='auto';
let pollFailCount=0;
let mapTrail=[];
let kpiInFlight=false;
let kpiLoopTimer=null;
const MAX_TRAIL_POINTS=120;
const CUBE_SIZE_MM=30;
const MAP_TARGET_X_MM=170;
const MAP_TARGET_Y_MM=0;
const MAP_ORBIT_TRIGGER_DEG=10;
const chkLivePreview=document.getElementById('chk-live-preview');
const selPreviewPose=document.getElementById('sel-preview-pose');
const chkSmartSearch=document.getElementById('chk-smart-search');
const PREF_KEY='c26_8099_demo_prefs_v1';
const PREF_IDS=['sel-color','sel-solver','sel-pitch','sel-yaw-tol','grasp-dx','grasp-dy','sel-preview-pose','drop-x','drop-y','target-cubes'];
const STATE_LABELS={
  IDLE:'空闲',
  ARM_TO_SEARCH:'机械臂就位/切换观察姿',
  SCAN_NEAR:'① 近距扫描 (ALIGN 12–35 cm)',
  SCAN_FAR:'② 远距抬头摆头扫描 (ID0 1500→1720→1280→1500)',
  SEARCH_SPIN:'③ 分段转盘搜索',
  APPROACH_FAR:'远距视觉接近',
  BRAKE_AND_PITCH_DOWN:'刹停 + 低头转 ALIGN',
  FINE_ALIGN_AND_ORBIT:'近距中值滤波对准 / 方案三绕角',
  STOP_AND_PLAN:'静止 + 四轴抓取规划',
  GRASP_EXEC:'四轴抓取执行（自适应步时长）',
  VISUAL_VERIFY:'抬升并视觉验证',
  RETURN_TO_DROP:'返回投放区',
  RELEASE_AT_DROP:'松爪投放',
  RETURN_TO_SEARCH:'后退并搜索下一块',
  DONE:'完成',
  FAULT_STOP:'故障停机',
  ESTOP_LOCKED:'急停锁定'
};

function loadPrefs(){
  try{
    const saved=JSON.parse(localStorage.getItem(PREF_KEY)||'{}');
    for(const id of PREF_IDS){
      const el=document.getElementById(id);
      if(el && saved[id]!==undefined && saved[id]!==null)el.value=String(saved[id]);
    }
    const cd=document.getElementById('chk-drop');
    if(cd && typeof saved['chk-drop']==='boolean')cd.checked=saved['chk-drop'];
    if(chkSmartSearch && typeof saved['chk-smart-search']==='boolean')chkSmartSearch.checked=saved['chk-smart-search'];
  }catch(_){}
}
function savePrefs(){
  try{
    const out={};
    for(const id of PREF_IDS){
      const el=document.getElementById(id);
      if(el)out[id]=el.value;
    }
    const cd=document.getElementById('chk-drop');
    if(cd)out['chk-drop']=cd.checked;
    if(chkSmartSearch)out['chk-smart-search']=chkSmartSearch.checked;
    localStorage.setItem(PREF_KEY,JSON.stringify(out));
  }catch(_){}
}
loadPrefs();
for(const id of PREF_IDS.concat(['chk-drop','chk-smart-search'])){
  const el=document.getElementById(id);
  if(el)el.addEventListener('change',savePrefs);
}

function setAllActionDisabled(flag){
  btnStart.disabled=flag;
  btnRelease.disabled=flag;
  btnResetSearch.disabled=flag;
  btnResetAlign.disabled=flag;
  const ja=document.getElementById('btn-jog-all');if(ja)ja.disabled=flag;
  const js=document.getElementById('btn-jog-search');if(js)js.disabled=flag;
  const jl=document.getElementById('btn-jog-align');if(jl)jl.disabled=flag;
  for(const b of document.querySelectorAll('[data-jog-ch]'))b.disabled=flag;
}

function syncManualSliders(pwms){
  if(!pwms)return;
  for(const ch of [0,1,2,3,5]){
    const v=pwms[String(ch)]!=null?pwms[String(ch)]:pwms[ch];
    if(v!=null){
      const r=document.getElementById('jog-r-'+ch);
      const n=document.getElementById('jog-n-'+ch);
      if(r)r.value=v;if(n)n.value=v;
    }
  }
}

function switchTab(which){
  activeTab=which;
  const isAuto=(which==='auto');
  document.getElementById('tab-btn-auto').className='tab-btn'+(isAuto?' active':'');
  document.getElementById('tab-btn-manual').className='tab-btn'+(isAuto?'':' active');
  document.getElementById('pane-auto').className='tab-pane'+(isAuto?' active':'');
  document.getElementById('pane-manual').className='tab-pane'+(isAuto?'':' active');
}
document.getElementById('tab-btn-auto').onclick=()=>switchTab('auto');
document.getElementById('tab-btn-manual').onclick=()=>switchTab('manual');

for(const ch of [0,1,2,3,5]){
  const r=document.getElementById('jog-r-'+ch);
  const n=document.getElementById('jog-n-'+ch);
  r.oninput=()=>{n.value=r.value;};
  n.oninput=()=>{r.value=n.value;};
}

async function fetchTimed(url,opts,timeoutMs){
  const ctrl=new AbortController();
  const timer=setTimeout(()=>ctrl.abort(),timeoutMs||2500);
  try{
    return await fetch(url,Object.assign({cache:'no-store',signal:ctrl.signal},opts||{}));
  }finally{clearTimeout(timer);}
}

async function post(path,body,timeoutMs){
  const r=await fetchTimed(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body||{})},timeoutMs||15000);
  const d=await r.json().catch(()=>({error:'bad response'}));
  if(!r.ok)throw Error(d.error||('HTTP '+r.status));
  return d;
}

function showBlob(blob){
  const url=URL.createObjectURL(blob);
  const prev=lastBlob;
  lastBlob=url;
  if(activeTab==='auto'){preview.src=url;}
  else if(previewManual){previewManual.src=url;}
  if(prev)setTimeout(()=>{try{URL.revokeObjectURL(prev);}catch(_){}},1000);
}

async function refreshPreview(){
  try{
    const r=await fetchTimed('/api/preview?t='+Date.now(),{},2500);
    if(!r.ok)return;
    showBlob(await r.blob());
  }catch(_){}
}

function finiteNumber(v){
  return typeof v==='number' && isFinite(v);
}
function numberOrNull(v){
  if(v===null || v===undefined || v==='' || typeof v==='boolean')return null;
  const n=Number(v);
  return isFinite(n)?n:null;
}
function resetMissionMap(){
  mapTrail=[];
}
function readMapRobot(m){
  const od=m&&m.odometry;
  let x=0,y=0,yaw=0,source='init';
  if(od){
    const xv=numberOrNull(od.x);
    const yv=numberOrNull(od.y);
    const yawRad=numberOrNull(od.yaw);
    const yawDeg=numberOrNull(od.yaw_deg);
    if(xv!==null)x=xv;
    if(yv!==null)y=yv;
    if(yawRad!==null)yaw=yawRad;
    else if(yawDeg!==null)yaw=yawDeg*Math.PI/180;
    if(od.source)source=String(od.source);
  }
  return {x:x,y:y,yaw:yaw,source:source};
}
function localMmToWorld(robot,xMm,yMm){
  const x=xMm/1000;
  const y=yMm/1000;
  const c=Math.cos(robot.yaw);
  const s=Math.sin(robot.yaw);
  return {x:robot.x+c*x-s*y,y:robot.y+s*x+c*y};
}
function readMapCube(m,robot){
  if(!m)return null;
  let local=null,theta=null,color=null,locked=false,confident=null;
  const bc=m.best_cube;
  if(bc && Array.isArray(bc.center_xy_mm) && bc.center_xy_mm.length>=2){
    const bx=numberOrNull(bc.center_xy_mm[0]);
    const by=numberOrNull(bc.center_xy_mm[1]);
    if(bx!==null && by!==null){
      local=[bx,by];
      theta=numberOrNull(bc.theta_deg);
      color=bc.color||null;
      confident=bc.yaw_confident;
    }
  }
  if(!local && Array.isArray(m.locked_target_xy_mm) && m.locked_target_xy_mm.length>=2){
    const lx=numberOrNull(m.locked_target_xy_mm[0]);
    const ly=numberOrNull(m.locked_target_xy_mm[1]);
    if(lx!==null && ly!==null){
      local=[lx,ly];
      locked=true;
      color=color||'locked';
    }
  }
  if(!local)return null;
  if(theta===null)theta=numberOrNull(m.theta_deg);
  if(confident===null)confident=true;
  const world=localMmToWorld(robot,local[0],local[1]);
  const alpha=robot.yaw+(theta!==null?theta*Math.PI/180:0);
  const half=CUBE_SIZE_MM/2000;
  const ca=Math.cos(alpha),sa=Math.sin(alpha);
  const corners=[];
  for(const pair of [[-half,-half],[half,-half],[half,half],[-half,half]]){
    corners.push({
      x:world.x+ca*pair[0]-sa*pair[1],
      y:world.y+sa*pair[0]+ca*pair[1]
    });
  }
  return {
    x:local[0],y:local[1],wx:world.x,wy:world.y,theta:theta,color:color,
    locked:locked,yawConfident:confident!==false,corners:corners
  };
}
function readDropZone(m){
  if(!m || !m.return_to_drop)return null;
  const xy=m.drop_zone_xy_m;
  if(!Array.isArray(xy) || xy.length<2)return null;
  const x=numberOrNull(xy[0]);
  const y=numberOrNull(xy[1]);
  if(x===null || y===null)return null;
  return {x:x,y:y};
}
function updateMapTrail(s,m){
  const od=m&&m.odometry;
  if(!s || !s.running || !od)return;
  const x=numberOrNull(od.x);
  const y=numberOrNull(od.y);
  if(x===null || y===null)return;
  const last=mapTrail.length?mapTrail[mapTrail.length-1]:null;
  if(!last){
    mapTrail.push({x:x,y:y});
  }else if(Math.hypot(x-last.x,y-last.y)>=0.002){
    mapTrail.push({x:x,y:y});
  }
  if(mapTrail.length>MAX_TRAIL_POINTS)mapTrail=mapTrail.slice(-MAX_TRAIL_POINTS);
}
function mapOrbitActive(m,cube){
  if(!m || !cube)return false;
  if(m.orbiting===true || m.needs_orbit===true)return true;
  if(m.needs_orbit===false)return false;
  if(cube.theta!==null && cube.yawConfident && Math.abs(cube.theta)>MAP_ORBIT_TRIGGER_DEG)return true;
  return false;
}
function renderTacticalMap(m,s){
  if(!mapCtx || !mapCanvas)return;
  const W=mapCanvas.width;
  const H=mapCanvas.height;
  const ctx=mapCtx;
  ctx.clearRect(0,0,W,H);
  ctx.fillStyle='#070b10';
  ctx.fillRect(0,0,W,H);
  const robot=readMapRobot(m);
  const cube=readMapCube(m,robot);
  const targetWorld=localMmToWorld(robot,MAP_TARGET_X_MM,MAP_TARGET_Y_MM);
  const drop=readDropZone(m);
  const orbitActive=mapOrbitActive(m,cube);
  const pts=[{x:robot.x,y:robot.y},{x:targetWorld.x,y:targetWorld.y}];
  for(const pt of mapTrail)pts.push(pt);
  if(cube)pts.push({x:cube.wx,y:cube.wy});
  if(drop)pts.push(drop);
  let minX=Infinity,maxX=-Infinity,minY=Infinity,maxY=-Infinity;
  for(const p of pts){
    if(p.x<minX)minX=p.x;
    if(p.x>maxX)maxX=p.x;
    if(p.y<minY)minY=p.y;
    if(p.y>maxY)maxY=p.y;
  }
  if(!finiteNumber(minX) || !finiteNumber(maxX) || !finiteNumber(minY) || !finiteNumber(maxY)){
    minX=-0.2;maxX=0.4;minY=-0.25;maxY=0.25;
  }
  const cxW=(minX+maxX)/2;
  const cyW=(minY+maxY)/2;
  const spanX=Math.max(0.65,maxX-minX);
  const spanY=Math.max(0.55,maxY-minY);
  const pad=34;
  const scale=Math.max(80,Math.min((W-2*pad)/spanY,(H-2*pad)/spanX));
  const sxOfY=function(worldY){return W/2-(worldY-cyW)*scale;};
  const syOfX=function(worldX){return H/2-(worldX-cxW)*scale;};

  ctx.save();
  ctx.lineWidth=1;
  ctx.strokeStyle='rgba(70,100,125,0.28)';
  const gridStep=0.2;
  const halfSpanX=(H/2)/scale;
  const halfSpanY=(W/2)/scale;
  const xMinW=cxW-halfSpanX,xMaxW=cxW+halfSpanX;
  const yMinW=cyW-halfSpanY,yMaxW=cyW+halfSpanY;
  for(let gx=Math.ceil(xMinW/gridStep)*gridStep;gx<=xMaxW;gx+=gridStep){
    const sy=syOfX(gx);
    ctx.beginPath();ctx.moveTo(0,sy);ctx.lineTo(W,sy);ctx.stroke();
  }
  for(let gy=Math.ceil(yMinW/gridStep)*gridStep;gy<=yMaxW;gy+=gridStep){
    const sx=sxOfY(gy);
    ctx.beginPath();ctx.moveTo(sx,0);ctx.lineTo(sx,H);ctx.stroke();
  }
  ctx.restore();

  ctx.save();
  ctx.fillStyle='#6f879a';
  ctx.font='11px ui-monospace,monospace';
  ctx.fillText('+X 前 / +Y 左 · 俯视 2D · 网格 0.2 m',10,16);
  const scaleLen=Math.min(W-120,Math.max(12,scale*0.2));
  ctx.strokeStyle='#93a8ba';ctx.lineWidth=2;
  ctx.beginPath();ctx.moveTo(12,H-14);ctx.lineTo(12+scaleLen,H-14);ctx.stroke();
  ctx.fillStyle='#93a8ba';
  ctx.fillText('0.2 m',16+scaleLen,H-10);
  ctx.restore();

  if(mapTrail.length){
    ctx.save();
    ctx.strokeStyle='#3fa9ff';
    ctx.lineWidth=2;
    ctx.beginPath();
    for(let i=0;i<mapTrail.length;i++){
      const sx=sxOfY(mapTrail[i].y);
      const sy=syOfX(mapTrail[i].x);
      if(i===0)ctx.moveTo(sx,sy);
      else ctx.lineTo(sx,sy);
    }
    ctx.stroke();
    ctx.fillStyle='rgba(63,169,255,0.78)';
    for(let i=0;i<mapTrail.length;i++){
      const sx=sxOfY(mapTrail[i].y);
      const sy=syOfX(mapTrail[i].x);
      ctx.beginPath();ctx.arc(sx,sy,1.7,0,Math.PI*2);ctx.fill();
    }
    ctx.restore();
  }

  if(drop){
    const sx=sxOfY(drop.y);
    const sy=syOfX(drop.x);
    ctx.save();
    ctx.strokeStyle='#4be8b0';
    ctx.fillStyle='rgba(75,232,176,0.14)';
    ctx.lineWidth=1.6;
    ctx.setLineDash([5,4]);
    ctx.beginPath();ctx.rect(sx-18,sy-18,36,36);ctx.fill();ctx.stroke();
    ctx.setLineDash([]);
    ctx.beginPath();
    ctx.moveTo(sx-24,sy);ctx.lineTo(sx+24,sy);
    ctx.moveTo(sx,sy-24);ctx.lineTo(sx,sy+24);
    ctx.stroke();
    ctx.fillStyle='#4be8b0';
    ctx.font='11px ui-monospace,monospace';
    ctx.fillText('投放区 ('+drop.x.toFixed(2)+', '+drop.y.toFixed(2)+') m',sx+22,sy-22);
    ctx.restore();
  }

  {
    const sx=sxOfY(targetWorld.y);
    const sy=syOfX(targetWorld.x);
    ctx.save();
    ctx.strokeStyle='#ffd166';
    ctx.lineWidth=1.8;
    ctx.beginPath();ctx.arc(sx,sy,10,0,Math.PI*2);ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(sx-16,sy);ctx.lineTo(sx+16,sy);
    ctx.moveTo(sx,sy-16);ctx.lineTo(sx,sy+16);
    ctx.stroke();
    ctx.fillStyle='#ffd166';
    ctx.font='11px ui-monospace,monospace';
    ctx.fillText('抓取点 (170, 0 mm)',sx+20,sy+4);
    ctx.restore();
  }

  if(cube){
    const sx=sxOfY(cube.wy);
    const sy=syOfX(cube.wx);
    const isBlue=(cube.color==='blue');
    ctx.save();
    ctx.fillStyle=isBlue?'rgba(77,166,255,0.38)':'rgba(255,107,92,0.38)';
    ctx.strokeStyle=isBlue?'#4da6ff':'#ff6b5c';
    ctx.lineWidth=2;
    ctx.beginPath();
    for(let i=0;i<cube.corners.length;i++){
      const pt=cube.corners[i];
      const px=sxOfY(pt.y);
      const py=syOfX(pt.x);
      if(i===0)ctx.moveTo(px,py);
      else ctx.lineTo(px,py);
    }
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    ctx.strokeStyle='#ffffff';
    ctx.lineWidth=1.2;
    const yawWorld=robot.yaw+(cube.theta!==null?cube.theta*Math.PI/180:0);
    ctx.beginPath();
    ctx.moveTo(sx,sy);
    ctx.lineTo(sxOfY(cube.wy+Math.sin(yawWorld)*0.034),syOfX(cube.wx+Math.cos(yawWorld)*0.034));
    ctx.stroke();
    ctx.fillStyle=isBlue?'#9ed0ff':'#ffb0a8';
    ctx.font='11px ui-monospace,monospace';
    const thText=cube.theta!==null?cube.theta.toFixed(1)+'°':'—';
    ctx.fillText((cube.locked?'锁定目标':'方块')+' ('+cube.x.toFixed(1)+', '+cube.y.toFixed(1)+') mm θ='+thText,sx+18,sy-8);
    ctx.restore();

    if(orbitActive){
      const theta=cube.theta!==null?cube.theta:0;
      const ccw=theta>=0;
      const rPx=Math.max(26,Math.min(74,scale*0.095));
      const rx=sxOfY(robot.y);
      const ry=syOfX(robot.x);
      const ang=Math.atan2(ry-sy,rx-sx);
      const span=Math.PI*0.62;
      const endAng=ccw?ang-span:ang+span;
      ctx.save();
      ctx.strokeStyle='#f59e0b';
      ctx.lineWidth=2.4;
      ctx.setLineDash([7,4]);
      ctx.beginPath();
      if(ccw)ctx.arc(sx,sy,rPx,ang,endAng,true);
      else ctx.arc(sx,sy,rPx,ang,endAng,false);
      ctx.stroke();
      ctx.setLineDash([]);
      const ex=sx+Math.cos(endAng)*rPx;
      const ey=sy+Math.sin(endAng)*rPx;
      const tangent=ccw?endAng-Math.PI/2:endAng+Math.PI/2;
      const ah=7;
      ctx.fillStyle='#f59e0b';
      ctx.beginPath();
      ctx.moveTo(ex+Math.cos(tangent)*ah,ey+Math.sin(tangent)*ah);
      ctx.lineTo(ex+Math.cos(tangent+2.45)*ah,ey+Math.sin(tangent+2.45)*ah);
      ctx.lineTo(ex+Math.cos(tangent-2.45)*ah,ey+Math.sin(tangent-2.45)*ah);
      ctx.closePath();
      ctx.fill();
      ctx.fillStyle='#ffd166';
      ctx.font='11px ui-monospace,monospace';
      ctx.fillText('方案三绕角 '+(ccw?'CCW':'CW')+' θ='+theta.toFixed(1)+'°',sx+14,sy+rPx+16);
      ctx.restore();
    }
  }

  {
    const sx=sxOfY(robot.y);
    const sy=syOfX(robot.x);
    ctx.save();
    ctx.translate(sx,sy);
    ctx.rotate(-robot.yaw);
    const halfLen=0.225*scale/2;
    const halfWid=0.205*scale/2;
    const wheelW=Math.max(4,0.032*scale);
    const wheelL=Math.max(7,0.055*scale);
    ctx.fillStyle='#182734';
    for(const wx of [-halfWid-wheelW*0.55,halfWid+wheelW*0.55]){
      for(const wy of [-halfLen*0.55,halfLen*0.55]){
        ctx.beginPath();
        ctx.rect(wx-wheelW/2,wy-wheelL/2,wheelW,wheelL);
        ctx.fill();
      }
    }
    ctx.fillStyle=(s&&s.running)?'rgba(75,232,176,0.22)':'rgba(75,232,176,0.12)';
    ctx.strokeStyle=(s&&s.running)?'#4be8b0':'#7fa8b8';
    ctx.lineWidth=2;
    ctx.beginPath();
    ctx.rect(-halfWid,-halfLen,halfWid*2,halfLen*2);
    ctx.fill();
    ctx.stroke();
    const arrowLen=Math.max(18,0.14*scale);
    ctx.strokeStyle='#4be8b0';
    ctx.fillStyle='#4be8b0';
    ctx.lineWidth=2.6;
    ctx.beginPath();ctx.moveTo(0,0);ctx.lineTo(0,-arrowLen);ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(0,-arrowLen-4);
    ctx.lineTo(-7,-arrowLen+9);
    ctx.lineTo(7,-arrowLen+9);
    ctx.closePath();
    ctx.fill();
    ctx.beginPath();
    ctx.arc(0,0,Math.max(2.5,0.012*scale),0,Math.PI*2);
    ctx.fill();
    ctx.restore();
    ctx.save();
    ctx.fillStyle='#4be8b0';
    ctx.font='11px ui-monospace,monospace';
    ctx.fillText('C26 · yaw='+(robot.yaw*180/Math.PI).toFixed(1)+'°',sx+20,sy+20);
    ctx.restore();
  }

  if(mapMeta){
    const bits=[];
    bits.push(m?('状态 '+m.state):'空闲等待任务');
    const od=m&&m.odometry;
    if(od && numberOrNull(od.x)!==null && numberOrNull(od.y)!==null){
      const yawDeg=numberOrNull(od.yaw_deg);
      bits.push('里程计 '+(od.source||'—')+' ('+Number(od.x).toFixed(2)+', '+Number(od.y).toFixed(2)+') m yaw='+(yawDeg!==null?yawDeg.toFixed(1)+'°':'—'));
    }
    bits.push('轨迹 '+mapTrail.length+'/'+MAX_TRAIL_POINTS);
    if(cube)bits.push('方块 '+cube.x.toFixed(1)+','+cube.y.toFixed(1)+' mm θ='+(cube.theta!==null?cube.theta.toFixed(1)+'°':'—'));
    const detector=(m&&(m.active_detector_model||m.detector_model))||null;
    if(detector)bits.push('检测器 '+detector);
    if(m&&m.locked_target_xy_mm)bits.push('锁定 '+JSON.stringify(m.locked_target_xy_mm));
    if(drop)bits.push('投放区 '+drop.x.toFixed(2)+','+drop.y.toFixed(2)+' m');
    mapMeta.textContent=bits.join(' · ');
  }
}

function fmtDuration(s){
  const n=numberOrNull(s);
  if(n===null)return '—';
  return n.toFixed(2)+' s';
}
function fmtKpiTime(iso){
  if(!iso)return '—';
  const d=new Date(iso);
  if(isNaN(d.getTime()))return String(iso).replace('T',' ').slice(0,19);
  const p=function(n){return String(n).padStart(2,'0');};
  return p(d.getMonth()+1)+'-'+p(d.getDate())+' '+p(d.getHours())+':'+p(d.getMinutes())+':'+p(d.getSeconds());
}
function setText(id,text){
  const el=document.getElementById(id);
  if(el)el.textContent=text;
}
function renderKpiRuns(runs){
  if(!kpiRunsBody)return;
  kpiRunsBody.textContent='';
  if(!Array.isArray(runs) || runs.length===0){
    const tr=document.createElement('tr');
    const td=document.createElement('td');
    td.colSpan=5;
    td.style.color='#93a8ba';
    td.textContent='暂无任务记录';
    tr.appendChild(td);
    kpiRunsBody.appendChild(tr);
    return;
  }
  const maxRows=Math.min(runs.length,10);
  for(let i=0;i<maxRows;i++){
    const r=runs[i]||{};
    const tr=document.createElement('tr');
    const detail=r.fault_reason||r.verify_reason||((r.mode||'—')+' · '+(r.cubes_completed||0)+' 块 · 重试 '+(r.grasp_retries||0));
    const cells=[fmtKpiTime(r.timestamp_iso),r.solver||'—',r.state||'—',fmtDuration(r.total_duration_s),detail];
    for(let ci=0;ci<cells.length;ci++){
      const td=document.createElement('td');
      if(ci===2){
        const sp=document.createElement('span');
        sp.className='badge '+(cells[ci]==='DONE'?'ok':((cells[ci]==='FAULT_STOP'||cells[ci]==='ESTOP_LOCKED')?'bad':'warn'));
        sp.textContent=String(cells[ci]);
        td.appendChild(sp);
      }else{
        td.textContent=String(cells[ci]);
      }
      if(ci===0 || ci===3)td.style.whiteSpace='nowrap';
      tr.appendChild(td);
    }
    kpiRunsBody.appendChild(tr);
  }
}
function renderKpi(summary,brief){
  const k=summary||{};
  const total=numberOrNull(k.total_runs)||0;
  const real=numberOrNull(k.real_runs)||0;
  const success=numberOrNull(k.success_count)||0;
  const rate=numberOrNull(k.success_rate);
  setText('kpi-success-rate',total>0&&rate!==null?rate.toFixed(1)+'%':'—');
  setText('kpi-avg-duration',total>0?fmtDuration(k.avg_duration_s):'—');
  setText('kpi-total',total+' / '+real);
  setText('kpi-success-retries',success+' / '+(numberOrNull(k.avg_retries)||0).toFixed(2));
  const sb=k.solver_breakdown||{};
  const solverParts=[];
  for(const key of Object.keys(sb))solverParts.push(key+': '+sb[key]);
  setText('kpi-solvers',solverParts.length?solverParts.join(' · '):'—');
  if(brief)return;
  const runs=Array.isArray(k.recent_runs)?k.recent_runs.slice(0,10):[];
  renderKpiRuns(runs);
  setText('kpi-meta','最近 '+runs.length+' / 10 次任务 · 累计 '+total+' 次（实机 '+real+' 次） · 数据源 /api/kpi');
}
async function loadKpi(){
  if(kpiInFlight)return;
  kpiInFlight=true;
  try{
    const r=await fetchTimed('/api/kpi?limit=15&t='+Date.now(),{},2500);
    if(r.ok)renderKpi(await r.json(),false);
  }catch(_){
    setText('kpi-meta','KPI 暂时不可达，自动重试中…');
  }finally{
    kpiInFlight=false;
  }
}
async function kpiLoop(){
  if(!document.hidden){await loadKpi();}
  kpiLoopTimer=setTimeout(kpiLoop,4000);
}

function renderStatus(s){
  const rd=s.readiness||{};
  const bCh=document.getElementById('b-chassis');
  const bGr=document.getElementById('b-gripper');
  const b85=document.getElementById('b-8095');
  bCh.className='badge '+(rd.chassis_calibrated?'ok':'bad');
  bCh.textContent=rd.chassis_calibrated?'✅ 底盘已标定':'❌ 底盘未标定';
  const tipOff=(rd.gripper&&rd.gripper.tip_z_offset_mm!=null)?rd.gripper.tip_z_offset_mm:0;
  bGr.className='badge '+(rd.gripper_calibrated?'ok':'warn');
  bGr.textContent=rd.gripper_calibrated?('✅ 夹爪已标定 (tip='+tipOff+'mm)'):'⚠️ 夹爪为默认值(8095未保存)';
  b85.className='badge '+(rd.port_8095_locked?'ok':'bad');
  b85.textContent=rd.port_8095_locked?'✅ 8095 已锁停':'❌ 8095 占用串口';
  btnLock8095.style.display=rd.port_8095_locked?'none':'inline-block';
  if(!gripperLoaded && rd.gripper){
    gripperLoaded=true;
    document.getElementById('g-open').value=rd.gripper.open_pwm;
    document.getElementById('g-close').value=rd.gripper.close_pwm;
    document.getElementById('g-tipz').value=rd.gripper.tip_z_offset_mm;
  }
  document.getElementById('readiness-msg').textContent=
    '串口: '+(rd.serial_port||'—')+' | signs='+JSON.stringify(rd.chassis_signs)+
    ' | gripper='+JSON.stringify(rd.gripper)+
    (rd.port_8095_msg?(' | '+rd.port_8095_msg):'');

  const wasRunning=missionRunning;
  missionRunning=Boolean(s.running);
  if(missionRunning && !wasRunning)resetMissionMap();
  const isBusy=Boolean(s.busy || s.running);
  topStatus.textContent=s.running
    ?(s.motion_enabled?'🟢 实机任务运行中（按 Esc 急停）':'🔵 干跑预览运行中（零运动）')
    :(isBusy?'🟡 机械臂复位/点动执行中…':'🔒 空闲（串口已释放）');
  setAllActionDisabled(isBusy);
  if(s.last_error)err.textContent='任务异常：'+s.last_error;
  if(s.kpi)renderKpi(s.kpi,true);

  const m=s.mission;
  if(!m){
    renderTacticalMap(null,s);
    if(wasRunning && !missionRunning)loadKpi();
    return;
  }
  const stEl=document.getElementById('m-state');
  const stLabel=STATE_LABELS[m.state]||m.state;
  stEl.textContent=stLabel+' ['+m.state+']'+(m.orbiting?' (方案三绕角中)':(m.state==='DONE'?' 🎉 成功':(m.state==='FAULT_STOP'?' ⚠️ 停机':'')));
  stEl.style.color=(m.state==='DONE')?'#4be8b0':((m.state==='FAULT_STOP'||m.state==='ESTOP_LOCKED')?'#ff8a8a':'#e6edf3');
  document.getElementById('m-mode').textContent=m.mode+' · 智能搜索='+(m.smart_search?'开':'关')+' · 硬件写入='+m.hardware_writes+' · ID4='+m.id4_commanded;
  document.getElementById('m-twist').textContent=JSON.stringify(m.last_twist)+' m/s, rad/s';
  const lastStep=m.last_arm_step;
  const scanBits=[];
  if(m.scan_stage)scanBits.push(m.scan_stage);
  scanBits.push('ID0='+(m.base_yaw_pwm!=null?m.base_yaw_pwm:'—'));
  if(m.pose_filter_samples!=null)scanBits.push('滤波窗口='+m.pose_filter_samples+'/3');
  if(lastStep)scanBits.push('最近步='+lastStep.stage+' '+lastStep.duration_ms+'ms');
  document.getElementById('m-scan').textContent=scanBits.join(' · ')||'—';
  const c=m.best_cube;
  if(s.running || !(chkLivePreview && chkLivePreview.checked)){
    document.getElementById('m-cube').textContent=c
      ?(c.color+' XY='+JSON.stringify(c.center_xy_mm)+' mm · θ='+c.theta_deg+'° (可信='+c.yaw_confident+')')
      :'—';
  }
  const od=m.odometry;
  if(od){
    document.getElementById('m-odom').textContent=
      'x='+Number(od.x).toFixed(3)+' m, y='+Number(od.y).toFixed(3)+' m, yaw='+Number(od.yaw_deg).toFixed(1)+'° ('+od.source+')';
  }
  document.getElementById('m-progress').textContent=(m.cubes_completed||0)+' / '+(m.target_cubes||1)+' 块'+(m.return_to_drop?' (含送回投放区)':' (拎起即停)');
  document.getElementById('m-verify').textContent=m.last_verify
    ?(m.last_verify.state+' · '+m.last_verify.reason):'—';
  document.getElementById('m-detail').textContent=m.fault_reason||m.last_detail||'—';
  const hist=(m.history||[]).map(h=>'['+h.t+'s] '+h.from+' -> '+h.to+(h.reason?(' ('+h.reason+')'):'')).join('\n');
  document.getElementById('history-log').textContent=hist||'—';
  updateMapTrail(s,m);
  renderTacticalMap(m,s);
  if(wasRunning && !missionRunning)loadKpi();
}

async function poll(){
  try{
    const r=await fetchTimed('/api/status',{},2500);
    if(!r.ok)throw Error('HTTP '+r.status);
    const s=await r.json();
    pollFailCount=0;
    renderStatus(s);
  }catch(_){
    pollFailCount+=1;
    if(pollFailCount>=2){
      topStatus.textContent='⚠️ 与树莓派连接波动，自动重连中…（请确认 SSH 隧道未关闭）';
    }
  }
}

async function pollLoop(){
  if(!document.hidden){await poll();}
  setTimeout(pollLoop, missionRunning ? 400 : 1000);
}

async function livePreviewLoop(){
  if(document.hidden){
    setTimeout(livePreviewLoop, 600);
    return;
  }
  const t0=Date.now();
  try{
    if(missionRunning){
      const r=await fetchTimed('/api/preview?t='+t0,{},2500);
      if(r.ok){
        showBlob(await r.blob());
        if(previewMeta)previewMeta.textContent='任务画面实时刷新 '+new Date().toLocaleTimeString()+' · '+(Date.now()-t0)+' ms';
      }
    }else if(chkLivePreview && chkLivePreview.checked){
      const tolParts=(document.getElementById('sel-yaw-tol').value||'10,7').split(',');
      const q='?color='+encodeURIComponent(document.getElementById('sel-color').value)
        +'&pose='+encodeURIComponent(selPreviewPose?selPreviewPose.value:'align')
        +'&tol='+encodeURIComponent(tolParts[0]||'10')
        +'&t='+t0;
      const r=await fetchTimed('/api/live-jpeg'+q,{},3500);
      if(r.ok){
        const infoHdr=r.headers.get('X-Cube-Info');
        showBlob(await r.blob());
        const dt=Date.now()-t0;
        if(infoHdr){
          try{
            const info=JSON.parse(infoHdr);
            const b=info.best;
            document.getElementById('m-cube').textContent=b
              ?(b.color+' XY='+JSON.stringify(b.center_xy_mm)+' mm · θ='+b.theta_deg+'° (可信='+b.yaw_confident+')')
              :('未检出目标 (frame='+info.frame_id+')');
            if(previewMeta)previewMeta.textContent='实时画面 '+new Date().toLocaleTimeString()+' · '+dt+' ms · frame='+info.frame_id;
          }catch(_){}
        }else if(previewMeta){
          previewMeta.textContent='实时画面 '+new Date().toLocaleTimeString()+' · '+dt+' ms';
        }
      }
    }
  }catch(_){
    if(previewMeta)previewMeta.textContent='画面刷新超时，自动重试中… ('+new Date().toLocaleTimeString()+')';
  }
  setTimeout(livePreviewLoop, missionRunning ? 200 : 220);
}
document.addEventListener('visibilitychange',()=>{if(!document.hidden){poll();}});

async function triggerEstop(){
  err.textContent='';
  try{
    const s=await post('/api/estop',{},3000);
    renderStatus(s);
  }catch(e){err.textContent='急停失败：'+e.message;}
}
document.getElementById('btn-estop').onclick=triggerEstop;
window.addEventListener('keydown',ev=>{if(ev.code==='Escape'){ev.preventDefault();triggerEstop();}});

document.getElementById('btn-snap-align').onclick=async()=>{
  err.textContent='';
  try{
    const r=await post('/api/preview-once',{color:document.getElementById('sel-color').value,pose_name:'align'});
    await refreshPreview();
    document.getElementById('m-detail').textContent='只读拍帧完成 frame_id='+r.frame_id+' 检出 '+(r.cubes||[]).length+' 个方块';
    if(r.best){
      document.getElementById('m-cube').textContent=r.best.color+' XY='+JSON.stringify(r.best.center_xy_mm)+' mm · θ='+r.best.theta_deg+'°';
    }
  }catch(e){err.textContent='拍帧失败：'+e.message;}
};
document.getElementById('btn-snap-search').onclick=async()=>{
  err.textContent='';
  try{
    const r=await post('/api/preview-once',{color:document.getElementById('sel-color').value,pose_name:'search'});
    await refreshPreview();
    document.getElementById('m-detail').textContent='只读远搜拍帧 frame_id='+r.frame_id+' 检出 '+(r.cubes||[]).length+' 个方块';
  }catch(e){err.textContent='拍帧失败：'+e.message;}
};

btnStart.onclick=async()=>{
  err.textContent='';
  try{
    const tolParts=(document.getElementById('sel-yaw-tol').value||'10,7').split(',');
    const s=await post('/api/start',{
      mode:document.getElementById('sel-mode').value,
      color:document.getElementById('sel-color').value,
      solver:document.getElementById('sel-solver').value,
      preferred_pitch_deg:Number(document.getElementById('sel-pitch').value||180),
      orbit_trigger_deg:Number(tolParts[0]||10),
      orbit_exit_deg:Number(tolParts[1]||7),
      grasp_x_offset_mm:Number(document.getElementById('grasp-dx').value||0),
      grasp_y_offset_mm:Number(document.getElementById('grasp-dy').value||0),
      onsite_confirmed:document.getElementById('chk-onsite').checked,
      allow_no_lidar:document.getElementById('chk-nolidar').checked,
      return_to_drop:document.getElementById('chk-drop').checked,
      drop_x_m:Number(document.getElementById('drop-x').value||0),
      drop_y_m:Number(document.getElementById('drop-y').value||0),
      target_cubes:Number(document.getElementById('target-cubes').value||1),
      smart_search:chkSmartSearch?chkSmartSearch.checked:true,
    });
    resetMissionMap();
    renderStatus(s);
    loadKpi();
  }catch(e){err.textContent=e.message;}
};

btnRelease.onclick=async()=>{
  err.textContent='';
  try{
    const r=await post('/api/release',{onsite_confirmed:document.getElementById('chk-onsite').checked});
    document.getElementById('m-detail').textContent='✅ 已松爪 (open_pwm='+r.open_pwm+') 并释放串口';
  }catch(e){err.textContent=e.message;}
};

async function resetArm(poseName,label){
  err.textContent='';
  setAllActionDisabled(true);
  try{
    document.getElementById('m-detail').textContent='正在复位机械臂到 '+label+'…';
    const r=await post('/api/reset-arm',{pose_name:poseName,onsite_confirmed:document.getElementById('chk-onsite').checked});
    syncManualSliders(r.pwms);
    document.getElementById('m-detail').textContent='✅ 机械臂已恢复到 '+label+' ('+JSON.stringify(r.pwms)+') 并释放串口';
    manualMsg.textContent='✅ 已恢复到 '+label;
  }catch(e){err.textContent=e.message;manualMsg.textContent='❌ '+e.message;}
  finally{poll();}
}
btnResetSearch.onclick=()=>resetArm('search','初始抬头搜索姿 SEARCH');
btnResetAlign.onclick=()=>resetArm('align','近距低头对准姿 ALIGN');
document.getElementById('btn-jog-search').onclick=()=>resetArm('search','初始抬头搜索姿 SEARCH');
document.getElementById('btn-jog-align').onclick=()=>resetArm('align','近距低头对准姿 ALIGN');

btnLock8095.onclick=async()=>{
  err.textContent='';
  try{const s=await post('/api/lock-8095',{});renderStatus(s);}
  catch(e){err.textContent=e.message;}
};

async function runJog(pwms){
  err.textContent='';
  setAllActionDisabled(true);
  manualMsg.textContent='正在安全发送舵机指令 '+JSON.stringify(pwms)+'…';
  try{
    const r=await post('/api/manual-jog',{
      pwms:pwms,
      duration_ms:Number(document.getElementById('jog-dur').value||1200),
      onsite_confirmed:document.getElementById('chk-onsite').checked,
    });
    syncManualSliders(r.manual_pwms);
    manualMsg.textContent='✅ 已完成 '+JSON.stringify(r.pwms)+' 并释放串口';
  }catch(e){err.textContent=e.message;manualMsg.textContent='❌ '+e.message;}
  finally{poll();}
}
for(const btn of document.querySelectorAll('[data-jog-ch]')){
  btn.onclick=()=>{
    const ch=btn.getAttribute('data-jog-ch');
    const obj={};obj[ch]=Number(document.getElementById('jog-n-'+ch).value);
    runJog(obj);
  };
}
document.getElementById('btn-jog-all').onclick=()=>{
  const obj={};
  for(const ch of [0,1,2,3,5])obj[String(ch)]=Number(document.getElementById('jog-n-'+ch).value);
  runJog(obj);
};
document.getElementById('btn-save-gripper').onclick=async()=>{
  err.textContent='';gripperSaveMsg.textContent='保存中…';
  try{
    const r=await post('/api/gripper-cfg',{
      open_pwm:Number(document.getElementById('g-open').value),
      close_pwm:Number(document.getElementById('g-close').value),
      tip_z_offset_mm:Number(document.getElementById('g-tipz').value),
    });
    gripperSaveMsg.textContent='✅ 已保存 '+JSON.stringify(r.gripper);
    poll();
  }catch(e){err.textContent=e.message;gripperSaveMsg.textContent='❌ '+e.message;}
};
document.getElementById('btn-stm32-diag').onclick=async()=>{
  err.textContent='';manualMsg.textContent='只读查询 $C26DIAG!…';
  try{const r=await post('/api/stm32-diag',{});manualMsg.textContent='STM32: '+r.reply;}
  catch(e){err.textContent=e.message;manualMsg.textContent='❌ '+e.message;}
};
document.getElementById('btn-manual-snap').onclick=async()=>{
  err.textContent='';
  try{
    await post('/api/preview-once',{color:document.getElementById('sel-color').value,pose_name:'align'});
    await refreshPreview();
  }catch(e){err.textContent='拍帧失败：'+e.message;}
};

pollLoop();
livePreviewLoop();
renderTacticalMap(null);
kpiLoop();
})();
</script></body></html>"""


def render_page():
    return HTML_PAGE


def make_server(manager: AutoGraspSessionManager, *, host='127.0.0.1', port=8099):
    if host != '127.0.0.1':
        raise ValueError('supervised auto-grasp console must bind 127.0.0.1 only')

    class BoundedHTTPServer(ThreadingHTTPServer):
        request_queue_size = 64
        allow_reuse_address = True

        def handle_error(self, request, client_address):
            import sys as _sys
            exc = _sys.exc_info()[1]
            if isinstance(exc, (BrokenPipeError, ConnectionResetError, TimeoutError)):
                return
            super().handle_error(request, client_address)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.0'
        timeout = 20.0

        def log_message(self, *args):
            return

        def _send(self, code, data, kind='application/json', extra_headers=None):
            raw = data if isinstance(data, (bytes, bytearray)) else json.dumps(
                data, ensure_ascii=False, allow_nan=False).encode('utf-8')
            self.close_connection = True
            try:
                self.send_response(code)
                self.send_header('Content-Type', kind + '; charset=utf-8')
                self.send_header('Cache-Control', 'no-store')
                self.send_header('Connection', 'close')
                self.send_header('Content-Length', str(len(raw)))
                self.send_header('X-Frame-Options', 'DENY')
                if extra_headers:
                    for hk, hv in extra_headers.items():
                        self.send_header(hk, hv)
                self.end_headers()
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
                return

        def do_GET(self):
            parsed = urlparse(self.path)
            path = parsed.path
            if path in ('/', '/index.html'):
                return self._send(200, render_page().encode('utf-8'), 'text/html')
            if path == '/healthz':
                return self._send(200, manager.healthz())
            if path == '/api/status':
                return self._send(200, manager.status())
            if path == '/api/kpi':
                qs = parse_qs(parsed.query)
                limit = 15
                if qs.get('limit'):
                    try:
                        limit = int(qs['limit'][0])
                    except (TypeError, ValueError):
                        limit = 15
                return self._send(200, manager.kpi_summary(limit=limit))
            if path == '/api/kpi-export.csv':
                return self._send(
                    200,
                    manager.kpi_export_csv_bytes(),
                    'text/csv',
                    extra_headers={
                        'Content-Disposition': 'attachment; filename="mission_kpi.csv"',
                        'X-Content-Type-Options': 'nosniff',
                    },
                )
            if path == '/api/preview':
                jpg = manager.preview_jpeg()
                if not jpg:
                    return self._send(404, {'error': 'no_preview'})
                return self._send(200, jpg, 'image/jpeg')
            if path == '/api/live-jpeg':
                qs = parse_qs(parsed.query)
                color = (qs.get('color') or ['any'])[0]
                pose_name = (qs.get('pose') or ['align'])[0]
                try:
                    tol = float((qs.get('tol') or ['10'])[0])
                except ValueError:
                    tol = 10.0
                try:
                    jpg, info = manager.live_jpeg(color=color, pose_name=pose_name, orbit_trigger_deg=tol)
                except Exception as exc:  # noqa: BLE001
                    return self._send(503, {'error': str(exc)})
                if not jpg:
                    return self._send(404, {'error': 'no_preview'})
                hdr = {'X-Cube-Info': json.dumps(info, ensure_ascii=True)}
                return self._send(200, jpg, 'image/jpeg', extra_headers=hdr)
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
                    return self._send(200, manager.estop())
                if path == '/api/preview-once':
                    return self._send(200, manager.preview_once(
                        color=body.get('color', 'any'),
                        pose_name=body.get('pose_name', 'align'),
                        allow_hsv_fallback=bool(body.get('allow_hsv_fallback', False)),
                        orbit_trigger_deg=float(body.get('orbit_trigger_deg', 10.0)),
                    ))
                if path == '/api/start':
                    return self._send(200, manager.start_mission(body))
                if path == '/api/release':
                    return self._send(200, manager.release_gripper(
                        onsite_confirmed=body.get('onsite_confirmed', False)))
                if path == '/api/reset-arm':
                    return self._send(200, manager.reset_arm_pose(
                        pose_name=str(body.get('pose_name', 'search')),
                        onsite_confirmed=body.get('onsite_confirmed', False)))
                if path == '/api/manual-jog':
                    return self._send(200, manager.manual_jog(
                        pwms=body.get('pwms'),
                        duration_ms=body.get('duration_ms', 1000),
                        onsite_confirmed=body.get('onsite_confirmed', False)))
                if path == '/api/gripper-cfg':
                    return self._send(200, manager.save_gripper_cfg(
                        open_pwm=body.get('open_pwm'),
                        close_pwm=body.get('close_pwm'),
                        tip_z_offset_mm=body.get('tip_z_offset_mm', 0.0)))
                if path == '/api/stm32-diag':
                    return self._send(200, manager.read_stm32_diag())
                if path == '/api/lock-8095':
                    return self._send(200, manager.lock_8095())
            except PermissionError as exc:
                return self._send(403, {'error': str(exc)})
            except ValueError as exc:
                return self._send(400, {'error': str(exc)})
            except (RuntimeError, OSError) as exc:
                return self._send(503, {'error': f'硬件/串口异常：{exc}'})
            except Exception as exc:  # noqa: BLE001
                return self._send(500, {'error': f'服务端异常：{exc}'})
            return self._send(404, {'error': 'not found'})

    srv = BoundedHTTPServer((host, int(port)), Handler)
    srv.daemon_threads = True
    return srv


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8099)
    parser.add_argument('--chassis-config', default=str(DEFAULT_CALIB_CHASSIS_CONFIG))
    parser.add_argument('--servo-calibration', default=str(DEFAULT_SERVO_CALIBRATION_PATH))
    parser.add_argument('--serial-port', default=DEFAULT_STM32_BY_ID)
    parser.add_argument('--camera-base', default='http://127.0.0.1:8092')
    parser.add_argument('--detector-url', default=DEFAULT_DETECTOR_URL)
    parser.add_argument('--kpi-log', default=str(DEFAULT_KPI_LOG_PATH))
    args = parser.parse_args(argv)

    mgr = AutoGraspSessionManager(
        chassis_config_path=args.chassis_config,
        servo_calibration_path=args.servo_calibration,
        serial_port=args.serial_port,
        camera_base=args.camera_base,
        detector_url=args.detector_url,
        kpi_log_path=args.kpi_log or None,
    )
    srv = make_server(mgr, host=args.host, port=args.port)
    print(json.dumps(mgr.healthz()), flush=True)
    try:
        srv.serve_forever(poll_interval=0.05)
    except KeyboardInterrupt:
        pass
    finally:
        mgr.estop()
        srv.server_close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
