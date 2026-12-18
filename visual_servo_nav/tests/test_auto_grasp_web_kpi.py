"""Integration tests for 8099 Mission Blackbox KPI routes and tactical/KPI frontend."""
from __future__ import annotations

from contextlib import contextmanager
import copy
import csv
import http.client
import io
import json
from pathlib import Path
import shutil
import subprocess
import threading
import time

import numpy as np
import pytest

from calibration.arm_hand_eye_tool import DEFAULT_EYE_IN_HAND, GRIPPER_CALIB_SCHEMA
from visual_servo_nav import auto_grasp_web as web_mod
from visual_servo_nav.auto_grasp_web import AutoGraspSessionManager, make_server, render_page
from visual_servo_nav.mission_kpi import CSV_FIELDS, RECORD_FIELDS


def _write_calibrated_servo(tmp_path):
    p = tmp_path / 'servo_calibration.json'
    p.write_text(json.dumps({
        'schema': 'c26-arm-servo-calib-v1',
        'channels': {},
        'gripper': {
            'schema': GRIPPER_CALIB_SCHEMA,
            'open_pwm': 1250,
            'close_pwm': 1750,
            'tip_z_offset_mm': -10.0,
        },
    }), encoding='utf-8')
    return p


def _write_calibrated_chassis(tmp_path):
    base_tpl = json.loads(
        (DEFAULT_EYE_IN_HAND.parents[1] / 'visual_servo_config.json').read_text(encoding='utf-8')
    )
    base_tpl['calibrated'] = True
    p = tmp_path / 'visual_servo_config_calibrated.json'
    p.write_text(json.dumps(base_tpl), encoding='utf-8')
    return p


def _make_manager(tmp_path, *, kpi_log_path='default', **kwargs):
    servo_path = _write_calibrated_servo(tmp_path)
    chassis_path = _write_calibrated_chassis(tmp_path)
    img = np.full((480, 640, 3), 200, dtype=np.uint8)
    if kpi_log_path == 'default':
        kpi_log_path = tmp_path / 'mission_kpi.jsonl'

    def _forbidden_link_factory(*args, **kw):
        raise AssertionError('read-only GET endpoints must never open the serial/hardware link')

    mgr_kwargs = {
        'chassis_config_path': chassis_path,
        'servo_calibration_path': servo_path,
        'frame_source': lambda: {'bgr': img, 'frame_id': 7, 'age_s': 0.01},
        'detector_fetch': lambda: {
            'model': 'frozen320', 'frame_id': 7, 'frame_age_s': 0.01, 'detections': [],
        },
        'link_factory': _forbidden_link_factory,
        'check_8095_fn': lambda: (True, None),
        'kpi_log_path': kpi_log_path,
    }
    mgr_kwargs.update(kwargs)
    return AutoGraspSessionManager(**mgr_kwargs)


@contextmanager
def _serve(mgr):
    srv = make_server(mgr, port=0)
    th = threading.Thread(
        target=srv.serve_forever, kwargs={'poll_interval': 0.02}, daemon=True)
    th.start()
    try:
        yield srv
    finally:
        try:
            mgr.estop()
        except Exception:
            pass
        srv.shutdown()
        srv.server_close()


def _request(srv, method, path, payload=None):
    conn = http.client.HTTPConnection('127.0.0.1', srv.server_port, timeout=10)
    try:
        body = None if payload is None else json.dumps(payload)
        headers = {} if payload is None else {'Content-Type': 'application/json'}
        conn.request(method, path, body, headers)
        resp = conn.getresponse()
        raw = resp.read()
        return resp.status, {k.lower(): v for k, v in resp.getheaders()}, raw
    finally:
        conn.close()


def _wait_until(predicate, *, timeout=5.0, interval=0.02):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return bool(predicate())


def _json_lines(path):
    if not Path(path).is_file():
        return []
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding='utf-8').splitlines()
        if line.strip()
    ]


class _FakeMissionController:
    """Deterministic controller stand-in exercising manager logging + optional snapshot fields."""

    include_future_fields = True

    def __init__(self, **kwargs):
        self.config = kwargs['config']
        self.orbiting = False
        self.last_detail = 'ready'
        self.last_scene = None
        self.last_grasp_xy_mm = None
        self.last_verify = None
        self.fault_reason = None
        self.calls = 0
        self.state = 'IDLE'
        self._snap = None

    def step(self):
        self.calls += 1
        if self.calls == 1:
            self.orbiting = True
            self.last_detail = 'orbit_ccw(theta=+33.5deg, X=171.0, Y=-2.0)'
            self.last_scene = {'best': {
                'color': 'red',
                'center_xy_mm': [171.0, -2.0],
                'theta_deg': 33.5,
                'yaw_confident': True,
            }}
        elif self.calls == 2:
            self.orbiting = False
            self.last_detail = 'aligned(X=171.0, Y=-2.0, theta=+1.0deg)'
            self.last_grasp_xy_mm = [171.0, -2.0]
        elif self.calls == 3:
            self.last_verify = {
                'state': 'grasped',
                'reason': 'visual_verify_cube_absent',
                'grasp_verified': True,
            }
        return self.state

    def run(self, *, max_steps=600):
        for _ in range(3):
            self.step()
        self.state = 'DONE'
        snap = {
            'state': 'DONE',
            'terminal': True,
            'mode': self.config.mode,
            'motion_enabled': False,
            'color': self.config.color,
            'solver': self.config.solver,
            'orbiting': False,
            'last_detail': self.last_detail,
            'fault_reason': None,
            'best_cube': None,
            'last_verify': copy.deepcopy(self.last_verify),
            'odometry': {
                'x': 0.03, 'y': -0.01, 'yaw': 0.05, 'yaw_deg': 2.86,
                'source': 'commanded', 'updates': 2,
            },
            'cubes_completed': 1,
            'target_cubes': 1,
            'return_to_drop': False,
            'drop_zone_xy_m': [0.0, 0.0],
            'grasp_retries': 0,
            'hardware_writes': 0,
            'id4_commanded': False,
            'history': [
                {'t': 0.0, 'from': 'IDLE', 'to': 'ARM_TO_SEARCH', 'reason': 'mission_started'},
                {'t': 1.0, 'from': 'ARM_TO_SEARCH', 'to': 'FINE_ALIGN_AND_ORBIT',
                 'reason': 'near_target_acquired'},
                {'t': 3.5, 'from': 'FINE_ALIGN_AND_ORBIT', 'to': 'STOP_AND_PLAN',
                 'reason': 'aligned'},
                {'t': 4.0, 'from': 'STOP_AND_PLAN', 'to': 'DONE',
                 'reason': 'visual_verify_cube_absent'},
            ],
        }
        if self.include_future_fields:
            snap['active_detector_model'] = 'yolo26n_v2'
            snap['locked_target_xy_mm'] = [171.0, -2.0]
            snap['needs_orbit'] = True
        self._snap = snap
        return copy.deepcopy(snap)

    def snapshot(self):
        if self._snap is not None:
            return copy.deepcopy(self._snap)
        return {
            'state': self.state,
            'terminal': False,
            'mode': self.config.mode,
            'color': self.config.color,
            'solver': self.config.solver,
            'orbiting': self.orbiting,
            'fault_reason': self.fault_reason,
            'history': [],
        }

    def overlay_jpeg(self):
        return None


def test_read_only_kpi_routes_preserve_cold_boot_invariants(tmp_path):
    mgr = _make_manager(tmp_path)
    log_path = tmp_path / 'mission_kpi.jsonl'
    assert mgr.kpi_store.path == log_path
    with _serve(mgr) as srv:
        st, _, raw = _request(srv, 'GET', '/healthz')
        assert st == 200
        hz = json.loads(raw)
        assert hz == {
            'ok': True, 'port': 8099, 'running': False,
            'motion_enabled': False, 'unlocked': False,
        }
        assert mgr._controller is None
        assert not log_path.exists()

        st, headers, raw = _request(srv, 'GET', '/api/status')
        assert st == 200
        assert headers['content-type'].startswith('application/json')
        status = json.loads(raw)
        assert status['running'] is False
        assert status['motion_enabled'] is False
        assert status['readiness']['chassis_calibrated'] is True
        assert status['readiness']['gripper_calibrated'] is True
        brief = status['kpi']
        for key in (
            'total_runs', 'real_runs', 'success_count', 'success_rate',
            'avg_duration_s', 'avg_retries', 'solver_breakdown',
        ):
            assert key in brief
        assert brief['total_runs'] == 0
        assert brief['real_runs'] == 0
        assert brief['success_count'] == 0
        assert brief['success_rate'] == 0.0
        assert brief['avg_duration_s'] == 0.0
        assert brief['avg_retries'] == 0.0
        assert brief['solver_breakdown'] == {}
        assert 'recent_runs' not in brief  # /api/status stays brief and memory-cached

        st, _, raw = _request(srv, 'GET', '/api/kpi')
        assert st == 200
        kpi = json.loads(raw)
        assert kpi['total_runs'] == 0
        assert kpi['real_runs'] == 0
        assert kpi['success_count'] == 0
        assert kpi['success_rate'] == 0.0
        assert kpi['avg_duration_s'] == 0.0
        assert kpi['avg_retries'] == 0.0
        assert kpi['solver_breakdown'] == {}
        assert kpi['recent_runs'] == []

        st, headers, raw = _request(srv, 'GET', '/api/kpi-export.csv')
        assert st == 200
        assert headers['content-type'].startswith('text/csv')
        assert 'attachment' in headers['content-disposition']
        assert 'mission_kpi.csv' in headers['content-disposition']
        text = raw.decode('utf-8')
        assert not text.startswith('\ufeff')
        assert text.splitlines()[0] == ','.join(CSV_FIELDS)
        assert list(csv.DictReader(io.StringIO(text))) == []

        st, _, raw = _request(srv, 'GET', '/')
        assert st == 200
        page = raw.decode('utf-8')
        assert '<canvas id="tactical-map"' in page
        assert 'href="/api/kpi-export.csv"' in page
        assert '导出 CSV' in page
        assert not log_path.exists()

        # E-stop before any mission must not fabricate a KPI record or open serial.
        st, _, raw = _request(srv, 'POST', '/api/estop', {})
        assert st == 200
        assert json.loads(raw)['running'] is False
        st, _, raw = _request(srv, 'GET', '/api/kpi')
        assert json.loads(raw)['total_runs'] == 0
        assert not log_path.exists()
        st, _, raw = _request(srv, 'GET', '/healthz')
        assert json.loads(raw)['unlocked'] is False
        assert mgr._motion_enabled is False


def test_dry_run_terminal_mission_autologs_once_and_updates_routes(tmp_path):
    mgr = _make_manager(tmp_path)
    log_path = tmp_path / 'mission_kpi.jsonl'
    with _serve(mgr) as srv:
        st, _, raw = _request(srv, 'POST', '/api/start', {
            'mode': 'dry_run',
            'color': 'red',
            'solver': 'onnx_4dof_v2',
            'smart_search': False,
            'max_steps': 4,
        })
        assert st == 200, raw
        assert _wait_until(
            lambda: (not mgr._running) and mgr.kpi_store.summary()['total_runs'] >= 1,
            timeout=6.0,
        )
        records = _json_lines(log_path)
        assert len(records) == 1
        rec = records[0]
        assert list(rec.keys()) == list(RECORD_FIELDS)
        assert rec['state'] == 'FAULT_STOP'
        assert rec['mode'] == 'dry_run'
        assert rec['color'] == 'red'
        assert rec['solver'] == 'onnx_4dof_v2'
        assert 'max_steps_reached' in (rec['fault_reason'] or '')
        assert rec['cubes_completed'] == 0
        assert rec['grasp_retries'] == 0
        assert rec['hardware_writes'] == 0
        assert rec['id4_commanded'] is False
        assert rec['grasp_x_offset_mm'] == 0.0
        assert rec['grasp_y_offset_mm'] == 0.0
        assert rec['orbit_used'] is False
        assert rec['final_odometry']['source'] == 'commanded'
        assert rec['total_duration_s'] >= 0.0
        assert isinstance(rec['stage_durations_s'], dict)
        assert sum(rec['stage_durations_s'].values()) == pytest.approx(
            rec['total_duration_s'], abs=0.02)

        st, _, raw = _request(srv, 'GET', '/api/kpi')
        assert st == 200
        summary = json.loads(raw)
        assert summary['total_runs'] == 1
        assert summary['real_runs'] == 0
        assert summary['success_count'] == 0
        assert summary['success_rate'] == 0.0
        assert summary['solver_breakdown'] == {'onnx_4dof_v2': 1}
        assert len(summary['recent_runs']) == 1
        assert summary['recent_runs'][0]['state'] == 'FAULT_STOP'

        st, _, raw = _request(srv, 'GET', '/api/status')
        assert st == 200
        status = json.loads(raw)
        assert status['kpi']['total_runs'] == 1
        assert status['kpi']['avg_duration_s'] == pytest.approx(rec['total_duration_s'], abs=0.01)
        assert status['motion_enabled'] is False
        assert status['running'] is False

        st, _, raw = _request(srv, 'GET', '/api/kpi-export.csv')
        assert st == 200
        rows = list(csv.DictReader(io.StringIO(raw.decode('utf-8'))))
        assert len(rows) == 1
        assert rows[0]['state'] == 'FAULT_STOP'

        # Post-terminal estop must not append a duplicate for the finished run.
        st, _, raw = _request(srv, 'POST', '/api/estop', {})
        assert st == 200
        time.sleep(0.15)
        assert len(_json_lines(log_path)) == 1
        assert mgr.kpi_store.summary()['total_runs'] == 1
        st, _, raw = _request(srv, 'GET', '/healthz')
        assert json.loads(raw)['unlocked'] is False


def test_estop_during_mission_logs_exactly_one_record_per_run(tmp_path):
    mgr = _make_manager(tmp_path)
    log_path = tmp_path / 'mission_kpi.jsonl'
    with _serve(mgr) as srv:
        for run_index in range(2):
            st, _, raw = _request(srv, 'POST', '/api/start', {
                'mode': 'dry_run',
                'smart_search': False,
                'max_steps': 500,
            })
            assert st == 200, raw
            assert _wait_until(lambda: mgr._running and mgr._active_run is not None, timeout=3.0)
            st, _, raw = _request(srv, 'POST', '/api/estop', {})
            assert st == 200, raw
            estop_status = json.loads(raw)
            assert estop_status['running'] is False
            worker = mgr._worker
            if worker is not None:
                worker.join(timeout=3.0)
            assert _wait_until(
                lambda n=run_index + 1: mgr.kpi_store.summary()['total_runs'] == n,
                timeout=3.0,
            )
            time.sleep(0.1)
            # Repeated estops and the worker's finally block must not double-log.
            _request(srv, 'POST', '/api/estop', {})
            time.sleep(0.08)
            records = _json_lines(log_path)
            assert len(records) == run_index + 1
            rec = records[-1]
            assert rec['state'] == 'ESTOP_LOCKED'
            assert rec['mode'] == 'dry_run'
            assert rec['fault_reason'] == 'operator_web_estop'
            assert isinstance(rec['stage_durations_s'], dict)
            assert sum(rec['stage_durations_s'].values()) == pytest.approx(
                rec['total_duration_s'], abs=0.02)
        assert mgr.kpi_store.summary()['total_runs'] == 2
        st, _, raw = _request(srv, 'GET', '/api/kpi')
        data = json.loads(raw)
        assert data['total_runs'] == 2
        assert all(r['state'] == 'ESTOP_LOCKED' for r in data['recent_runs'])
        assert mgr._motion_enabled is False


def test_logging_handles_future_snapshot_fields_and_absent_fallbacks(tmp_path, monkeypatch):
    monkeypatch.setattr(web_mod, 'AutoGraspController', _FakeMissionController)
    mgr = _make_manager(tmp_path)
    log_path = tmp_path / 'mission_kpi.jsonl'
    with _serve(mgr) as srv:
        # Present optional future snapshot fields: passed through /api/status, resolved in KPI.
        st, _, raw = _request(srv, 'POST', '/api/start', {
            'mode': 'dry_run', 'color': 'red', 'solver': 'onnx_4dof_v2',
        })
        assert st == 200, raw
        assert _wait_until(
            lambda: (not mgr._running) and mgr.kpi_store.summary()['total_runs'] >= 1,
            timeout=3.0,
        )
        st, _, raw = _request(srv, 'GET', '/api/status')
        status = json.loads(raw)
        mission = status['mission']
        assert mission['active_detector_model'] == 'yolo26n_v2'
        assert mission['locked_target_xy_mm'] == [171.0, -2.0]
        assert mission['needs_orbit'] is True
        assert status['kpi']['total_runs'] == 1
        assert status['kpi']['success_count'] == 1
        assert status['kpi']['success_rate'] == pytest.approx(100.0)

        rec = _json_lines(log_path)[0]
        assert rec['state'] == 'DONE'
        assert rec['mode'] == 'dry_run'
        assert rec['solver'] == 'onnx_4dof_v2'
        assert rec['total_duration_s'] == pytest.approx(4.0)
        assert rec['stage_durations_s']['FINE_ALIGN_AND_ORBIT'] == pytest.approx(2.5)
        assert rec['stage_durations_s']['STOP_AND_PLAN'] == pytest.approx(0.5)
        assert rec['stage_durations_s']['DONE'] == pytest.approx(0.0)
        assert rec['grasp_xy_mm'] == [171.0, -2.0]
        assert rec['theta_deg'] == pytest.approx(33.5)
        assert rec['orbit_used'] is True
        assert rec['cubes_completed'] == 1
        assert rec['verify_reason'] == 'visual_verify_cube_absent'
        assert rec['final_odometry']['x'] == 0.03
        assert rec['id4_commanded'] is False

        # Absent optional future fields must degrade gracefully (no 500 / no JS assumptions).
        _FakeMissionController.include_future_fields = False
        st, _, raw = _request(srv, 'POST', '/api/start', {
            'mode': 'dry_run', 'color': 'any', 'solver': 'analytic_ik',
        })
        assert st == 200, raw
        assert _wait_until(
            lambda: (not mgr._running) and mgr.kpi_store.summary()['total_runs'] >= 2,
            timeout=3.0,
        )
        st, _, raw = _request(srv, 'GET', '/api/status')
        assert st == 200
        status = json.loads(raw)
        assert 'active_detector_model' not in status['mission']
        assert 'locked_target_xy_mm' not in status['mission']
        assert status['kpi']['total_runs'] == 2
        assert status['kpi']['success_count'] == 2

        st, _, raw = _request(srv, 'GET', '/api/kpi?limit=1')
        assert st == 200
        limited = json.loads(raw)
        assert limited['total_runs'] == 2
        assert len(limited['recent_runs']) == 1
        st, _, raw = _request(srv, 'GET', '/api/kpi?limit=not-a-number')
        assert st == 200
        assert json.loads(raw)['total_runs'] == 2
        st, _, raw = _request(srv, 'GET', '/api/kpi-export.csv')
        rows = list(csv.DictReader(io.StringIO(raw.decode('utf-8'))))
        assert len(rows) == 2
        assert rows[0]['state'] == 'DONE'
        assert rows[1]['solver'] == 'analytic_ik'


def test_io_failure_and_store_exception_never_break_mission(tmp_path, monkeypatch):
    monkeypatch.setattr(web_mod, 'AutoGraspController', _FakeMissionController)
    _FakeMissionController.include_future_fields = False

    # 1) Log path is a directory: append fails, but in-memory KPI still works.
    bad_dir = tmp_path / 'kpi_is_directory'
    bad_dir.mkdir()
    mgr = _make_manager(tmp_path, kpi_log_path=bad_dir)
    with _serve(mgr) as srv:
        st, _, raw = _request(srv, 'POST', '/api/start', {'mode': 'dry_run'})
        assert st == 200, raw
        assert _wait_until(
            lambda: (not mgr._running) and mgr.kpi_store.summary()['total_runs'] >= 1,
            timeout=3.0,
        )
        assert mgr.kpi_store.last_io_error
        st, _, raw = _request(srv, 'GET', '/api/status')
        assert st == 200
        assert json.loads(raw)['last_error'] is None
        st, _, raw = _request(srv, 'GET', '/api/kpi')
        assert st == 200 and json.loads(raw)['total_runs'] == 1
        st, _, raw = _request(srv, 'GET', '/api/kpi-export.csv')
        assert st == 200
        assert len(list(csv.DictReader(io.StringIO(raw.decode('utf-8'))))) == 1

    # 2) Even if store.record itself raises unexpectedly, the worker and API stay healthy.
    mgr2 = _make_manager(tmp_path, kpi_log_path=tmp_path / 'second.jsonl')

    def _boom(*args, **kwargs):
        raise RuntimeError('simulated blackbox write explosion')

    mgr2.kpi_store.record = _boom
    with _serve(mgr2) as srv:
        st, _, raw = _request(srv, 'POST', '/api/start', {'mode': 'dry_run'})
        assert st == 200, raw
        assert _wait_until(lambda: not mgr2._running, timeout=3.0)
        st, _, raw = _request(srv, 'GET', '/api/status')
        assert st == 200
        assert json.loads(raw)['last_error'] is None
        st, _, raw = _request(srv, 'GET', '/api/kpi')
        assert st == 200 and json.loads(raw)['total_runs'] == 0
        st, _, raw = _request(srv, 'GET', '/api/kpi-export.csv')
        assert st == 200
        assert raw.decode('utf-8').splitlines()[0] == ','.join(CSV_FIELDS)


def test_frontend_tactical_map_kpi_dashboard_tokens_and_node_syntax(tmp_path):
    page = render_page()
    assert 'http://' not in page
    assert 'https://' not in page
    assert '{{' not in page
    for token in (
        '<canvas id="tactical-map"',
        'getContext(\'2d\')',
        'id="tactical-map-meta"',
        'id="kpi-card"',
        'id="kpi-success-rate"',
        'id="kpi-avg-duration"',
        'id="kpi-runs-body"',
        'id="kpi-export"',
        'href="/api/kpi-export.csv"',
        'download="mission_kpi.csv"',
        '导出 CSV',
        '<th>时间</th>',
        '<th>求解器</th>',
        '<th>状态</th>',
        '<th>耗时</th>',
        '<th>详情</th>',
        '实时战术小地图',
        'Mission Blackbox KPI Dashboard',
    ):
        assert token in page, f'missing {token!r} in rendered page'

    script = page[page.index('<script>') + len('<script>'):page.index('</script>')]
    for token in (
        'MAX_TRAIL_POINTS=120',
        'slice(-MAX_TRAIL_POINTS)',
        'CUBE_SIZE_MM=30',
        'MAP_TARGET_X_MM=170',
        'MAP_TARGET_Y_MM=0',
        'needs_orbit',
        'orbiting',
        'return_to_drop',
        'drop_zone_xy_m',
        'active_detector_model',
        'locked_target_xy_mm',
        'ctx.arc(',
        'ctx.rotate(',
        'renderTacticalMap',
        'renderKpi',
        '/api/kpi',
        '/api/kpi-export.csv',
        '导出 CSV',
        'recent_runs',
        'success_rate',
        'avg_duration_s',
        'solver_breakdown',
        'resetMissionMap',
    ):
        assert token in script, f'missing {token!r} in rendered JS'
    assert '${' not in script

    node = shutil.which('node')
    assert node is not None, 'node is required to validate rendered frontend JS syntax'
    js_path = tmp_path / 'console8099_kpi.js'
    js_path.write_text(script, encoding='utf-8')
    proc = subprocess.run(
        [node, '--check', str(js_path)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stderr.strip() == ''
