"""Unit tests for the fail-safe Mission Blackbox KPI store (JSONL + CSV)."""
from __future__ import annotations

import csv
from datetime import datetime
import io
import json
import threading

import pytest

from visual_servo_nav.mission_kpi import (
    CSV_FIELDS,
    RECORD_FIELDS,
    MissionKpiStore,
    build_kpi_record,
    derive_stage_durations,
)


def _rich_snapshot(**overrides):
    snap = {
        'state': 'DONE',
        'mode': 'full_grasp',
        'color': 'red',
        'solver': 'onnx_4dof_v2',
        'fault_reason': None,
        'total_duration_s': 10.0,
        'history': [
            {'t': 0.0, 'from': 'IDLE', 'to': 'ARM_TO_SEARCH', 'reason': 'mission_started'},
            {'t': 1.5, 'from': 'ARM_TO_SEARCH', 'to': 'SCAN_NEAR', 'reason': 'arm_at_align_pose_near_scan'},
            {'t': 3.0, 'from': 'SCAN_NEAR', 'to': 'FINE_ALIGN_AND_ORBIT', 'reason': 'near_target_acquired'},
            {'t': 8.5, 'from': 'FINE_ALIGN_AND_ORBIT', 'to': 'STOP_AND_PLAN', 'reason': 'orbit_ccw(theta=+35deg)'},
            {'t': 9.5, 'from': 'STOP_AND_PLAN', 'to': 'DONE', 'reason': 'grasped'},
        ],
        'cubes_completed': 1,
        'grasp_retries': 1,
        'hardware_writes': 42,
        'id4_commanded': False,
        'grasp_xy_mm': [171.2, -2.4],
        'theta_deg': 35.5,
        'orbit_used': True,
        'grasp_x_offset_mm': 25.0,
        'grasp_y_offset_mm': -5.0,
        'final_odometry': {
            'x': 0.012,
            'y': -0.004,
            'yaw': 0.1,
            'yaw_deg': 5.7,
            'source': 'c26diag',
        },
        'verify_reason': 'cube_absent_near_spot',
    }
    snap.update(overrides)
    return snap


def _store(tmp_path, name='mission_kpi.jsonl'):
    return MissionKpiStore(tmp_path / 'logs' / name)


def test_build_record_derives_stage_durations_and_exact_schema():
    record = build_kpi_record(
        _rich_snapshot(),
        timestamp_iso='2026-12-18T01:02:03+00:00',
    )
    assert record is not None
    assert list(record.keys()) == list(RECORD_FIELDS)
    assert list(CSV_FIELDS) == list(RECORD_FIELDS)
    assert record['timestamp_iso'] == '2026-12-18T01:02:03+00:00'
    assert record['mode'] == 'full_grasp'
    assert record['color'] == 'red'
    assert record['solver'] == 'onnx_4dof_v2'
    assert record['state'] == 'DONE'
    assert record['fault_reason'] is None
    assert record['total_duration_s'] == 10.0
    assert record['cubes_completed'] == 1
    assert record['grasp_retries'] == 1
    assert record['hardware_writes'] == 42
    assert record['id4_commanded'] is False
    assert record['grasp_xy_mm'] == [171.2, -2.4]
    assert record['theta_deg'] == 35.5
    assert record['orbit_used'] is True
    assert record['grasp_x_offset_mm'] == 25.0
    assert record['grasp_y_offset_mm'] == -5.0
    assert record['final_odometry']['source'] == 'c26diag'
    assert record['verify_reason'] == 'cube_absent_near_spot'

    stages = record['stage_durations_s']
    assert stages['ARM_TO_SEARCH'] == pytest.approx(1.5)
    assert stages['SCAN_NEAR'] == pytest.approx(1.5)
    assert stages['FINE_ALIGN_AND_ORBIT'] == pytest.approx(5.5)
    assert stages['STOP_AND_PLAN'] == pytest.approx(1.0)
    assert stages['DONE'] == pytest.approx(0.5)
    assert sum(stages.values()) == pytest.approx(10.0, abs=1e-3)


def test_build_record_fallbacks_and_non_terminal_rejection():
    assert build_kpi_record({'state': 'SCAN_NEAR', 'mode': 'dry_run'}) is None
    assert build_kpi_record({'state': 'IDLE'}) is None

    snap = {
        'state': 'FAULT_STOP',
        'mode': 'align_only',
        'color': 'blue',
        'solver': 'analytic_ik',
        'fault_reason': 'near_target_lost_timeout',
        'history': [
            {'t': 0.0, 'from': 'IDLE', 'to': 'ARM_TO_SEARCH', 'reason': 'mission_started'},
            {'t': 2.0, 'from': 'ARM_TO_SEARCH', 'to': 'FINE_ALIGN_AND_ORBIT', 'reason': 'near_target_acquired'},
            {'t': 4.25, 'from': 'FINE_ALIGN_AND_ORBIT', 'to': 'FAULT_STOP', 'reason': 'near_target_lost_timeout'},
        ],
        'last_detail': 'orbit_cw(theta=-22.0deg)',
        'best_cube': {
            'color': 'blue',
            'center_xy_mm': [162.0, 9.5],
            'theta_deg': -22.0,
            'yaw_confident': True,
        },
        'last_verify': {'state': 'empty_grasp', 'reason': 'cube_still_present', 'grasp_verified': False},
        'odometry': {'x': 0.2, 'y': 0.05, 'yaw': 0.3, 'source': 'c26diag'},
        'config': {'grasp_x_offset_mm': 15.0, 'grasp_y_offset_mm': 3.0},
        'id4_commanded': False,
        'hardware_writes': 9,
    }
    rec = build_kpi_record(snap)
    assert rec is not None
    assert rec['total_duration_s'] == pytest.approx(4.25)
    assert rec['orbit_used'] is True
    assert rec['grasp_xy_mm'] == [162.0, 9.5]
    assert rec['theta_deg'] == -22.0
    assert rec['grasp_x_offset_mm'] == 15.0
    assert rec['grasp_y_offset_mm'] == 3.0
    assert rec['verify_reason'] == 'cube_still_present'
    assert rec['final_odometry']['x'] == 0.2
    assert rec['stage_durations_s']['FINE_ALIGN_AND_ORBIT'] == pytest.approx(2.25)
    assert datetime.fromisoformat(rec['timestamp_iso']).tzinfo is not None

    minimal = build_kpi_record({'state': 'ESTOP_LOCKED', 'fault_reason': 'operator_estop'})
    assert minimal is not None
    assert minimal['grasp_xy_mm'] is None
    assert minimal['theta_deg'] is None
    assert minimal['orbit_used'] is False
    assert minimal['grasp_x_offset_mm'] == 0.0
    assert minimal['grasp_y_offset_mm'] == 0.0
    assert minimal['final_odometry'] is None
    assert minimal['verify_reason'] is None
    assert minimal['stage_durations_s'] == {}


def test_derive_stage_durations_handles_repeated_stages_and_empty_history():
    assert derive_stage_durations([], 5.0) == {}
    hist = [
        {'t': 0.0, 'to': 'ARM_TO_SEARCH'},
        {'t': 1.0, 'to': 'SCAN_NEAR'},
        {'t': 2.0, 'to': 'APPROACH_FAR'},
        {'t': 3.0, 'to': 'ARM_TO_SEARCH'},
        {'t': 3.5, 'to': 'DONE'},
    ]
    stages = derive_stage_durations(hist, 4.0)
    assert stages['ARM_TO_SEARCH'] == pytest.approx(1.5)
    assert stages['SCAN_NEAR'] == pytest.approx(1.0)
    assert stages['APPROACH_FAR'] == pytest.approx(1.0)
    assert stages['DONE'] == pytest.approx(0.5)
    assert sum(stages.values()) == pytest.approx(4.0, abs=1e-3)


def test_store_persists_jsonl_reloads_and_summarizes(tmp_path):
    log_path = tmp_path / 'logs' / 'mission_kpi.jsonl'
    store = MissionKpiStore(log_path)
    recs = [
        store.record(_rich_snapshot(state='DONE', mode='full_grasp', solver='analytic_ik',
                                    total_duration_s=10.0, grasp_retries=0)),
        store.record(_rich_snapshot(state='DONE', mode='dry_run', solver='analytic_ik',
                                    total_duration_s=2.0, grasp_retries=0)),
        store.record(_rich_snapshot(state='FAULT_STOP', mode='align_only', solver='onnx_4dof',
                                    total_duration_s=4.0, grasp_retries=1,
                                    fault_reason='视觉目标丢失:timeout')),
        store.record(_rich_snapshot(state='ESTOP_LOCKED', mode='full_grasp', solver='analytic_ik',
                                    total_duration_s=1.0, grasp_retries=2,
                                    fault_reason='operator_web_estop')),
    ]
    assert all(isinstance(r, dict) for r in recs)
    assert store.record({'state': 'SCAN_NEAR', 'mode': 'dry_run'}) is None
    assert log_path.is_file()
    lines = [ln for ln in log_path.read_text(encoding='utf-8').splitlines() if ln.strip()]
    assert len(lines) == 4
    for line in lines:
        parsed = json.loads(line)
        assert list(parsed.keys()) == list(RECORD_FIELDS)
        assert datetime.fromisoformat(parsed['timestamp_iso']).tzinfo is not None

    summary = store.summary(limit=2)
    assert summary['total_runs'] == 4
    assert summary['real_runs'] == 3
    assert summary['success_count'] == 2
    assert summary['success_rate'] == pytest.approx(50.0)
    assert summary['avg_duration_s'] == pytest.approx(4.25)
    assert summary['avg_retries'] == pytest.approx(0.75)
    assert summary['solver_breakdown'] == {'analytic_ik': 3, 'onnx_4dof': 1}
    assert len(summary['recent_runs']) == 2
    assert [r['state'] for r in summary['recent_runs']] == ['ESTOP_LOCKED', 'FAULT_STOP']
    assert summary['recent_runs'][0]['fault_reason'] == 'operator_web_estop'

    all_recent = store.summary()['recent_runs']
    assert len(all_recent) == 4
    assert [r['state'] for r in all_recent] == ['ESTOP_LOCKED', 'FAULT_STOP', 'DONE', 'DONE']
    assert store.summary(limit=0)['recent_runs'] == []

    reloaded = MissionKpiStore(log_path=log_path)
    rs = reloaded.summary(limit=15)
    assert rs['total_runs'] == 4
    assert rs['success_count'] == 2
    assert rs['avg_duration_s'] == pytest.approx(4.25)
    assert rs['recent_runs'][0]['state'] == 'ESTOP_LOCKED'


def test_store_summary_empty_and_success_rate_edge_cases(tmp_path):
    store = _store(tmp_path, 'empty.jsonl')
    empty = store.summary()
    assert empty == {
        'total_runs': 0,
        'real_runs': 0,
        'success_count': 0,
        'success_rate': 0.0,
        'avg_duration_s': 0.0,
        'avg_retries': 0.0,
        'solver_breakdown': {},
        'recent_runs': [],
    }
    store.record({'state': 'DONE', 'mode': 'dry_run', 'solver': 'analytic_ik', 'total_duration_s': 1.0})
    one = store.summary()
    assert one['total_runs'] == 1 and one['real_runs'] == 0
    assert one['success_count'] == 1 and one['success_rate'] == pytest.approx(100.0)
    assert one['avg_duration_s'] == pytest.approx(1.0)
    assert one['avg_retries'] == pytest.approx(0.0)


def test_export_csv_is_clean_utf8_with_header_and_nested_json(tmp_path):
    store = _store(tmp_path, 'export.jsonl')
    store.record(_rich_snapshot())
    store.record(_rich_snapshot(
        state='FAULT_STOP',
        mode='align_only',
        fault_reason='视觉目标丢失:timeout',
        grasp_xy_mm=None,
        theta_deg=None,
        verify_reason=None,
    ))
    text = store.export_csv()
    assert isinstance(text, str)
    assert not text.startswith('\ufeff')
    lines = text.splitlines()
    assert lines[0] == ','.join(RECORD_FIELDS)
    rows = list(csv.DictReader(io.StringIO(text)))
    assert len(rows) == 2
    assert rows[0]['state'] == 'DONE'
    assert rows[0]['solver'] == 'onnx_4dof_v2'
    assert json.loads(rows[0]['stage_durations_s'])['FINE_ALIGN_AND_ORBIT'] == pytest.approx(5.5)
    assert json.loads(rows[0]['grasp_xy_mm']) == [171.2, -2.4]
    assert json.loads(rows[0]['final_odometry'])['source'] == 'c26diag'
    assert rows[0]['id4_commanded'] == 'false'
    assert rows[1]['fault_reason'] == '视觉目标丢失:timeout'
    assert rows[1]['grasp_xy_mm'] == ''
    assert rows[1]['verify_reason'] == ''
    assert store.export_csv_bytes() == text.encode('utf-8')
    empty_store = _store(tmp_path, 'no_file_yet.jsonl')
    assert empty_store.export_csv() == ','.join(RECORD_FIELDS) + '\n'


def test_fail_safe_io_errors_corrupt_lines_and_nan_sanitization(tmp_path):
    log_path = tmp_path / 'mixed.jsonl'
    good = build_kpi_record(
        _rich_snapshot(),
        timestamp_iso='2026-12-18T00:00:00+00:00',
    )
    log_path.write_text(
        json.dumps(good, ensure_ascii=False) + '\n'
        + '{not valid json\n'
        + json.dumps({'state': 'SCAN_NEAR', 'mode': 'dry_run'}) + '\n'
        + '\n'
        + json.dumps({'state': 'ESTOP_LOCKED', 'mode': 'dry_run', 'fault_reason': 'estop'}) + '\n',
        encoding='utf-8',
    )
    store = MissionKpiStore(log_path)
    assert store.summary()['total_runs'] == 2

    # Pointing the log at a directory makes every append fail cleanly.
    bad_path = tmp_path / 'path_is_a_directory'
    bad_path.mkdir()
    bad_store = MissionKpiStore(bad_path)
    rec = bad_store.record({
        'state': 'DONE',
        'mode': 'dry_run',
        'solver': 'analytic_ik',
        'total_duration_s': float('nan'),
        'theta_deg': float('inf'),
        'odometry': {'x': float('nan'), 'y': 0.1, 'yaw': 0.0},
        'history': [{'t': 0.0, 'to': 'DONE'}],
    })
    assert rec is not None
    assert bad_store.last_io_error
    assert rec['total_duration_s'] == 0.0
    assert rec['theta_deg'] is None
    assert rec['final_odometry']['x'] is None
    assert bad_store.summary()['total_runs'] == 1
    out = bad_store.export_csv()
    assert out.splitlines()[0] == ','.join(RECORD_FIELDS)
    assert len(list(csv.DictReader(io.StringIO(out)))) == 1

    mem = MissionKpiStore.in_memory()
    mem.record(_rich_snapshot())
    assert mem.summary()['total_runs'] == 1
    assert mem.path is None


def test_store_concurrent_records_are_not_lost(tmp_path):
    store = _store(tmp_path, 'concurrent.jsonl')
    errors = []

    def worker(i):
        try:
            store.record(_rich_snapshot(total_duration_s=float(i), cubes_completed=i))
        except Exception as exc:  # pragma: no cover - fail-safe assertion
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(1, 13)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)
    assert errors == []
    assert store.summary()['total_runs'] == 12
    lines = [ln for ln in store.path.read_text(encoding='utf-8').splitlines() if ln.strip()]
    assert len(lines) == 12
