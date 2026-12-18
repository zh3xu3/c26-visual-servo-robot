"""Dual-mode CLI safety gates: every unverifiable input is refused, not assumed."""
import importlib
import json
from pathlib import Path

import pytest


def api():
    return importlib.import_module('visual_servo_nav.dual_mode_cli')


def _write_config(tmp_path, calibrated=False):
    payload = json.loads((Path(__file__).resolve().parents[2] / 'visual_servo_config.json')
                         .read_text(encoding='utf-8'))
    payload['calibrated'] = calibrated
    p = tmp_path / 'servo.json'
    p.write_text(json.dumps(payload), encoding='utf-8')
    return p


BASE_ARGS = ['--search-runtime', 's.json', '--grasp-runtime', 'g.json']


def test_defaults_are_dry_run_with_every_gate_off():
    args = api().build_parser().parse_args(BASE_ARGS)
    assert args.dry_run is True
    assert args.obstacle_guard is False
    assert args.require_stillstand is False
    assert args.move_arm_cruise is False
    assert args.scan is None and args.feedback is None and args.arm_feedback is None


def test_obstacle_guard_without_a_scan_source_is_refused(tmp_path):
    cfg = _write_config(tmp_path)
    args = api().build_parser().parse_args(
        BASE_ARGS + ['--config', str(cfg), '--obstacle-guard'])
    with pytest.raises(SystemExit):
        api().run(args)


def test_stillstand_without_feedback_is_refused(tmp_path):
    cfg = _write_config(tmp_path)
    args = api().build_parser().parse_args(
        BASE_ARGS + ['--config', str(cfg), '--require-stillstand'])
    with pytest.raises(SystemExit):
        api().run(args)


def test_armed_arm_move_without_pose_feedback_is_refused(tmp_path, monkeypatch):
    cfg = _write_config(tmp_path, calibrated=True)
    module = api()
    # Satisfy the two mandatory safety gates so the arm-pose gate is the one
    # under test; without this the obstacle gate refuses first.
    monkeypatch.setattr(module, 'live_producer_availability', lambda: {
        'scan': {'available': True, 'reason': 'test double'},
        'wheel_feedback': {'available': True, 'reason': 'test double'},
    })
    args = module.build_parser().parse_args(
        BASE_ARGS + ['--config', str(cfg), '--armed', '--port', '/dev/serial/by-id/x',
                     '--move-arm-cruise',
                     '--obstacle-guard', '--scan', 'live://scan',
                     '--require-stillstand', '--feedback', 'live://wheel'])
    with pytest.raises(SystemExit) as exc:
        module.run(args)
    assert 'arm-feedback' in str(exc.value)


def test_armed_without_port_is_refused(tmp_path):
    cfg = _write_config(tmp_path, calibrated=True)
    args = api().build_parser().parse_args(
        BASE_ARGS + ['--config', str(cfg), '--armed'])
    with pytest.raises(SystemExit):
        api().run(args)


def test_armed_uncalibrated_is_refused(tmp_path):
    cfg = _write_config(tmp_path, calibrated=False)
    args = api().build_parser().parse_args(
        BASE_ARGS + ['--config', str(cfg), '--armed', '--port', '/dev/serial/by-id/x'])
    with pytest.raises(SystemExit):
        api().run(args)


def test_missing_sensor_stream_file_is_refused(tmp_path):
    cfg = _write_config(tmp_path)
    args = api().build_parser().parse_args(
        BASE_ARGS + ['--config', str(cfg), '--obstacle-guard',
                     '--scan', str(tmp_path / 'absent.jsonl')])
    with pytest.raises(SystemExit):
        api().run(args)


def test_jsonl_source_reads_rows_in_order(tmp_path):
    path = tmp_path / 'stream.jsonl'
    path.write_text('\n'.join(json.dumps({'i': i}) for i in range(3)), encoding='utf-8')
    source = api().JsonlSource(path)
    assert source.next() == {'i': 0}
    assert source.next() == {'i': 1}
    assert source.next() == {'i': 2}
    assert source.next() is None


def test_jsonl_source_rejects_an_empty_file(tmp_path):
    path = tmp_path / 'empty.jsonl'
    path.write_text('', encoding='utf-8')
    with pytest.raises(ValueError):
        api().JsonlSource(path)


def test_main_reports_refusal_and_exit_code(tmp_path):
    code = api().main(BASE_ARGS + ['--config', str(tmp_path / 'absent.json')])
    assert code == 2
