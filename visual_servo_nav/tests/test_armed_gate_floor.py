"""Release gate: the armed CLI must refuse unless both safety gates have live producers.

The old CLI treated ``--obstacle-guard`` and ``--require-stillstand`` as optional
opt-ins, so an armed run could start the chassis with no obstacle coverage and no
standstill proof. Worse, a JSONL *recording* could satisfy either flag, which is
replayed evidence, not a live sensor.

This suite encodes:
  * armed runs require both gates;
  * a gate only counts when backed by a **live** producer, not a JSONL fixture;
  * JSONL fixtures keep working for dry-run replay and never authorize motion;
  * the hardware entrypoint fails closed with an explicit reason when no verified
    live producer exists.
"""
import importlib
import json
from pathlib import Path

import pytest


def api():
    return importlib.import_module('visual_servo_nav.dual_mode_cli')


BASE = ['--search-runtime', 's.json', '--grasp-runtime', 'g.json']


def _write_config(tmp_path, calibrated=True):
    payload = json.loads((Path(__file__).resolve().parents[2] / 'visual_servo_config.json')
                         .read_text(encoding='utf-8'))
    payload['calibrated'] = calibrated
    p = tmp_path / 'servo.json'
    p.write_text(json.dumps(payload), encoding='utf-8')
    return p


def _jsonl(tmp_path, name, rows):
    p = tmp_path / name
    p.write_text('\n'.join(json.dumps(r) for r in rows), encoding='utf-8')
    return p


ARMED = ['--armed', '--port', '/dev/serial/by-id/usb-stm32']


def test_armed_without_both_gates_is_refused(tmp_path):
    cfg = _write_config(tmp_path)
    args = api().build_parser().parse_args(
        BASE + ['--config', str(cfg)] + ARMED)
    with pytest.raises(SystemExit) as exc:
        api().run(args)
    text = str(exc.value)
    assert 'obstacle' in text.lower() or 'stillstand' in text.lower()


def test_armed_with_only_stillstand_is_refused(tmp_path):
    cfg = _write_config(tmp_path)
    fb = _jsonl(tmp_path, 'fb.jsonl', [
        {'captured_at': 0.0, 'wheel_speeds': [0., 0., 0., 0.], 'age_s': 0.0, 'seq': 1}])
    args = api().build_parser().parse_args(
        BASE + ['--config', str(cfg)] + ARMED
        + ['--require-stillstand', '--feedback', str(fb)])
    with pytest.raises(SystemExit) as exc:
        api().run(args)
    assert 'obstacle' in str(exc.value).lower()


def test_armed_with_only_obstacle_guard_is_refused(tmp_path):
    cfg = _write_config(tmp_path)
    scan = _jsonl(tmp_path, 'scan.jsonl', [
        {'ranges': [5.0] * 360, 'angle_min': -3.14159, 'angle_increment': 0.01745,
         'mount_yaw': 0.0, 'age_s': 0.0}])
    args = api().build_parser().parse_args(
        BASE + ['--config', str(cfg)] + ARMED
        + ['--obstacle-guard', '--scan', str(scan)])
    with pytest.raises(SystemExit) as exc:
        api().run(args)
    assert 'stillstand' in str(exc.value).lower()


def test_armed_with_jsonl_fixtures_is_refused_as_not_live(tmp_path):
    """A recorded JSONL is replay evidence; it may not authorize real motion."""
    cfg = _write_config(tmp_path)
    fb = _jsonl(tmp_path, 'fb.jsonl', [
        {'captured_at': 0.0, 'wheel_speeds': [0., 0., 0., 0.], 'age_s': 0.0, 'seq': 1}])
    scan = _jsonl(tmp_path, 'scan.jsonl', [
        {'ranges': [5.0] * 360, 'angle_min': -3.14159, 'angle_increment': 0.01745,
         'mount_yaw': 0.0, 'age_s': 0.0}])
    args = api().build_parser().parse_args(
        BASE + ['--config', str(cfg)] + ARMED
        + ['--obstacle-guard', '--scan', str(scan)]
        + ['--require-stillstand', '--feedback', str(fb)])
    with pytest.raises(SystemExit) as exc:
        api().run(args)
    text = str(exc.value).lower()
    assert 'live' in text or 'replay' in text or 'producer' in text


def test_armed_is_refused_when_no_live_producer_is_registered(tmp_path):
    """With no verified live producer on this host, the hardware entrypoint blocks."""
    cfg = _write_config(tmp_path)
    availability = api().live_producer_availability()
    assert availability['scan']['available'] is False
    assert availability['wheel_feedback']['available'] is False
    args = api().build_parser().parse_args(BASE + ['--config', str(cfg)] + ARMED)
    with pytest.raises(SystemExit):
        api().run(args)


def test_availability_report_names_the_missing_interfaces():
    report = api().live_producer_availability()
    scan = report['scan']['reason']
    feedback = report['wheel_feedback']['reason']
    assert isinstance(scan, str) and scan
    assert isinstance(feedback, str) and feedback


def test_dry_run_with_jsonl_fixtures_still_works(tmp_path, monkeypatch):
    """Replay stays usable: fixtures are accepted only in dry-run."""
    cfg = _write_config(tmp_path, calibrated=False)
    fb = _jsonl(tmp_path, 'fb.jsonl', [
        {'captured_at': i * .1, 'wheel_speeds': [0., 0., 0., 0.], 'age_s': 0.0,
         'seq': i + 1} for i in range(6)])
    scan = _jsonl(tmp_path, 'scan.jsonl', [
        {'ranges': [5.0] * 360, 'angle_min': -3.14159, 'angle_increment': 0.01745,
         'mount_yaw': 0.0, 'age_s': 0.0} for _ in range(6)])
    module = api()
    args = module.build_parser().parse_args(
        BASE + ['--config', str(cfg), '--max-frames', '0',
                '--obstacle-guard', '--scan', str(scan),
                '--require-stillstand', '--feedback', str(fb)])
    assert args.dry_run is True


def test_dry_run_without_gates_is_allowed(tmp_path):
    args = api().build_parser().parse_args(BASE + ['--config', 'x.json'])
    assert args.dry_run is True
    assert args.obstacle_guard is False


def test_live_producer_flags_are_declared_but_not_satisfied_by_jsonl(tmp_path):
    """The CLI must distinguish a producer kind from a replayed file."""
    module = api()
    args = module.build_parser().parse_args(
        BASE + ['--config', 'x.json', '--scan', 'live://laser'])
    assert args.scan == 'live://laser'
    assert module.is_replay_path(args.scan) is False
    assert module.is_replay_path(str(tmp_path / 'x.jsonl')) is True
