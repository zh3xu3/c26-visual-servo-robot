"""CLI gate: dry run by default, arming needs calibration + port."""
import importlib
import json
from pathlib import Path

import pytest


def api():
    return importlib.import_module('visual_servo_nav.cli')


def payload(calibrated):
    data = json.loads((Path(__file__).resolve().parents[2] / 'visual_servo_config.json')
                      .read_text(encoding='utf-8'))
    data['calibrated'] = calibrated
    return data


def test_parser_defaults_to_dry_run():
    args = api().build_parser().parse_args([])
    assert args.dry_run is True
    assert args.port is None
    assert args.source == 'http'


def test_armed_flag_clears_dry_run_but_still_needs_a_port(tmp_path):
    config_path = tmp_path / 'c.json'
    config_path.write_text(json.dumps(payload(True)), encoding='utf-8')
    args = api().build_parser().parse_args(
        ['--armed', '--config', str(config_path)])
    assert args.dry_run is False

    module = api()
    config = importlib.import_module('visual_servo_nav.config').load_config(config_path)
    with pytest.raises(SystemExit):
        module._guard_arming(args, config)


def test_armed_with_port_but_uncalibrated_config_is_refused(tmp_path):
    config_path = tmp_path / 'c.json'
    config_path.write_text(json.dumps(payload(False)), encoding='utf-8')
    args = api().build_parser().parse_args(
        ['--armed', '--port', '/dev/serial/by-id/usb-STLink', '--config', str(config_path)])
    config = importlib.import_module('visual_servo_nav.config').load_config(config_path)
    with pytest.raises(SystemExit):
        api()._guard_arming(args, config)


def test_armed_with_port_and_calibration_is_allowed(tmp_path):
    config_path = tmp_path / 'c.json'
    config_path.write_text(json.dumps(payload(True)), encoding='utf-8')
    args = api().build_parser().parse_args(
        ['--armed', '--port', '/dev/serial/by-id/usb-STLink', '--config', str(config_path)])
    config = importlib.import_module('visual_servo_nav.config').load_config(config_path)
    assert api()._guard_arming(args, config) is True


def test_dry_run_guard_never_arms():
    args = api().build_parser().parse_args([])
    assert api()._guard_arming(args, object()) is False


def test_main_reports_refusal_for_a_missing_config(tmp_path, capsys):
    code = api().main(['--config', str(tmp_path / 'absent.json')])
    assert code == 2
    assert 'refused' in capsys.readouterr().err


def test_detector_bridge_rejects_a_detector_without_infer():
    pipeline = importlib.import_module('visual_servo_nav.pipeline')
    with pytest.raises(ValueError):
        pipeline.DetectorBridge(object())


def test_detector_bridge_requires_the_accepted_list():
    pipeline = importlib.import_module('visual_servo_nav.pipeline')

    class Bad:
        def infer(self, rgb):
            return {'status': 'unknown'}

    with pytest.raises(ValueError):
        pipeline.DetectorBridge(Bad()).detect(None)


def test_trace_writer_appends_one_json_row_per_call(tmp_path):
    pipeline = importlib.import_module('visual_servo_nav.pipeline')
    path = tmp_path / 'trace.jsonl'
    with pipeline.TraceWriter(path) as writer:
        writer({'state': 'APPROACH', 'vx': .1})
        writer({'state': 'ARRIVED', 'vx': 0.})
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
    assert [r['state'] for r in rows] == ['APPROACH', 'ARRIVED']


def test_wait_for_arm_refuses_when_controller_never_confirms():
    class UnconfirmedLink:
        def __init__(self):
            self.armed = False
            self.requested = 0
            self.stops = 0

        def request_arm(self):
            self.requested += 1
            return True

        def stop(self):
            self.stops += 1
            return True

    link = UnconfirmedLink()
    with pytest.raises(SystemExit):
        api()._wait_for_arm(link, timeout_s=0.03, poll_s=0.005)
    assert link.requested == 1
    assert link.stops == 1


def test_wait_for_arm_succeeds_once_link_confirms_armed():
    class DelayedLink:
        def __init__(self):
            self.checks = 0
            self.requested = 0

        @property
        def armed(self):
            self.checks += 1
            return self.checks >= 2

        def request_arm(self):
            self.requested += 1
            return True

        def stop(self):
            raise AssertionError('must not stop when handshake succeeds')

    link = DelayedLink()
    api()._wait_for_arm(link, timeout_s=0.1, poll_s=0.005)
    assert link.requested == 1


def test_lidar_flag_fails_closed_without_provider(tmp_path):
    config_path = tmp_path / 'c.json'
    config_path.write_text(json.dumps(payload(False)), encoding='utf-8')
    args = api().build_parser().parse_args(
        ['--config', str(config_path), '--runtime', 'fake.json', '--lidar'])
    with pytest.raises(SystemExit) as exc_info:
        api().run(args)
    assert 'lidar' in str(exc_info.value).lower()


def test_color_override_does_not_write_file_into_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / 'c.json'
    config_path.write_text(json.dumps(payload(False)), encoding='utf-8')
    module = api()

    class EmptySource:
        def grab(self):
            return None

    class DummyDetector:
        def infer(self, rgb):
            return {'accepted': [], 'rejected': []}

    monkeypatch.setattr(module, 'load_detector', lambda _: DummyDetector())
    monkeypatch.setattr(module, 'open_source', lambda *a, **kw: EmptySource())
    args = module.build_parser().parse_args(
        ['--config', str(config_path), '--runtime', 'fake.json', '--color', 'blue',
         '--source', 'replay', '--replay-dir', str(tmp_path)])
    module.run(args)
    assert not (tmp_path / 'effective-config.json').exists()


def test_source_grab_error_mid_run_records_fault_stop_in_trace(tmp_path, monkeypatch):
    config_path = tmp_path / 'c.json'
    config_path.write_text(json.dumps(payload(False)), encoding='utf-8')
    log_dir = tmp_path / 'logs'
    module = api()

    class FailingSource:
        def grab(self):
            raise ValueError('camera transport failed: timeout')

    class DummyDetector:
        def infer(self, rgb):
            return {'accepted': [], 'rejected': []}

    monkeypatch.setattr(module, 'load_detector', lambda _: DummyDetector())
    monkeypatch.setattr(module, 'open_source', lambda *a, **kw: FailingSource())
    args = module.build_parser().parse_args(
        ['--config', str(config_path), '--runtime', 'fake.json', '--log-dir', str(log_dir)])
    processed, session = module.run(args)
    assert processed == 0
    assert session.latched is True
    assert session.stop_reason == 'source_error'
    rows = [json.loads(line) for line in (log_dir / 'trace.jsonl').read_text(encoding='utf-8').splitlines()]
    assert rows[-1]['state'] == 'FAULT_STOP'
    assert rows[-1]['reason'] == 'source_error'


def test_disarmed_link_mid_run_records_fault_stop_and_closes(tmp_path, monkeypatch):
    config_path = tmp_path / 'c.json'
    config_path.write_text(json.dumps(payload(True)), encoding='utf-8')
    log_dir = tmp_path / 'logs'
    module = api()

    class DroppingLink:
        def __init__(self):
            self.armed = False
            self.stops = 0
            self.closed = 0
            self.checks = 0

        def request_arm(self):
            self.armed = True
            return True

        def submit_twist(self, vx, vy, omega):
            return True

        def stop(self):
            self.stops += 1
            self.armed = False
            return True

        def close(self):
            self.closed += 1
            self.armed = False

    link = DroppingLink()

    class GrabDisarmsSource:
        def grab(self):
            link.armed = False
            raise AssertionError('should not grab after link is disarmed')

    class DummyDetector:
        def infer(self, rgb):
            return {'accepted': [], 'rejected': []}

    def fake_wait(lk, **kw):
        lk.request_arm()
        lk.armed = False  # simulate unexpected hardware lockout right after arming

    monkeypatch.setattr(module, '_make_link', lambda port: link)
    monkeypatch.setattr(module, '_wait_for_arm', fake_wait)
    monkeypatch.setattr(module, 'load_detector', lambda _: DummyDetector())
    monkeypatch.setattr(module, 'open_source', lambda *a, **kw: GrabDisarmsSource())

    args = module.build_parser().parse_args(
        ['--armed', '--port', '/dev/serial/by-id/usb-test',
         '--config', str(config_path), '--runtime', 'fake.json', '--log-dir', str(log_dir)])
    processed, session = module.run(args)
    assert processed == 0
    assert session.latched is True
    assert session.stop_reason == 'link_disarmed'
    assert link.stops == 1
    assert link.closed == 1
    rows = [json.loads(line) for line in (log_dir / 'trace.jsonl').read_text(encoding='utf-8').splitlines()]
    assert rows[-1]['state'] == 'FAULT_STOP'
    assert rows[-1]['reason'] == 'link_disarmed'
