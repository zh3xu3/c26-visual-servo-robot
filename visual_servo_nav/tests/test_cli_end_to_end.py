"""Delivery gate: the *CLI entry point* itself drives a success run and the fault matrix.

The other suites exercise ``DualModeCoordinator`` directly. This one goes through
``dual_mode_cli.run`` with a simulated camera, detectors, sensor streams and link
injected, so the wiring the field operator actually invokes is under test.

The armed path is reached by declaring verified live producers (``live://``) and
patching the availability report: without that patch the real entrypoint must
refuse, which is asserted separately.
"""
import importlib
import json
import math
from pathlib import Path

import pytest


def cli():
    return importlib.import_module('visual_servo_nav.dual_mode_cli')


class SimLink:
    def __init__(self):
        self.armed = True
        self.commands = []
        self.stops = 0
        self.servo_calls = []
        self.closed = False

    def request_arm(self):
        self.armed = True
        return True

    def submit_twist(self, vx, vy, omega):
        self.commands.append((vx, vy, omega))
        return True

    def stop(self):
        self.stops += 1
        self.armed = False
        return True

    def send_servos(self, targets, time_ms):
        self.servo_calls.append((dict(targets), time_ms))
        return True

    def close(self):
        self.closed = True


def _detection(cx, yb, color='red'):
    w = h = 24.0
    return {'color': color, 'box_xywh': [cx - w / 2., yb - h, w, h]}


class ScriptedSource:
    """Stands in for DualModePiFrameSource: fixed script, honours set_mode."""

    def __init__(self, script):
        self.script = list(script)
        self.index = 0
        self.mode = 'H'
        self.frame_id = 0
        self.switch_calls = []
        self.current_boxes = []

    def set_mode(self, mode):
        self.switch_calls.append(mode)
        self.mode = mode
        return True

    def grab(self):
        if self.index >= len(self.script):
            return None
        step = self.script[self.index]
        self.index += 1
        self.frame_id += 1
        if step.get('raise'):
            raise ValueError(step['raise'])
        self.current_boxes = step.get(self.mode, [])
        return {'jpeg': b'\xff\xd8' + b'0' * 200 + b'\xff\xd9',
                'mode': self.mode, 'width': 640 if self.mode == 'H' else 320,
                'height': 480 if self.mode == 'H' else 240,
                'rotation_degrees': 180, 'age_s': step.get('age', 0.0),
                'frame_id': self.frame_id, 'mode_generation': 1}


class EchoDetector:
    """Returns the boxes the fake camera just produced for the current step."""

    def __init__(self, source):
        self.source = source

    def infer(self, rgb):
        return {'accepted': [_detection(cx, yb) for cx, yb in self.source.current_boxes],
                'rejected': []}


class _Bridge:
    def __init__(self, detector):
        self.detector = detector

    def detect(self, rgb):
        return self.detector.infer(rgb)


class _Rgb:
    def __init__(self, expected_size):
        self.shape = (expected_size[1], expected_size[0], 3)


def _write_config(tmp_path, calibrated=True):
    payload = json.loads((Path(__file__).resolve().parents[2] / 'visual_servo_config.json')
                         .read_text(encoding='utf-8'))
    payload['calibrated'] = calibrated
    p = tmp_path / 'servo.json'
    p.write_text(json.dumps(payload), encoding='utf-8')
    return p


BASE = ['--search-runtime', 's.json', '--grasp-runtime', 'g.json']


class LiveScanSource:
    """Declared live scan producer backed by a scripted list (test double)."""

    def __init__(self, rows):
        self.rows = list(rows)
        self.index = 0

    def next(self):
        if self.index >= len(self.rows):
            return self.rows[-1] if self.rows else None
        row = self.rows[self.index]
        self.index += 1
        return row


class LiveFeedbackSource:
    def __init__(self, rows):
        self.rows = list(rows)
        self.index = 0

    def next(self):
        if self.index >= len(self.rows):
            return self.rows[-1] if self.rows else None
        row = self.rows[self.index]
        self.index += 1
        return row


class FixtureClock:
    """Explicit common clock for synthetic replay: capture and zero share it."""

    CLOCK = 'monotonic'

    def __init__(self, start=1000.0, step=0.01):
        self.now = float(start)
        self.step = step

    def __call__(self):
        self.now += self.step
        return self.now

    def advance(self, dt):
        self.now += dt
        return self.now


class CommonClockStill(LiveFeedbackSource):
    """Still wheel samples stamped on the fixture clock, fresh at receipt."""

    def __init__(self, clock, *, step=0.02, speeds=(0., 0., 0., 0.)):
        super().__init__([])
        self.clock = clock
        self.step = step
        self.speeds = speeds
        self.seq = 0

    def next(self):
        at = self.clock.advance(self.step)
        self.seq += 1
        return {'captured_at': at, 'wheel_speeds': list(self.speeds),
                'age_s': 0.0, 'seq': self.seq, 'clock': FixtureClock.CLOCK}


def _install(monkeypatch, source, link, *, scan_rows=None, feedback_rows=None):
    module = cli()
    detector = EchoDetector(source)
    monkeypatch.setattr(module, 'DualModePiFrameSource', lambda **kw: source)
    monkeypatch.setattr(module, 'OnnxSearchDetector',
                        type('S', (), {'from_config': staticmethod(lambda p: detector)}))
    monkeypatch.setattr(module, 'load_detector', lambda p: detector)
    monkeypatch.setattr(module, 'DetectorBridge', _Bridge)
    monkeypatch.setattr(module, 'decode_rgb',
                        lambda jpeg, expected_size=None: _Rgb(expected_size or (320, 240)))
    monkeypatch.setattr(module, '_make_link', lambda port: link)
    monkeypatch.setattr(module, '_wait_for_arm', lambda *a, **k: None)
    # Declare verified live producers so the armed path can be exercised with fakes.
    monkeypatch.setattr(module, 'live_producer_availability', lambda: {
        'scan': {'available': True, 'reason': 'test double'},
        'wheel_feedback': {'available': True, 'reason': 'test double'},
    })
    if scan_rows is not None:
        monkeypatch.setattr(module, 'ObstacleGuard', module.ObstacleGuard)
    return module


ARMED_SAFE = ['--armed', '--port', '/dev/serial/by-id/x',
              '--obstacle-guard', '--scan', 'live://scan',
              '--require-stillstand', '--feedback', 'live://wheel']
# These cases assert the older switchable H->L behaviour, which is now opt-in.
LEGACY = ['--legacy-dual-mode']


def test_legacy_switchable_path_remains_an_explicit_opt_in():
    args = cli().build_parser().parse_args(BASE + ['--config', 'x.json'])
    assert args.legacy_dual_mode is False, 'fixed VGA must be the default'
    legacy = cli().build_parser().parse_args(BASE + ['--config', 'x.json'] + LEGACY)
    assert legacy.legacy_dual_mode is True


def _patch_streams(monkeypatch, module, scan_rows, feedback_rows):
    """Replace JSONL stream construction with the declared live test doubles."""
    monkeypatch.setattr(module, 'JsonlSource',
                        lambda path: (LiveScanSource(scan_rows)
                                      if str(path).endswith('scan')
                                      else LiveFeedbackSource(feedback_rows)))


def _patch_common_clock(monkeypatch, module, *, still=True):
    """Synthetic replay on one explicit clock shared by frames, zero and wheels.

    The fixture states its clock domain rather than relying on arrival order;
    ``received_at`` then observes the same monotonic timeline.
    """
    clock = FixtureClock()
    monkeypatch.setattr(module, '_monotonic', clock)
    monkeypatch.setattr(
        module, 'JsonlSource',
        lambda path: (LiveScanSource([_open_scan()] * 400)
                      if str(path).endswith('scan')
                      else CommonClockStill(clock)))
    return clock


def _open_scan():
    n = 360
    return {'ranges': [5.0] * n, 'angle_min': -math.pi,
            'angle_increment': 2 * math.pi / n, 'mount_yaw': 0.0, 'age_s': 0.0}


def _front_blocked():
    n = 360
    ranges = [5.0] * n
    for k in range(n):
        angle = -math.pi + k * (2 * math.pi / n)
        if abs(math.degrees(angle)) <= 45:
            ranges[k] = 0.08
    return {'ranges': ranges, 'angle_min': -math.pi,
            'angle_increment': 2 * math.pi / n, 'mount_yaw': 0.0, 'age_s': 0.0}


def _still(i):
    return {'captured_at': i * 0.05, 'wheel_speeds': [0., 0., 0., 0.],
            'age_s': 0.0, 'seq': i + 1}


def _moving(i):
    return {'captured_at': i * 0.05, 'wheel_speeds': [.08, .08, .08, .08],
            'age_s': 0.0, 'seq': i + 1}


def test_cli_success_sequence_reaches_arrived_and_stops(tmp_path, monkeypatch):
    """H search -> brake -> L grasp -> post-zero standstill -> terminal ARRIVED."""
    script = [
        {'t': 0.0, 'H': [(200, 80)]},
        {'t': 0.3, 'H': [(190, 100)]},
        {'t': 0.6, 'H': [(170, 146)]},
        {'t': 0.9, 'H': [(170, 146)]},
        {'t': 1.2, 'H': [(170, 146)]},
    ] + [{'t': 1.3 + i * 0.1, 'L': [(160, 200)]} for i in range(20)]
    source = ScriptedSource(script)
    link = SimLink()
    cfg = _write_config(tmp_path)
    module = _install(monkeypatch, source, link)
    _patch_common_clock(monkeypatch, module)
    args = BASE + ['--config', str(cfg)] + ARMED_SAFE + LEGACY + [
        '--y-switch-thresh', '140', '--max-frames', '40',
        '--log-dir', str(tmp_path / 'logs')]
    processed, coord = module.run(module.build_parser().parse_args(args))
    assert coord.phase == 'GRASP_HIGH_FPS'
    assert coord.latched is True
    assert coord.stop_reason == 'arrived'
    assert coord.grasp_handoff_ready is True
    assert link.stops == 1
    assert link.closed is True
    trace = (tmp_path / 'logs' / 'trace.jsonl').read_text(encoding='utf-8').splitlines()
    assert len(trace) == processed
    for line in trace:
        json.loads(line)


def test_cli_source_error_latches_and_stops(tmp_path, monkeypatch):
    script = [{'t': 0.0, 'H': [(200, 80)]}, {'t': 0.2, 'raise': 'camera died'}]
    source = ScriptedSource(script)
    link = SimLink()
    cfg = _write_config(tmp_path)
    module = _install(monkeypatch, source, link)
    _patch_streams(monkeypatch, module, [_open_scan()] * 10, [_still(i) for i in range(10)])
    args = BASE + ['--config', str(cfg)] + ARMED_SAFE + ['--max-frames', '10']
    processed, coord = module.run(module.build_parser().parse_args(args))
    assert coord.latched is True
    assert coord.stop_reason == 'source_error'
    assert link.stops == 1


def test_cli_obstacle_scan_blocks_the_approach(tmp_path, monkeypatch):
    script = [{'t': i * 0.1, 'H': [(160, 60)]} for i in range(5)]
    source = ScriptedSource(script)
    link = SimLink()
    cfg = _write_config(tmp_path)
    module = _install(monkeypatch, source, link)
    scans = [_open_scan()] + [_front_blocked()] * 9
    _patch_streams(monkeypatch, module, scans, [_still(i) for i in range(20)])
    args = BASE + ['--config', str(cfg)] + ARMED_SAFE + LEGACY + [
        '--max-frames', '5', '--log-dir', str(tmp_path / 'logs2')]
    processed, coord = module.run(module.build_parser().parse_args(args))
    joined = (tmp_path / 'logs2' / 'trace.jsonl').read_text(encoding='utf-8')
    assert 'OBSTACLE_BLOCKED' in joined or 'obstacle_in_path' in joined
    assert any(cmd == (0., 0., 0.) for cmd in link.commands)


def test_cli_final_settle_loss_blocks_terminal_arrival(tmp_path, monkeypatch):
    """Feedback vanishes during the settle window: fail closed, never arrive."""
    script = [{'t': 0.0, 'H': [(170, 146)]},
              {'t': 0.3, 'H': [(170, 146)]}] + \
             [{'t': 0.5 + i * 0.1, 'L': [(160, 200)]} for i in range(20)]
    source = ScriptedSource(script)
    link = SimLink()
    cfg = _write_config(tmp_path)
    module = _install(monkeypatch, source, link)

    # Enough samples to cross the braking gate and reach SETTLING, then nothing.
    braking_and_settle = [_still(i) for i in range(30)]

    class VanishingAfterSwitch(LiveFeedbackSource):
        """Reports samples until the mode switch, then the producer dies."""

        def next(self):
            if source.mode == 'L':
                return None          # producer stopped reporting after the switch
            if self.index >= len(self.rows):
                return None
            row = self.rows[self.index]
            self.index += 1
            return row

    monkeypatch.setattr(module, 'JsonlSource',
                        lambda path: (LiveScanSource([_open_scan()] * 40)
                                      if str(path).endswith('scan')
                                      else VanishingAfterSwitch(braking_and_settle)))
    args = BASE + ['--config', str(cfg)] + ARMED_SAFE + LEGACY + [
        '--y-switch-thresh', '140', '--max-frames', '20',
        '--log-dir', str(tmp_path / 'logs5')]
    processed, coord = module.run(module.build_parser().parse_args(args))
    assert coord.latched is True
    assert coord.stop_reason in ('settle_unconfirmed', 'stop_unconfirmed')
    assert link.stops == 1
    joined = (tmp_path / 'logs5' / 'trace.jsonl').read_text(encoding='utf-8')
    assert 'ARRIVED' not in joined


def test_cli_stillstand_gate_blocks_the_switch_on_moving_wheels(tmp_path, monkeypatch):
    script = [{'t': i * 0.1, 'H': [(170, 146)]} for i in range(12)]
    source = ScriptedSource(script)
    link = SimLink()
    cfg = _write_config(tmp_path)
    module = _install(monkeypatch, source, link)
    _patch_streams(monkeypatch, module, [_open_scan()] * 40, [_moving(i) for i in range(60)])
    args = BASE + ['--config', str(cfg)] + ARMED_SAFE + LEGACY + [
        '--y-switch-thresh', '140', '--max-frames', '12',
        '--log-dir', str(tmp_path / 'logs3')]
    processed, coord = module.run(module.build_parser().parse_args(args))
    assert 'L' not in source.switch_calls, 'no mode switch without standstill proof'
    joined = (tmp_path / 'logs3' / 'trace.jsonl').read_text(encoding='utf-8')
    assert 'awaiting_stillstand' in joined


def test_cli_stillstand_gate_allows_the_switch_once_wheels_are_still(tmp_path, monkeypatch):
    script = [{'t': i * 0.1, 'H': [(170, 146)]} for i in range(14)]
    source = ScriptedSource(script)
    link = SimLink()
    cfg = _write_config(tmp_path)
    module = _install(monkeypatch, source, link)
    _patch_streams(monkeypatch, module, [_open_scan()] * 40, [_still(i) for i in range(60)])
    args = BASE + ['--config', str(cfg)] + ARMED_SAFE + LEGACY + [
        '--y-switch-thresh', '140', '--max-frames', '14',
        '--log-dir', str(tmp_path / 'logs4')]
    processed, coord = module.run(module.build_parser().parse_args(args))
    assert 'L' in source.switch_calls, 'a proven standstill must allow the switch'


def test_real_armed_entrypoint_is_blocked_on_this_host(tmp_path):
    """The unpatched entrypoint must refuse: no live producers exist here."""
    cfg = _write_config(tmp_path)
    args = cli().build_parser().parse_args(
        BASE + ['--config', str(cfg), '--armed', '--port', '/dev/serial/by-id/x',
                '--obstacle-guard', '--scan', 'live://scan',
                '--require-stillstand', '--feedback', 'live://wheel'])
    with pytest.raises(SystemExit):
        cli().run(args)


def test_cli_dry_run_never_touches_the_link(tmp_path, monkeypatch):
    script = [{'t': i * 0.1, 'H': [(200, 80)]} for i in range(3)]
    source = ScriptedSource(script)
    link = SimLink()
    cfg = _write_config(tmp_path, calibrated=False)
    module = _install(monkeypatch, source, link)
    args = BASE + ['--config', str(cfg), '--max-frames', '3']
    processed, coord = module.run(module.build_parser().parse_args(args))
    assert link.commands == []
    assert link.stops == 0
    assert coord.motion_enabled is False


def test_cli_dry_run_replay_with_jsonl_fixtures(tmp_path, monkeypatch):
    """Recorded fixtures remain a dry-run facility and are accepted there."""
    script = [{'t': i * 0.1, 'H': [(200, 80)]} for i in range(3)]
    source = ScriptedSource(script)
    link = SimLink()
    cfg = _write_config(tmp_path, calibrated=False)
    fb = tmp_path / 'feedback.jsonl'
    fb.write_text('\n'.join(json.dumps(_still(i)) for i in range(6)), encoding='utf-8')
    scan = tmp_path / 'scan.jsonl'
    scan.write_text('\n'.join(json.dumps(_open_scan()) for _ in range(6)), encoding='utf-8')
    module = _install(monkeypatch, source, link)
    args = BASE + ['--config', str(cfg), '--max-frames', '3',
                   '--obstacle-guard', '--scan', str(scan),
                   '--require-stillstand', '--feedback', str(fb)]
    processed, coord = module.run(module.build_parser().parse_args(args))
    assert link.commands == []
    assert link.stops == 0
