"""Fixed-VGA dual-stage path: native 640x480 end to end, no mode switching.

Both stages consume the same native VGA frame. The far stage uses the existing
640x480 search detector; the near stage deterministically area-resamples the
original RGB to canonical 320x240 before the frozen L model, and its boxes are
already canonical (never scaled twice). The path never sends ``H``/``L`` switch
commands and rejects QVGA, unknown/reused frame identity and geometry mismatch.

Replay is a dry-run fixture only: the armed path still requires calibrated
config, a verified port and live obstacle/stillstand producers.
"""
import importlib
import io
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

VGA_W, VGA_H = 640, 480
CANON_W, CANON_H = 320, 240


def cli():
    return importlib.import_module('visual_servo_nav.dual_mode_cli')


def sources():
    return importlib.import_module('visual_servo_nav.sources')


def detectors():
    return importlib.import_module('visual_servo_nav.detectors')


def dm():
    return importlib.import_module('visual_servo_nav.dual_mode')


def bridge():
    return importlib.import_module('visual_servo_nav.pi_openmv_bridge')


def _config(tmp_path, calibrated=True):
    from visual_servo_nav.config import load_config
    payload = json.loads((Path(__file__).resolve().parents[2] / 'visual_servo_config.json')
                         .read_text(encoding='utf-8'))
    payload['calibrated'] = calibrated
    p = tmp_path / 'servo.json'
    p.write_text(json.dumps(payload), encoding='utf-8')
    return load_config(p)


def _vga_jpeg(width=VGA_W, height=VGA_H, box=(200, 120, 40, 40)):
    rgb = np.full((height, width, 3), 200, dtype=np.uint8)
    if box is not None:
        x, y, w, h = box
        rgb[y:y + h, x:x + w] = (220, 30, 30)
    ok, buf = cv2.imencode('.jpg', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    assert ok
    return buf.tobytes()


# --- transport: strict native VGA source -----------------------------------

class Resp(io.BytesIO):
    def __init__(self, payload, headers=None):
        super().__init__(payload)
        self.headers = headers or {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class Headers(dict):
    def get(self, key, default=None):
        return dict.get(self, key, default)


def _status(**overrides):
    payload = {'mode': 'H', 'width': VGA_W, 'height': VGA_H,
               'rotation_degrees': 180, 'last_frame_age_s': .05,
               'last_error': None, 'frame_id': 7}
    payload.update(overrides)
    return payload


def _opener(status, jpeg, header_id, calls):
    def open_(url, timeout=None):
        calls.append(url)
        if url.endswith('/status'):
            return Resp(json.dumps(status).encode('utf-8'))
        headers = Headers() if header_id is None else Headers(
            {'X-C26-Frame-Id': str(header_id)})
        return Resp(jpeg, headers)
    return open_


def test_fixed_source_accepts_native_vga_without_switching_modes():
    calls = []
    src = sources().FixedVgaFrameSource(
        opener=_opener(_status(), _vga_jpeg(), 7, calls),
        expected_rotation=180)
    frame = src.grab()
    assert (frame['width'], frame['height']) == (VGA_W, VGA_H)
    assert frame['frame_id'] == 7
    assert frame['mode'] == 'H'
    assert not hasattr(src, 'set_mode'), 'the fixed source must never switch modes'
    assert not any(url.endswith('/mode') for url in calls)


def test_fixed_source_rejects_qvga_status():
    with pytest.raises(ValueError):
        sources().FixedVgaFrameSource(
            opener=_opener(_status(width=320, height=240), _vga_jpeg(), 7, []),
            expected_rotation=180).grab()


def test_fixed_source_rejects_a_mislabelled_low_res_mode():
    with pytest.raises(ValueError):
        sources().FixedVgaFrameSource(
            opener=_opener(_status(mode='L'), _vga_jpeg(), 7, []),
            expected_rotation=180).grab()


def test_fixed_source_requires_a_reliable_frame_identity():
    with pytest.raises(ValueError):
        sources().FixedVgaFrameSource(
            opener=_opener(_status(), _vga_jpeg(), None, []),
            expected_rotation=180).grab()


def test_fixed_source_rejects_status_and_body_identity_disagreement():
    with pytest.raises(ValueError):
        sources().FixedVgaFrameSource(
            opener=_opener(_status(frame_id=3), _vga_jpeg(), 7, []),
            expected_rotation=180).grab()


def test_fixed_source_rejects_a_reused_frame_identity():
    src = sources().FixedVgaFrameSource(
        opener=_opener(_status(), _vga_jpeg(), 7, []), expected_rotation=180)
    assert src.grab()['frame_id'] == 7
    with pytest.raises(ValueError):
        src.grab()


def test_fixed_source_rejects_a_qvga_body_despite_vga_status():
    with pytest.raises(ValueError):
        sources().FixedVgaFrameSource(
            opener=_opener(_status(), _vga_jpeg(320, 240), 7, []),
            expected_rotation=180).grab()


def test_fixed_source_rejects_a_stale_frame():
    with pytest.raises(ValueError):
        sources().FixedVgaFrameSource(
            opener=_opener(_status(last_frame_age_s=.9), _vga_jpeg(), 7, []),
            expected_rotation=180).grab()


# --- near stage: deterministic area resample + single normalisation --------

def test_resize_vga_to_canonical_is_deterministic_area_resampling():
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 256, (VGA_H, VGA_W, 3), dtype=np.uint8)
    out = detectors().resize_vga_to_canonical(rgb)
    expected = cv2.resize(rgb, (CANON_W, CANON_H), interpolation=cv2.INTER_AREA)
    assert out.shape == (CANON_H, CANON_W, 3)
    assert np.array_equal(out, expected), 'must be INTER_AREA, not nearest/bilinear'


def test_resize_refuses_qvga_instead_of_upscaling():
    with pytest.raises(ValueError):
        detectors().resize_vga_to_canonical(np.zeros((240, 320, 3), dtype=np.uint8))


class RecordingFrozen:
    def __init__(self, box=(148, 176, 24, 24)):
        self.shapes = []
        self.box = list(box)
        self.calls = 0

    def infer(self, rgb):
        self.calls += 1
        self.shapes.append(rgb.shape)
        return {'accepted': [{'color': 'red', 'box_xywh': list(self.box)}],
                'rejected': []}


def _near(frozen):
    return detectors().FixedVgaNearDetector(frozen)


def test_near_stage_resizes_before_the_frozen_model():
    frozen = RecordingFrozen()
    result = _near(frozen).infer(np.full((VGA_H, VGA_W, 3), 180, dtype=np.uint8))
    assert frozen.shapes == [(CANON_H, CANON_W, 3)]
    assert result['source_resolution'] == [VGA_W, VGA_H]
    assert result['canonical_resolution'] == [CANON_W, CANON_H]
    assert result['resampling'] == 'area'
    assert result['box_space'] == 'canonical_320x240'


def test_near_stage_does_not_scale_boxes_a_second_time():
    frozen = RecordingFrozen(box=(148, 176, 24, 24))
    result = _near(frozen).infer(np.full((VGA_H, VGA_W, 3), 180, dtype=np.uint8))
    assert result['accepted'][0]['box_xywh'] == pytest.approx([148, 176, 24, 24]), \
        'boxes from the frozen model are already canonical'


def test_near_stage_rejects_qvga_input():
    frozen = RecordingFrozen()
    with pytest.raises(ValueError):
        _near(frozen).infer(np.zeros((240, 320, 3), dtype=np.uint8))
    assert frozen.calls == 0, 'the model must not see an unverified resolution'


def test_near_stage_rejects_a_box_outside_canonical_space():
    frozen = RecordingFrozen(box=(300, 230, 40, 40))
    with pytest.raises(ValueError):
        _near(frozen).infer(np.full((VGA_H, VGA_W, 3), 180, dtype=np.uint8))


# --- coordinator: fixed source braking without switch commands ------------

class FakeLink:
    def __init__(self):
        self.armed = True
        self.twists = []
        self.stops = 0

    def submit_twist(self, vx, vy, omega):
        self.twists.append((vx, vy, omega))
        return True

    def stop(self):
        self.stops += 1
        self.armed = False
        return True


def _det(cx, yb):
    w = h = 24.0
    return {'color': 'red', 'box_xywh': [cx - w / 2., yb - h, w, h]}


def _frame(now, boxes, frame_id):
    return {'captured_at': now, 'age_s': 0.0, 'mode': 'H', 'frame_id': frame_id,
            'detections': {'accepted': [_det(cx, yb) for cx, yb in boxes],
                           'rejected': []}}


def _still(t, seq):
    return {'captured_at': t, 'wheel_speeds': [0., 0., 0., 0.], 'age_s': 0.0,
            'seq': seq, 'clock': 'monotonic'}


def _fixed_coord(tmp_path, *, switch=None, stop_confirm=None, final_gate=None):
    cfg = _config(tmp_path)
    dual = dm().DualModeConfig(search_confirm_frames=1, y_switch_thresh=140.0,
                               brake_settle_s=.1, warmup_discard_frames=1)
    return dm().DualModeCoordinator(
        cfg, dual, FakeLink(), motion_enabled=True, switch_mode=switch,
        stop_confirm=stop_confirm, require_stop_confirmation=stop_confirm is not None,
        final_stop_gate=final_gate, fixed_source=True)


def test_fixed_coordinator_brakes_then_enters_grasp_without_switching(tmp_path):
    coord = _fixed_coord(tmp_path)
    coord.update(_frame(0.0, [(170, 146)], 1))
    assert coord.phase == 'BRAKE_SWITCH'
    assert coord.link.twists[-1] == (0., 0., 0.), 'the stage must command zero on brake'
    row = None
    for i in range(1, 8):
        row = coord.update(_frame(.1 * i, [], 1 + i))
        if coord.phase == 'GRASP_HIGH_FPS':
            break
    assert coord.phase == 'GRASP_HIGH_FPS'
    assert row['reason'] == 'fixed_vga_grasp'
    assert coord._switch_requested is True
    assert not hasattr(coord, 'switch_mode') or coord.switch_mode is None


def test_fixed_coordinator_refuses_a_switch_callback(tmp_path):
    with pytest.raises(ValueError):
        _fixed_coord(tmp_path, switch=lambda mode: True)


def test_fixed_coordinator_requires_verified_stillstand_before_grasp(tmp_path):
    gate = importlib.import_module('visual_servo_nav.stopping').StopConfirm(
        required_samples=3, max_speed=0.01)
    coord = _fixed_coord(tmp_path, stop_confirm=gate)
    coord.update(_frame(0.0, [(170, 146)], 1))
    # Brake delay elapses but no feedback proves standstill: fail closed.
    for i in range(1, 8):
        row = coord.update(_frame(.1 * i, [], 1 + i))
        if row['state'] == 'FAULT_STOP':
            break
        assert coord.phase == 'BRAKE_SWITCH'
        assert row['reason'] in ('settling_brake', 'awaiting_stillstand')
    assert row['state'] == 'FAULT_STOP'
    assert row['reason'] == 'stop_unconfirmed'
    assert coord.phase == 'BRAKE_SWITCH', 'no handoff without proven standstill'
    assert coord.link.twists[-1] == (0., 0., 0.)


def test_fixed_coordinator_waits_while_wheels_keep_turning(tmp_path):
    gate = importlib.import_module('visual_servo_nav.stopping').StopConfirm(
        required_samples=3, max_speed=0.01)
    coord = _fixed_coord(tmp_path, stop_confirm=gate)
    coord.update(_frame(0.0, [(170, 146)], 1), feedback=_still(0.0, 0))
    for i in range(1, 6):
        row = coord.update(
            _frame(.1 * i, [], 1 + i),
            feedback={'captured_at': .1 * i, 'wheel_speeds': [.05] * 4,
                      'age_s': 0.0, 'seq': i, 'clock': 'monotonic'})
        assert coord.phase == 'BRAKE_SWITCH'
        assert row['reason'] == 'awaiting_stillstand'
    assert coord.link.twists[-1] == (0., 0., 0.)


def test_fixed_coordinator_pre_zero_wheel_evidence_cannot_reach_arrival(tmp_path):
    stopping = importlib.import_module('visual_servo_nav.stopping')
    final_gate = stopping.PostZeroStopGate(required_samples=3, max_speed=0.01,
                                           timeout_s=3.0)
    coord = _fixed_coord(tmp_path, stop_confirm=stopping.StopConfirm(
        required_samples=1, max_speed=0.01), final_gate=final_gate)
    # Reach GRASP via brake with still feedback.
    coord.update(_frame(0.0, [(170, 146)], 1),
                 feedback=_still(0.0, 0))
    fid, seq = 2, 1
    for i in range(1, 10):
        row = coord.update(_frame(.1 * i, [], fid), feedback=_still(.1 * i, seq))
        fid += 1
        seq += 1
        if coord.phase == 'GRASP_HIGH_FPS':
            break
    assert coord.phase == 'GRASP_HIGH_FPS'
    # Five distinct in-tolerance frames arm the final zero/settle window.
    t = .1 * (fid - 1)
    for k in range(6):
        t += .1
        row = coord.update(_frame(t, [(160, 200)], fid), feedback=_still(t, seq))
        fid += 1
        seq += 1
        if row['state'] == 'SETTLING':
            break
    assert row['state'] == 'SETTLING'
    # Queued pre-zero samples received after zero must not be rebased into arrival.
    for captured in (t - .2, t - .15, t - .1):
        row = coord.update(_frame(t + .05, [(160, 200)], fid),
                           feedback=_still(captured, seq))
        fid += 1
        seq += 1
        t += .05
    assert row['state'] == 'FAULT_STOP'
    assert row['reason'] == 'settle_unconfirmed'


# --- CLI: fixed VGA is the default, legacy is an explicit opt-in ----------

BASE = ['--search-runtime', 's.json', '--grasp-runtime', 'g.json']
ARMED_SAFE = ['--armed', '--port', '/dev/serial/by-id/x',
              '--obstacle-guard', '--scan', 'live://scan',
              '--require-stillstand', '--feedback', 'live://wheel']


def test_fixed_vga_is_the_cli_default_and_legacy_is_opt_in():
    args = cli().build_parser().parse_args(BASE)
    assert args.legacy_dual_mode is False
    legacy = cli().build_parser().parse_args(BASE + ['--legacy-dual-mode'])
    assert legacy.legacy_dual_mode is True


class FixtureClock:
    """One explicit monotonic timeline shared by frames, wheel captures and zero."""

    CLOCK = 'monotonic'

    def __init__(self, start=1000.0, step=0.02):
        self.now = float(start)
        self.step = step

    def __call__(self):
        self.now += self.step
        return self.now

    def advance(self, dt):
        self.now += dt
        return self.now


class FixedVgaTransport:
    """Transport double that serves real encoded VGA JPEGs plus identity."""

    def __init__(self, steps, *, start_id=1):
        self.steps = list(steps)
        self.index = 0
        self.frame_id = start_id
        self.set_mode_calls = []
        self.jpeg = _vga_jpeg()
        self.current_boxes = []

    def set_mode(self, mode):
        self.set_mode_calls.append(mode)
        return True

    def grab(self):
        if self.index >= len(self.steps):
            return None
        step = self.steps[self.index]
        self.index += 1
        if step.get('raise'):
            raise ValueError(step['raise'])
        jpeg = step.get('jpeg') or self.jpeg
        frame_id = step.get('frame_id', self.frame_id)
        self.frame_id = max(self.frame_id, frame_id) + 1
        self.current_boxes = step.get('boxes', [])
        return {'jpeg': jpeg, 'mode': 'H', 'width': step.get('width', VGA_W),
                'height': step.get('height', VGA_H), 'rotation_degrees': 180,
                'age_s': 0.0, 'frame_id': frame_id, 'mode_generation': 1}


class FakeSearch:
    """Stands in for the existing 640x480 H detector; outputs canonical boxes."""

    def __init__(self, source):
        self.source = source
        self.shapes = []

    def infer(self, rgb):
        self.shapes.append(rgb.shape)
        boxes = self.source.current_boxes
        return {'accepted': [_det(cx, yb) for cx, yb in boxes], 'rejected': []}


class FakeFrozenL:
    def __init__(self):
        self.shapes = []

    def infer(self, rgb):
        self.shapes.append(rgb.shape)
        return {'accepted': [_det(160, 200)], 'rejected': []}


class ScanStream:
    def next(self):
        n = 360
        return {'ranges': [5.0] * n, 'angle_min': -math.pi,
                'angle_increment': 2 * math.pi / n, 'mount_yaw': 0.0, 'age_s': 0.0}


class ClockWheels:
    def __init__(self, clock):
        self.clock = clock
        self.seq = 0

    def next(self):
        at = self.clock.advance(0.01)
        self.seq += 1
        return {'captured_at': at, 'wheel_speeds': [0., 0., 0., 0.],
                'age_s': 0.0, 'seq': self.seq, 'clock': FixtureClock.CLOCK}


class SimLink:
    def __init__(self):
        self.armed = True
        self.commands = []
        self.stops = 0
        self.closed = False

    def submit_twist(self, vx, vy, omega):
        self.commands.append((vx, vy, omega))
        return True

    def stop(self):
        self.stops += 1
        self.armed = False
        return True

    def close(self):
        self.closed = True


def _install(monkeypatch, module, source, link, *, clock, search, frozen):
    monkeypatch.setattr(module, 'FixedVgaFrameSource', lambda **kw: source)
    monkeypatch.setattr(module, 'OnnxSearchDetector',
                        type('S', (), {'from_config': staticmethod(lambda p: search)}))
    monkeypatch.setattr(module, 'load_detector', lambda p: frozen)
    monkeypatch.setattr(module, '_make_link', lambda port: link)
    monkeypatch.setattr(module, '_wait_for_arm', lambda *a, **k: None)
    monkeypatch.setattr(module, '_monotonic', clock)
    monkeypatch.setattr(module, 'live_producer_availability', lambda: {
        'scan': {'available': True, 'reason': 'test double'},
        'wheel_feedback': {'available': True, 'reason': 'test double'},
    })
    monkeypatch.setattr(module, 'JsonlSource',
                        lambda path: (ScanStream() if str(path).endswith('scan')
                                      else ClockWheels(clock)))


def _fixed_steps():
    far = [{'boxes': [(200, 80)]}, {'boxes': [(190, 100)]},
           {'boxes': [(170, 146)]}]
    brake = [{'boxes': []} for _ in range(10)]
    near = [{'boxes': [(160, 200)]} for _ in range(40)]
    return far + brake + near


def _run_fixed(tmp_path, monkeypatch, steps, cfg):
    source = FixedVgaTransport(steps)
    link = SimLink()
    clock = FixtureClock()
    search = FakeSearch(source)
    frozen = FakeFrozenL()
    module = cli()
    _install(monkeypatch, module, source, link, clock=clock,
             search=search, frozen=frozen)
    args = BASE + ['--config', str(cfg)] + ARMED_SAFE + [
        '--y-switch-thresh', '140', '--max-frames', '80',
        '--log-dir', str(tmp_path / 'logs')]
    processed, coord = module.run(module.build_parser().parse_args(args))
    return processed, coord, source, link, search, frozen


def test_cli_fixed_vga_runs_both_stages_without_switching(tmp_path, monkeypatch):
    cfg = _config_source = Path(tmp_path) / 'servo.json'
    from visual_servo_nav.config import load_config
    payload = json.loads((Path(__file__).resolve().parents[2] / 'visual_servo_config.json')
                         .read_text(encoding='utf-8'))
    payload['calibrated'] = True
    cfg.write_text(json.dumps(payload), encoding='utf-8')
    processed, coord, source, link, search, frozen = _run_fixed(
        tmp_path, monkeypatch, _fixed_steps(), cfg)

    assert coord.phase == 'GRASP_HIGH_FPS'
    assert coord.latched is True and coord.stop_reason == 'arrived'
    assert coord.grasp_handoff_ready is True
    assert link.stops == 1
    assert source.set_mode_calls == [], 'fixed path must not send H/L switch commands'
    assert search.shapes and all(s == (VGA_H, VGA_W, 3) for s in search.shapes), \
        'far stage must see native VGA'
    assert frozen.shapes and all(s == (CANON_H, CANON_W, 3) for s in frozen.shapes), \
        'near model must see the canonical area-resampled frame'
    trace = (Path(tmp_path) / 'logs' / 'trace.jsonl').read_text(encoding='utf-8')
    assert 'fixed_vga_grasp' in trace
    assert 'mode_switch_sent' not in trace


def test_cli_fixed_vga_rejects_a_qvga_jpeg(tmp_path, monkeypatch):
    cfg = Path(tmp_path) / 'servo.json'
    payload = json.loads((Path(__file__).resolve().parents[2] / 'visual_servo_config.json')
                         .read_text(encoding='utf-8'))
    payload['calibrated'] = True
    cfg.write_text(json.dumps(payload), encoding='utf-8')
    steps = [{'boxes': [(200, 80)], 'jpeg': _vga_jpeg(320, 240)}]
    processed, coord, *_ = _run_fixed(tmp_path, monkeypatch, steps, cfg)
    assert coord.latched is True
    assert coord.stop_reason == 'source_error'
    assert processed <= 1


def test_cli_fixed_vga_rejects_a_rewound_frame_identity(tmp_path, monkeypatch):
    cfg = Path(tmp_path) / 'servo.json'
    payload = json.loads((Path(__file__).resolve().parents[2] / 'visual_servo_config.json')
                         .read_text(encoding='utf-8'))
    payload['calibrated'] = True
    cfg.write_text(json.dumps(payload), encoding='utf-8')
    steps = [{'boxes': [(200, 80)], 'frame_id': 5},
             {'boxes': [(200, 80)], 'frame_id': 4}]
    processed, coord, *_ = _run_fixed(tmp_path, monkeypatch, steps, cfg)
    assert coord.latched is True
    assert coord.stop_reason == 'frame_regression'
    assert processed <= 2


def test_armed_fixed_vga_is_still_blocked_without_live_producers(tmp_path):
    cfg = Path(tmp_path) / 'servo.json'
    payload = json.loads((Path(__file__).resolve().parents[2] / 'visual_servo_config.json')
                         .read_text(encoding='utf-8'))
    payload['calibrated'] = True
    cfg.write_text(json.dumps(payload), encoding='utf-8')
    args = cli().build_parser().parse_args(
        BASE + ['--config', str(cfg)] + ARMED_SAFE)
    with pytest.raises(SystemExit):
        cli().run(args)


# --- bridge / firmware: fixed VGA support without mislabelling -------------

class FakeSerial:
    def __init__(self, chunk=b''):
        self.chunk = chunk
        self.written = []

    @property
    def in_waiting(self):
        return len(self.chunk)

    def read(self, n):
        data, self.chunk = self.chunk[:n], self.chunk[n:]
        return data

    def write(self, data):
        self.written.append(data)
        return len(data)

    def flush(self):
        return None

    def close(self):
        pass


def test_bridge_fixed_vga_publishes_native_vga_and_marks_itself():
    ser = FakeSerial(bridge().pack_frame('H', _vga_jpeg()))
    state = bridge().OpenMVBridgeState(ser, rotation_degrees=0, fixed_vga=True)
    assert state.pump() == 1
    status = state.status()
    assert status['fixed_vga'] is True
    assert (status['width'], status['height']) == (VGA_W, VGA_H)
    jpeg, frame_id = state.latest_jpeg()
    assert jpeg is not None and frame_id == 1


def test_bridge_fixed_vga_refuses_a_qvga_packet_and_records_the_error():
    ser = FakeSerial(bridge().pack_frame('L', _vga_jpeg(320, 240)))
    state = bridge().OpenMVBridgeState(ser, rotation_degrees=0, fixed_vga=True)
    assert state.pump() == 0
    assert state.latest_jpeg()[0] is None
    status = state.status()
    assert status['fixed_vga'] is True
    assert status['last_error'], 'a QVGA packet on a fixed VGA bridge is an error'


def test_bridge_fixed_vga_refuses_mode_switches():
    state = bridge().OpenMVBridgeState(FakeSerial(), rotation_degrees=0, fixed_vga=True)
    with pytest.raises(ValueError):
        state.request_mode('L')
    with pytest.raises(ValueError):
        state.request_mode('H')


def test_firmware_declares_a_fixed_vga_mode_without_hardware_changes():
    path = Path(__file__).resolve().parents[1] / 'openmv_dual_mode_firmware.py'
    src = path.read_text(encoding='utf-8')
    import ast
    ast.parse(src)
    assert 'FIXED_VGA' in src
    assert 'sensor.VGA' in src and 'sensor.QVGA' in src
