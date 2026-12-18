"""Live 8098 detection stream contract (frame freshness + timeout + dry-run loop)."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from visual_servo_nav.detection_stream import LiveDetectionStream, normalize_detect_payload


def _payload(frame_id=1, *, age=0.01, color='red', repeated=False):
    return {
        'module': 'detector',
        'model': 'search640',
        'frame_id': frame_id,
        'frame_age_s': age,
        'frame_repeated': repeated,
        'detections': [{'color': color, 'confidence': 0.9,
                        'box_xywh': [300.0, 220.0, 40.0, 40.0]}],
        'rejected': [],
        'motion_enabled': False,
        'hardware_io': False,
    }


# --- payload normalization ---
def test_normalization_maps_the_8098_payload_into_an_orchestrator_frame():
    frame = normalize_detect_payload(_payload(7), captured_at=100.0)
    assert frame['frame_id'] == 7
    assert frame['age_s'] == pytest.approx(0.01)
    assert frame['captured_at'] == pytest.approx(99.99)
    det = frame['detections']['accepted'][0]
    assert det['score'] == pytest.approx(0.9)
    assert det['cx'] == pytest.approx(320.0)
    assert det['cy'] == pytest.approx(240.0)
    assert frame['detections']['rejected'] == []


def test_normalization_refuses_a_non_mapping_payload():
    with pytest.raises(ValueError):
        normalize_detect_payload([1, 2, 3], captured_at=0.0)


# --- stream behaviour ---
def _stream(payloads, *, clock, sleeps, **kwargs):
    queue = list(payloads)

    def fetch():
        return queue.pop(0) if queue else None

    return LiveDetectionStream(fetch, clock=clock, sleep=sleeps.append, **kwargs)


def test_stream_yields_fresh_frames_in_order():
    now = [0.0]
    stream = _stream([_payload(1), _payload(2)], clock=lambda: now[0],
                     sleeps=[], max_frames=2)
    frames = list(stream)
    assert [f['frame_id'] for f in frames] == [1, 2]


def test_stream_drops_stale_frames_instead_of_forwarding_them():
    now = [0.0]
    stream = _stream([_payload(1, age=5.0), _payload(2)],
                     clock=lambda: now[0], sleeps=[], max_frames=1,
                     max_age_s=0.75)
    frames = list(stream)
    assert [f['frame_id'] for f in frames] == [2]


def test_stream_drops_repeated_frame_identity():
    now = [0.0]
    stream = _stream([_payload(1), _payload(1), _payload(2)],
                     clock=lambda: now[0], sleeps=[], max_frames=2)
    frames = list(stream)
    assert [f['frame_id'] for f in frames] == [1, 2]


def test_stream_exits_after_the_timeout_instead_of_spinning_forever():
    now = [0.0]

    def sleep(seconds):
        now[0] += seconds

    stream = LiveDetectionStream(lambda: None, clock=lambda: now[0],
                                 sleep=sleep, timeout_s=0.2, poll_s=0.05)
    assert list(stream) == []


def test_stream_honours_max_frames():
    now = [0.0]
    stream = _stream([_payload(i) for i in range(1, 11)], clock=lambda: now[0],
                     sleeps=[], max_frames=3)
    assert len(list(stream)) == 3


def test_stream_never_emits_a_regressing_capture_time():
    now = [100.0]
    stamps = iter([0.0, 1.0, -5.0, 3.0])

    def fetch():
        now[0] = next(stamps)
        return _payload(int(now[0]) + 10)

    stream = LiveDetectionStream(fetch, clock=lambda: now[0], sleep=lambda s: None,
                                 max_frames=3)
    frames = list(stream)
    stamps_out = [f['captured_at'] for f in frames]
    assert stamps_out == sorted(stamps_out)


# --- mock HTTP end to end ---
class _Handler(BaseHTTPRequestHandler):
    counter = 0

    def do_POST(self):
        length = int(self.headers.get('Content-Length') or 0)
        self.rfile.read(length)
        type(self).counter += 1
        body = json.dumps(_payload(type(self).counter)).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture()
def mock_detector():
    _Handler.counter = 0
    server = HTTPServer(('127.0.0.1', 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f'http://127.0.0.1:{server.server_address[1]}/detect'
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def test_stream_reads_the_real_http_contract(mock_detector):
    stream = LiveDetectionStream(url=mock_detector, model='search640', max_frames=2)
    frames = list(stream)
    assert len(frames) == 2
    assert frames[0]['detections']['accepted'][0]['color'] == 'red'


def test_a_mocked_http_stream_drives_a_complete_dry_run_mission(mock_detector):
    import json as _json
    from pathlib import Path as _Path
    from visual_servo_nav.config import load_config
    from visual_servo_nav.mission_orchestrator import (
        MissionConfig, MissionOrchestrator, MissionState,
    )
    worktree = _Path(__file__).resolve().parents[2]
    payload = _json.loads((worktree / 'visual_servo_config.json').read_text(encoding='utf-8'))
    payload['calibrated'] = False
    tmp = _Path(__file__).resolve().parent / '.tmp_stream_config.json'
    tmp.write_text(_json.dumps(payload), encoding='utf-8')
    try:
        servo_config = load_config(tmp)
    finally:
        tmp.unlink(missing_ok=True)
    look_pose = {0: 1559, 1: 1189, 2: 1870, 3: 922, 4: 1500}
    orchestrator = MissionOrchestrator(
        servo_config, MissionConfig(), link=None, arm=None, motion_enabled=False,
        calibrated=False, armed=False,
        arm_pose_lookup=lambda: dict(look_pose), clock=lambda: 0.0,
    )
    stream = LiveDetectionStream(url=mock_detector, model='search640', max_frames=5)
    seq = orchestrator.run_full_mission(detection_stream=stream, nav_ticks=[0.1])
    assert seq[-1] == MissionState.DONE, (seq, orchestrator.fault_reason)
    assert orchestrator.hazard_summary()['hardware_writes'] == 0
