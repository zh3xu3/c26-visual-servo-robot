"""Live fixed-VGA pacing: a repeat grab must not become a source fault.

The Pi RED evidence (``fixed640-pi-nav-source-red.json``) showed an unpaced
client accepting 1/24 grabs and rejecting 23 as "reused or rewound": it asks for
a frame faster than the producer (11.2 FPS) can replace it, so it sees the same
identity again. That is not evidence of a bad camera, and it must not be an
immediate ``FAULT_STOP``.

Contract under test:

  * a repeated identity means "nothing new yet": wait a bounded time for a newer
    frame, never count the duplicate as a frame;
  * a *lower* identity is a true rewind and fails immediately, with no waiting;
  * ``/status`` and ``/frame`` are two requests, so a frame that advances between
    them is a transient race: converge on one consistent pair within the bound;
  * the bound stays below the existing 0.75 s stale gate; geometry, freshness,
    identity and fail-closed behaviour are unchanged;
  * CLI runs survive the ordinary duplicate case and still fault on a rewind.
"""
import importlib
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

VGA_W, VGA_H = 640, 480

# Chosen live wait: > 2 frame periods at the measured 11.2 FPS (89 ms), well
# under the 0.75 s stale gate and the 0.3 s settle/feedback window.
FRAME_WAIT_S = 0.25


def sources():
    return importlib.import_module('visual_servo_nav.sources')


def _vga_jpeg():
    rgb = np.full((VGA_H, VGA_W, 3), 180, dtype=np.uint8)
    rgb[120:160, 200:240] = (220, 30, 30)
    ok, buf = cv2.imencode('.jpg', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    assert ok
    return buf.tobytes()


JPEG = _vga_jpeg()


class Resp:
    def __init__(self, payload, headers=None):
        self.payload = payload
        self.headers = headers or {}

    def read(self, n=-1):
        return self.payload[:n] if n >= 0 else self.payload

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class Headers(dict):
    def get(self, key, default=None):
        return dict.get(self, key, default)


class FakeClock:
    """Monotonic clock advanced only by the source's injected sleep."""

    def __init__(self, start=1000.0):
        self.now = float(start)

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += max(0.0, seconds)


class RoundOpener:
    """Serve one status+frame pair per attempt.

    ``rounds`` is a list of ``(status_frame_id, body_frame_id)``; the last entry
    repeats forever. Every ``/frame`` request consumes one round, which models a
    producer that has (or has not) replaced the frame by the next grab.
    """

    def __init__(self, rounds):
        self.rounds = list(rounds)
        self.index = 0
        self.status_calls = 0
        self.frame_calls = 0

    def _round(self):
        return self.rounds[min(self.index, len(self.rounds) - 1)]

    def __call__(self, url, timeout=None):
        status_id, body_id = self._round()
        if url.endswith('/status'):
            self.status_calls += 1
            return Resp(json.dumps({
                'mode': 'H', 'width': VGA_W, 'height': VGA_H,
                'rotation_degrees': 180, 'last_frame_age_s': .01,
                'last_error': None, 'frame_id': status_id,
            }).encode('utf-8'))
        self.frame_calls += 1
        self.index += 1
        return Resp(JPEG, Headers({'X-C26-Frame-Id': str(body_id)}))


def _source(opener, clock, *, wait=FRAME_WAIT_S):
    return sources().FixedVgaFrameSource(
        opener=opener, expected_rotation=180, clock=clock,
        sleep=clock.sleep, frame_wait_s=wait)


# --- ordinary duplicate: wait, don't fault ---------------------------------

def test_repeated_identity_waits_for_a_new_frame_instead_of_faulting():
    clock = FakeClock()
    opener = RoundOpener([(10, 10)] * 3 + [(11, 11)])
    src = _source(opener, clock)
    assert src.grab()['frame_id'] == 10
    waited_from = clock.now
    frame = src.grab()
    assert frame['frame_id'] == 11, 'the fresh identity must be accepted'
    assert clock.now > waited_from, 'the source must actually wait'
    assert opener.frame_calls >= 3, 'the duplicate was re-polled, not counted'


def test_wait_is_bounded_and_reports_no_new_frame():
    clock = FakeClock()
    opener = RoundOpener([(10, 10)])
    src = _source(opener, clock)
    assert src.grab()['frame_id'] == 10
    waited_from = clock.now
    with pytest.raises(ValueError) as exc:
        src.grab()
    assert 'new frame' in str(exc.value)
    elapsed = clock.now - waited_from
    assert elapsed >= FRAME_WAIT_S - 1e-6
    assert elapsed < .75, 'the wait must stay below the stale gate'


def test_frame_wait_is_below_the_stale_gate_and_configured_bound():
    clock = FakeClock()
    src = _source(RoundOpener([(1, 1)]), clock)
    assert 0.15 <= src.frame_wait_s <= .30
    assert src.frame_wait_s < .75


# --- true rewind still fails immediately -----------------------------------

def test_lower_identity_is_a_true_rewind_and_fails_without_waiting():
    clock = FakeClock()
    src = _source(RoundOpener([(10, 10), (9, 9)]), clock)
    assert src.grab()['frame_id'] == 10
    before = clock.now
    with pytest.raises(ValueError) as exc:
        src.grab()
    assert 'rewound' in str(exc.value)
    assert clock.now == before, 'a rewind must not be retried'


def test_rewind_after_duplicates_still_fails_immediately():
    clock = FakeClock()
    src = _source(RoundOpener([(10, 10)] * 3 + [(9, 9)]), clock)
    assert src.grab()['frame_id'] == 10
    before = clock.now
    with pytest.raises(ValueError) as exc:
        src.grab()
    assert 'rewound' in str(exc.value), 'a rewind is not "no new frame yet"'
    assert clock.now - before < FRAME_WAIT_S, \
        'the rewind itself must not consume the pacing budget'


# --- transient split status/frame race -------------------------------------

def test_status_older_than_body_converges_within_the_bound():
    clock = FakeClock()
    # First attempt: status saw 5, the frame advanced to 6 between the requests.
    opener = RoundOpener([(5, 6), (6, 6)])
    src = _source(opener, clock)
    frame = src.grab()
    assert frame['frame_id'] == 6
    assert opener.status_calls >= 2, 'the split race was retried, not accepted'


def test_status_newer_than_body_also_converges():
    clock = FakeClock()
    opener = RoundOpener([(7, 6), (7, 7)])
    src = _source(opener, clock)
    assert src.grab()['frame_id'] == 7


def test_persistent_status_body_disagreement_fails_closed():
    clock = FakeClock()
    src = _source(RoundOpener([(5, 6)]), clock)
    with pytest.raises(ValueError) as exc:
        src.grab()
    assert 'did not converge' in str(exc.value)
    assert clock.now >= FRAME_WAIT_S - 1e-6


def test_split_race_after_a_good_frame_still_converges():
    clock = FakeClock()
    opener = RoundOpener([(10, 10), (10, 11), (11, 11)])
    src = _source(opener, clock)
    assert src.grab()['frame_id'] == 10
    assert src.grab()['frame_id'] == 11


# --- unchanged strictness --------------------------------------------------

def test_qvga_body_is_still_rejected_while_waiting():
    clock = FakeClock()

    def opener(url, timeout=None):
        if url.endswith('/status'):
            return Resp(json.dumps({
                'mode': 'H', 'width': VGA_W, 'height': VGA_H,
                'rotation_degrees': 180, 'last_frame_age_s': .01,
                'last_error': None, 'frame_id': 3}).encode('utf-8'))
        ok, buf = cv2.imencode('.jpg', np.zeros((240, 320, 3), np.uint8))
        assert ok
        clock.sleep(.01)
        return Resp(buf.tobytes(), Headers({'X-C26-Frame-Id': '3'}))

    with pytest.raises(ValueError) as exc:
        _source(opener, clock).grab()
    assert '640x480' in str(exc.value)


def test_missing_identity_is_still_rejected_immediately():
    clock = FakeClock()

    def opener(url, timeout=None):
        if url.endswith('/status'):
            return Resp(json.dumps({
                'mode': 'H', 'width': VGA_W, 'height': VGA_H,
                'rotation_degrees': 180, 'last_frame_age_s': .01,
                'last_error': None, 'frame_id': 3}).encode('utf-8'))
        return Resp(JPEG, Headers())

    before = clock.now
    with pytest.raises(ValueError) as exc:
        _source(opener, clock).grab()
    assert 'identity' in str(exc.value)
    assert clock.now == before


def test_stale_frame_is_still_rejected_immediately():
    clock = FakeClock()

    def opener(url, timeout=None):
        if url.endswith('/status'):
            return Resp(json.dumps({
                'mode': 'H', 'width': VGA_W, 'height': VGA_H,
                'rotation_degrees': 180, 'last_frame_age_s': .9,
                'last_error': None, 'frame_id': 3}).encode('utf-8'))
        return Resp(JPEG, Headers({'X-C26-Frame-Id': '3'}))

    with pytest.raises(ValueError) as exc:
        _source(opener, clock).grab()
    assert 'stale' in str(exc.value)


# --- CLI: ordinary duplicates must not become FAULT_STOP -------------------

class PacedOpener:
    """Producer model: one identity per ``every`` status+frame attempts.

    Both requests of one attempt report the same identity, so this models frame
    pacing rather than the split-read race.
    """

    def __init__(self, *, start_id=100, every=3, rewind=False):
        self.start_id = start_id
        self.every = every
        self.rewind = rewind
        self.calls = 0

    def _identity(self):
        attempt = self.calls // 2
        ident = self.start_id + attempt // self.every
        if self.rewind and attempt >= 1:
            ident = self.start_id - 2 * attempt
        return ident

    def __call__(self, url, timeout=None):
        ident = self._identity()
        self.calls += 1
        if url.endswith('/status'):
            return Resp(json.dumps({
                'mode': 'H', 'width': VGA_W, 'height': VGA_H,
                'rotation_degrees': 180, 'last_frame_age_s': .01,
                'last_error': None, 'frame_id': ident,
            }).encode('utf-8'))
        return Resp(JPEG, Headers({'X-C26-Frame-Id': str(ident)}))


class _FarDetector:
    def infer(self, rgb):
        return {'accepted': [{'color': 'red',
                              'box_xywh': [158., 120., 24., 24.]}],
                'rejected': []}


class _NearDetector:
    def infer(self, rgb):
        return {'accepted': [{'color': 'red',
                              'box_xywh': [148., 176., 24., 24.]}],
                'rejected': []}


class _Link:
    def __init__(self):
        self.armed = True
        self.commands = []
        self.stops = 0

    def submit_twist(self, vx, vy, omega):
        self.commands.append((vx, vy, omega))
        return True

    def stop(self):
        self.stops += 1
        self.armed = False
        return True

    def close(self):
        pass


class _LiveWheels:
    def __init__(self):
        self.seq = 0

    def next(self):
        import time as _time
        self.seq += 1
        return {'captured_at': _time.monotonic(), 'wheel_speeds': [0., 0., 0., 0.],
                'age_s': 0.0, 'seq': self.seq, 'clock': 'monotonic'}


class _OpenScan:
    def next(self):
        n = 360
        return {'ranges': [5.0] * n, 'angle_min': -math.pi,
                'angle_increment': 2 * math.pi / n, 'mount_yaw': 0.0, 'age_s': 0.0}


def _run_cli(tmp_path, monkeypatch, opener, *, rewind=False):
    import math as _math
    import json as _json
    from visual_servo_nav.config import load_config
    module = importlib.import_module('visual_servo_nav.dual_mode_cli')

    payload = _json.loads((Path(__file__).resolve().parents[2] /
                           'visual_servo_config.json').read_text(encoding='utf-8'))
    payload['calibrated'] = True
    cfg = tmp_path / 'servo.json'
    cfg.write_text(_json.dumps(payload), encoding='utf-8')

    clock = FakeClock()
    real_source = sources().FixedVgaFrameSource(
        opener=opener, expected_rotation=180, clock=clock, sleep=clock.sleep)
    link = _Link()
    monkeypatch.setattr(module, 'FixedVgaFrameSource', lambda **kw: real_source)
    monkeypatch.setattr(module, 'OnnxSearchDetector',
                        type('S', (), {'from_config': staticmethod(lambda p: _FarDetector())}))
    monkeypatch.setattr(module, 'load_detector', lambda p: _NearDetector())
    monkeypatch.setattr(module, '_make_link', lambda port: link)
    monkeypatch.setattr(module, '_wait_for_arm', lambda *a, **k: None)
    monkeypatch.setattr(module, 'live_producer_availability', lambda: {
        'scan': {'available': True, 'reason': 'test double'},
        'wheel_feedback': {'available': True, 'reason': 'test double'},
    })
    monkeypatch.setattr(module, 'JsonlSource',
                        lambda path: (_OpenScan() if str(path).endswith('scan')
                                      else _LiveWheels()))
    args = ['--search-runtime', 's.json', '--grasp-runtime', 'g.json',
            '--config', str(cfg), '--armed', '--port', '/dev/serial/by-id/x',
            '--obstacle-guard', '--scan', 'live://scan',
            '--require-stillstand', '--feedback', 'live://wheel',
            '--y-switch-thresh', '140', '--max-frames', '8',
            '--log-dir', str(tmp_path / 'logs')]
    processed, coord = module.run(module.build_parser().parse_args(args))
    trace = (Path(tmp_path) / 'logs' / 'trace.jsonl').read_text(encoding='utf-8')
    return processed, coord, trace, real_source


def test_cli_duplicate_grab_does_not_latch_source_error(tmp_path, monkeypatch):
    opener = PacedOpener(every=3)
    processed, coord, trace, src = _run_cli(tmp_path, monkeypatch, opener)
    assert processed >= 2
    assert 'source_error' not in trace
    assert src._last_frame_id >= 101, 'a genuinely newer frame was accepted'


def test_cli_true_rewind_still_latches_source_error(tmp_path, monkeypatch):
    opener = PacedOpener(every=3, rewind=True)
    processed, coord, trace, src = _run_cli(tmp_path, monkeypatch, opener)
    assert coord.latched is True
    assert coord.stop_reason == 'source_error'
    assert processed <= 2


# --- source-only live probe summariser -------------------------------------

def test_live_probe_counts_unique_frames_without_sleeping():
    probe_mod = importlib.import_module('visual_servo_nav.fixed640_live_probe')

    class Src:
        def __init__(self):
            self.ids = [1, 2, 3]
            self.index = 0

        def grab(self):
            ident = self.ids[min(self.index, len(self.ids) - 1)]
            self.index += 1
            return {'frame_id': ident}

    summary = probe_mod.probe(Src(), 5)
    assert summary['attempts'] == 5
    assert summary['accepted'] == 5
    assert summary['unique_ids'] == 3
    assert summary['first_id'] == 1 and summary['last_id'] == 3
    assert summary['errors'] == {}


def test_live_probe_counts_source_errors_instead_of_crashing():
    probe_mod = importlib.import_module('visual_servo_nav.fixed640_live_probe')

    class Src:
        def __init__(self):
            self.calls = 0

        def grab(self):
            self.calls += 1
            if self.calls == 1:
                raise ValueError('camera frame identity was reused or rewound')
            return {'frame_id': 7}

    summary = probe_mod.probe(Src(), 3)
    assert summary['accepted'] == 2
    assert summary['errors'] == {
        'camera frame identity was reused or rewound': 1}
    assert summary['unique_ids'] == 1
