"""Shared fixtures for the C26 unified test-hub tests.

Every fixture keeps the suite hermetic: no Pi access, no serial port, no real
systemd, no real camera. External effects are injected so the tests can prove
which calls a refused request never makes.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


class FakeClock:
    def __init__(self, start=1000.0):
        self.now = float(start)

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += float(seconds)


class Recorder:
    """Callable systemctl/journalctl stand-in that records argv and replies."""

    def __init__(self, active=(), start_rc=0, journal='log line\n'):
        self.active = set(active)
        self.start_rc = start_rc
        self.journal = journal
        self.calls = []
        self.start_count = 0

    def __call__(self, argv, timeout=None):
        argv = list(argv)
        self.calls.append(argv)
        if argv and argv[0] == 'journalctl':
            return SimpleNamespace(returncode=0, stdout=self.journal, stderr='')
        verb = argv[2] if len(argv) > 2 else ''
        if verb == 'is-active':
            unit = argv[3]
            if unit in self.active:
                return SimpleNamespace(returncode=0, stdout='active\n', stderr='')
            return SimpleNamespace(returncode=3, stdout='inactive\n', stderr='')
        if verb == 'start':
            self.start_count += 1
            if self.start_rc == 0:
                self.active.add(argv[3])
            return SimpleNamespace(returncode=self.start_rc, stdout='', stderr='')
        if verb == 'stop':
            self.active.discard(argv[3])
            return SimpleNamespace(returncode=0, stdout='', stderr='')
        if verb == 'show':
            unit = argv[-1]
            state = 'active' if unit in self.active else 'inactive'
            return SimpleNamespace(returncode=0, stdout=state + '\n', stderr='')
        if verb == 'journalctl':
            return SimpleNamespace(returncode=0, stdout=self.journal, stderr='')
        return SimpleNamespace(returncode=0, stdout='', stderr='')


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def recorder():
    return Recorder()


@pytest.fixture
def jpeg_bytes():
    import cv2
    import numpy as np

    def _make(width=640, height=480):
        image = np.zeros((height, width, 3), dtype=np.uint8)
        image[:, : max(1, width // 2)] = (30, 30, 200)
        ok, encoded = cv2.imencode('.jpg', image)
        assert ok
        return encoded.tobytes()

    return _make


@pytest.fixture
def write_report(tmp_path):
    def _write(module, payload):
        root = tmp_path / 'reports'
        root.mkdir(exist_ok=True)
        path = root / f'{module}.json'
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding='utf-8')
        return path
    return _write
