"""Tests for the fixed-VGA 640x480 dataset capture tool (CLI + Web UI)."""
import importlib
import json
import threading
from urllib.request import Request, urlopen

import cv2
import numpy as np
import pytest


def api():
    return importlib.import_module('visual_servo_nav.capture_vga')


def _jpeg(w, h, value=90):
    img = np.full((h, w, 3), value, dtype=np.uint8)
    ok, buf = cv2.imencode('.jpg', img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    assert ok
    return buf.tobytes()


class FakeVgaSource:
    def __init__(self, w=640, h=480):
        self.w = w
        self.h = h
        self.frame_id = 100

    def grab(self):
        self.frame_id += 1
        return {
            'jpeg': _jpeg(self.w, self.h, value=60 + (self.frame_id % 100)),
            'mode': 'H',
            'width': self.w,
            'height': self.h,
            'rotation_degrees': 180,
            'age_s': 0.04,
            'frame_id': self.frame_id,
        }


def test_capture_one_saves_verified_640x480_jpeg_and_manifest(tmp_path):
    store = api().VgaCaptureStore(tmp_path, FakeVgaSource())
    row = store.capture_one(session='train_20261123', tag='red')

    saved = tmp_path / 'train_20261123' / row['file']
    assert saved.is_file()
    decoded = cv2.imread(str(saved), cv2.IMREAD_COLOR)
    assert decoded is not None
    assert decoded.shape == (480, 640, 3)
    assert row['width'] == 640 and row['height'] == 480
    assert row['frame_id'] == 101
    assert row['tag'] == 'red'
    assert row['rotation_degrees'] == 180
    assert row['motion_enabled'] is False

    manifest = tmp_path / 'train_20261123' / 'manifest.jsonl'
    rows = [json.loads(line) for line in manifest.read_text(encoding='utf-8').splitlines()]
    assert len(rows) == 1
    assert rows[0]['sha256'] == row['sha256']


def test_capture_one_rejects_qvga_payload_without_writing_file(tmp_path):
    store = api().VgaCaptureStore(tmp_path, FakeVgaSource(w=320, h=240))
    with pytest.raises(ValueError, match='640x480'):
        store.capture_one(session='bad_run', tag='red')
    assert not (tmp_path / 'bad_run').exists()


def test_capture_one_rejects_unsafe_session_names(tmp_path):
    store = api().VgaCaptureStore(tmp_path, FakeVgaSource())
    for bad in ('', '../escape', 'a/b', 'has space', '..'):
        with pytest.raises(ValueError):
            store.capture_one(session=bad, tag='red')


def test_capture_web_server_serves_page_and_saves_640x480_sample(tmp_path):
    store = api().VgaCaptureStore(tmp_path, FakeVgaSource())
    server = api().make_capture_server(store, host='127.0.0.1', port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urlopen(f'http://127.0.0.1:{port}/', timeout=3) as r:
            html = r.read().decode('utf-8')
        assert '640' in html and '480' in html

        with urlopen(f'http://127.0.0.1:{port}/frame', timeout=3) as r:
            raw = r.read()
        bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        assert bgr.shape == (480, 640, 3)

        req = Request(
            f'http://127.0.0.1:{port}/capture',
            data=json.dumps({'session': 'smoke_20261123', 'tag': 'blue'}).encode('utf-8'),
            headers={'Content-Type': 'application/json'},
            method='POST',
        )
        with urlopen(req, timeout=3) as r:
            res = json.loads(r.read().decode('utf-8'))
        assert res['ok'] is True
        assert res['sample']['width'] == 640 and res['sample']['height'] == 480
        saved = tmp_path / 'smoke_20261123' / res['sample']['file']
        assert cv2.imread(str(saved)).shape == (480, 640, 3)
    finally:
        server.shutdown()
        server.server_close()
