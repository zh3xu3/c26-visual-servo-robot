"""Frame sources: Pi HTTP contract and offline replay, both motion-free."""
import importlib
import json
from pathlib import Path
from urllib.error import URLError

import pytest


def api():
    return importlib.import_module('visual_servo_nav.sources')


class Response:
    def __init__(self, payload=b'', status=200):
        self.payload, self.status = payload, status

    def read(self, n=-1):
        return self.payload[:n] if n >= 0 else self.payload

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


JPEG = b'\xff\xd8' + b'0' * 200 + b'\xff\xd9'


def opener(status, jpeg, calls=None):
    def open_(url, timeout=None):
        if calls is not None:
            calls.append(url)
        if url.endswith('/status'):
            return Response(json.dumps(status).encode())
        return Response(jpeg)
    return open_


FRESH = {'last_frame_age_s': .1, 'rotation_degrees': 180, 'last_error': None}


def test_pi_source_returns_a_fresh_rotated_frame():
    calls = []
    source = api().PiFrameSource(opener(FRESH, JPEG, calls), 'http://127.0.0.1:8092')
    frame = source.grab()
    assert frame['rotation_degrees'] == 180
    assert frame['jpeg'] == JPEG
    assert len(calls) == 2 and calls[0].endswith('/status')


@pytest.mark.parametrize('status', [
    {'last_frame_age_s': .9, 'rotation_degrees': 180, 'last_error': None},
    {'last_frame_age_s': -.1, 'rotation_degrees': 180, 'last_error': None},
    {'last_frame_age_s': .1, 'rotation_degrees': 0, 'last_error': None},
    {'last_frame_age_s': .1, 'rotation_degrees': 180, 'last_error': 'camera gone'},
    {'last_frame_age_s': 'soon', 'rotation_degrees': 180, 'last_error': None},
])
def test_pi_source_refuses_a_degraded_camera(status):
    source = api().PiFrameSource(opener(status, JPEG), 'http://127.0.0.1:8092')
    with pytest.raises(ValueError):
        source.grab()


def test_pi_source_refuses_a_short_or_oversized_body():
    source = api().PiFrameSource(opener(FRESH, b'\xff\xd8'), 'http://127.0.0.1:8092')
    with pytest.raises(ValueError):
        source.grab()


def test_pi_source_surfaces_transport_failure_as_value_error():
    def failing(url, timeout=None):
        raise URLError('down')
    source = api().PiFrameSource(failing, 'http://127.0.0.1:8092')
    with pytest.raises(ValueError):
        source.grab()


def test_replay_source_walks_images_in_order(tmp_path):
    for i in range(3):
        (tmp_path / f'frame-{i}.jpg').write_bytes(JPEG)
    source = api().ReplayFrameSource(tmp_path)
    seen = [source.grab()['jpeg'] for _ in range(3)]
    assert seen == [JPEG] * 3
    assert source.exhausted is True
    assert source.grab() is None


def test_replay_source_rejects_an_empty_directory(tmp_path):
    with pytest.raises(ValueError):
        api().ReplayFrameSource(tmp_path)


def test_replay_source_rejects_a_missing_directory(tmp_path):
    with pytest.raises(ValueError):
        api().ReplayFrameSource(tmp_path / 'absent')


def test_replay_source_ignores_non_image_files(tmp_path):
    (tmp_path / 'frame-0.jpg').write_bytes(JPEG)
    (tmp_path / 'notes.txt').write_text('not an image', encoding='utf-8')
    source = api().ReplayFrameSource(tmp_path)
    assert source.grab()['jpeg'] == JPEG
    assert source.grab() is None


def test_decode_rejects_a_corrupt_jpeg():
    with pytest.raises(ValueError):
        api().decode_rgb(JPEG + b'garbage' * 4)


def test_decode_enforces_the_320x240_geometry():
    import numpy as np
    import cv2
    wrong = cv2.imencode('.jpg', np.zeros((480, 640, 3), np.uint8))[1].tobytes()
    with pytest.raises(ValueError):
        api().decode_rgb(wrong)


def test_decode_returns_rgb_for_a_valid_320x240_jpeg():
    import numpy as np
    import cv2
    ok = cv2.imencode('.jpg', np.zeros((240, 320, 3), np.uint8))[1].tobytes()
    rgb = api().decode_rgb(ok)
    assert rgb.shape == (240, 320, 3) and rgb.dtype == np.uint8
