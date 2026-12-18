"""P0 source identity: the served JPEG and its metadata must be one frame."""
import importlib
import json

import pytest


def api():
    return importlib.import_module('visual_servo_nav.sources')


JPEG = b'\xff\xd8' + b'0' * 400 + b'\xff\xd9'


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


FRESH = {'last_frame_age_s': .1, 'rotation_degrees': 180, 'last_error': None,
         'mode': 'H', 'width': 640, 'height': 480, 'frame_id': 7,
         'mode_generation': 2}


def opener(status, jpeg, header_id=None, calls=None):
    def open_(url, timeout=None):
        if calls is not None:
            calls.append(url)
        if url.endswith('/status'):
            return Resp(json.dumps(status).encode())
        headers = Headers() if header_id is None else Headers({'X-C26-Frame-Id': str(header_id)})
        return Resp(jpeg, headers)
    return open_


def test_frame_identity_is_taken_from_the_body_header():
    src = api().DualModePiFrameSource(opener(FRESH, JPEG, 7), 'http://127.0.0.1:8092')
    frame = src.grab()
    assert frame['frame_id'] == 7
    assert frame['mode'] == 'H'
    assert frame['width'] == 640 and frame['height'] == 480


def test_status_and_body_disagreement_yields_unknown_identity():
    src = api().DualModePiFrameSource(opener(dict(FRESH, frame_id=3), JPEG, 7),
                                      'http://127.0.0.1:8092')
    assert src.grab()['frame_id'] is None, 'mismatched metadata must not be trusted'


def test_missing_header_falls_back_to_the_status_identity():
    src = api().DualModePiFrameSource(opener(FRESH, JPEG), 'http://127.0.0.1:8092')
    assert src.grab()['frame_id'] == 7


def test_no_identity_anywhere_is_reported_as_unknown():
    status = {k: v for k, v in FRESH.items() if k != 'frame_id'}
    src = api().DualModePiFrameSource(opener(status, JPEG), 'http://127.0.0.1:8092')
    assert src.grab()['frame_id'] is None


def test_mode_generation_is_passed_through():
    src = api().DualModePiFrameSource(opener(FRESH, JPEG, 7), 'http://127.0.0.1:8092')
    assert src.grab()['mode_generation'] == 2


def test_stale_or_errored_status_still_refuses_the_frame():
    bad = dict(FRESH, last_frame_age_s=.9)
    with pytest.raises(ValueError):
        api().DualModePiFrameSource(opener(bad, JPEG, 7), 'http://127.0.0.1:8092').grab()
    bad = dict(FRESH, last_error='serial gone')
    with pytest.raises(ValueError):
        api().DualModePiFrameSource(opener(bad, JPEG, 7), 'http://127.0.0.1:8092').grab()


def test_malformed_header_is_treated_as_unknown_identity():
    src = api().DualModePiFrameSource(opener(FRESH, JPEG, 'not-an-int'),
                                      'http://127.0.0.1:8092')
    assert src.grab()['frame_id'] is None
