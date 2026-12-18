"""Camera module: real geometry, frame identity and explicit faults."""
import json

import pytest

from c26_test_hub.camera import PiCameraClient


class FakeResponse:
    def __init__(self, body, headers=None, status=200):
        self._body = body
        self.headers = headers or {}
        self.status = status

    def read(self, limit=None):
        return self._body if limit is None else self._body[:limit]

    def getcode(self):
        return self.status

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def opener_for(status, frame):
    def _open(url, timeout=None):
        if url.endswith('/status'):
            body = json.dumps(status).encode('utf-8') if not isinstance(status, bytes) else status
            return FakeResponse(body, {'Content-Type': 'application/json'})
        if url.endswith('/frame'):
            return FakeResponse(frame, {'Content-Type': 'image/jpeg'})
        raise AssertionError(f'unexpected url {url}')
    return _open


def test_status_reports_real_geometry_and_frame_identity(jpeg_bytes):
    client = PiCameraClient(base='http://127.0.0.1:8092', opener=opener_for(
        {'ok': True, 'width': 640, 'height': 480, 'rotation_degrees': 180,
         'frame_id': 616845, 'last_frame_age_s': 0.09, 'last_error': None},
        jpeg_bytes()))
    status = client.status()
    assert status == {
        'ok': True, 'width': 640, 'height': 480, 'rotation_degrees': 180,
        'frame_id': 616845, 'age_s': pytest.approx(0.09), 'error': None,
        'source': '8092', 'geometry': '640x480',
    }


def test_snapshot_decodes_a_real_640x480_jpeg(jpeg_bytes):
    client = PiCameraClient(base='http://127.0.0.1:8092', opener=opener_for(
        {'ok': True, 'width': 640, 'height': 480, 'frame_id': 5,
         'last_frame_age_s': 0.1}, jpeg_bytes()))
    snap = client.snapshot()
    assert snap['width'] == 640 and snap['height'] == 480
    assert snap['frame_id'] == 5
    assert len(snap['jpeg_sha256']) == 64
    assert snap['decoded'] is True


def test_camera_fault_is_reported_not_hidden():
    client = PiCameraClient(base='http://127.0.0.1:8092', opener=opener_for(
        {'ok': False, 'last_error': 'serial timeout'}, b''))
    status = client.status()
    assert status['ok'] is False
    assert 'serial timeout' in status['error']


def test_wrong_geometry_is_an_explicit_fault(jpeg_bytes):
    client = PiCameraClient(base='http://127.0.0.1:8092', opener=opener_for(
        {'ok': True, 'width': 320, 'height': 240, 'frame_id': 1,
         'last_frame_age_s': 0.1}, jpeg_bytes(320, 240)))
    with pytest.raises(ValueError):
        client.snapshot()


def test_undecodable_body_is_an_explicit_fault():
    client = PiCameraClient(base='http://127.0.0.1:8092', opener=opener_for(
        {'ok': True, 'width': 640, 'height': 480, 'frame_id': 1,
         'last_frame_age_s': 0.1}, b'not a jpeg'))
    with pytest.raises(ValueError):
        client.snapshot()


def test_transport_failure_surfaces_as_value_error():
    def broken(url, timeout=None):
        raise OSError('connection refused')

    client = PiCameraClient(base='http://127.0.0.1:8092', opener=broken)
    status = client.status()
    assert status['ok'] is False and 'connection refused' in status['error']


def test_base_url_must_be_explicit_http_loopback():
    for bad in ('', 'ftp://x', 'http://0.0.0.0:8092', 'http://example.com:8092'):
        with pytest.raises(ValueError):
            PiCameraClient(base=bad)
