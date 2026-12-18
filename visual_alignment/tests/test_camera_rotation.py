import importlib
import io
import json
from PIL import Image
import pytest


def api():
    return importlib.import_module('visual_alignment.camera_rotation_capture')


def test_rotation_moves_corners_and_keeps_image_dimensions():
    image = Image.new('RGB', (320, 240), 'black')
    image.paste('red', (0, 0, 80, 80))
    image.paste('blue', (240, 160, 320, 240))
    source = io.BytesIO()
    image.save(source, format='PNG')
    decoded = Image.open(io.BytesIO(api().rotate_jpeg(source.getvalue())))
    assert decoded.size == (320, 240)
    assert decoded.getpixel((10, 10))[2] > 200
    assert decoded.getpixel((310, 230))[0] > 200


@pytest.mark.parametrize('status', [
    {'last_frame_age_s': 2, 'last_error': None},
    {'last_frame_age_s': None, 'last_error': None},
    {'last_frame_age_s': .01, 'last_error': 'disconnected'},
])
def test_http_reader_rejects_stale_or_failed_camera(status, monkeypatch):
    monkeypatch.setattr(api(), 'urlopen', lambda *a, **k: io.BytesIO(json.dumps(status).encode()))
    with pytest.raises(ValueError):
        api().RotatedHTTPReader('http://127.0.0.1:8091').read_frame()


def test_reader_rotates_source_and_has_no_serial_writes(monkeypatch):
    source = io.BytesIO()
    Image.new('RGB', (320, 240), 'red').save(source, format='JPEG')
    def fetch(url, **kwargs):
        return io.BytesIO(json.dumps({'last_frame_age_s': .01, 'last_error': None}).encode()
                         if url.endswith('/status') else source.getvalue())
    monkeypatch.setattr(api(), 'urlopen', fetch)
    reader = api().RotatedHTTPReader('http://127.0.0.1:8091')
    assert Image.open(io.BytesIO(reader.read_frame())).size == (320, 240)
    reader.close()
    assert not hasattr(reader, 'serial')
