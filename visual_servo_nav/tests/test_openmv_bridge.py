"""OpenMV dual-mode firmware syntax, stream framing parser, and dual-mode HTTP source tests."""
import ast
import importlib
import io
import json
import struct
from pathlib import Path

import cv2
import numpy as np
import pytest


def _encode_jpeg(w, h):
    img = np.full((h, w, 3), 120, dtype=np.uint8)
    ok, buf = cv2.imencode('.jpg', img)
    assert ok
    return buf.tobytes()


def test_openmv_dual_mode_firmware_is_valid_python_and_defines_both_modes():
    fw_path = Path(__file__).resolve().parents[1] / 'openmv_dual_mode_firmware.py'
    src = fw_path.read_text(encoding='utf-8')
    ast.parse(src)
    assert 'sensor.VGA' in src
    assert 'sensor.QVGA' in src
    assert 'WARMUP_FRAMES' in src


def test_frame_stream_parser_handles_noise_partial_reads_and_both_modes():
    bridge = importlib.import_module('visual_servo_nav.pi_openmv_bridge')
    parser = bridge.FrameStreamParser()
    jpg_h = _encode_jpeg(640, 480)
    jpg_l = _encode_jpeg(320, 240)
    pkt_h = bridge.pack_frame('H', jpg_h)
    pkt_l = bridge.pack_frame('L', jpg_l)

    stream = b'\x00\xffjunk\xaa\x55bad' + pkt_h + b'noise' + pkt_l
    out = []
    for i in range(0, len(stream), 37):
        out.extend(parser.feed(stream[i:i + 37]))

    assert len(out) == 2
    assert out[0]['mode'] == 'H' and out[0]['jpeg'] == jpg_h
    assert out[1]['mode'] == 'L' and out[1]['jpeg'] == jpg_l


def test_decode_rgb_accepts_640x480_when_expected_size_specified():
    sources = importlib.import_module('visual_servo_nav.sources')
    jpg = _encode_jpeg(640, 480)
    rgb = sources.decode_rgb(jpg, expected_size=(640, 480))
    assert rgb.shape == (480, 640, 3)
    with pytest.raises(ValueError):
        sources.decode_rgb(jpg)  # default 320x240 still rejects 640x480


def test_dual_mode_pi_source_grabs_mode_and_posts_mode_switch():
    sources = importlib.import_module('visual_servo_nav.sources')
    jpg_h = _encode_jpeg(640, 480)
    calls = []

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.close()

    def opener(req, timeout=0.5):
        url = req.full_url if hasattr(req, 'full_url') else req
        method = req.get_method() if hasattr(req, 'get_method') else 'GET'
        calls.append((method, url))
        if url.endswith('/status'):
            return Resp(json.dumps({
                'mode': 'H', 'width': 640, 'height': 480,
                'rotation_degrees': 180, 'last_frame_age_s': 0.05,
                'last_error': None,
            }).encode('utf-8'))
        if url.endswith('/frame'):
            return Resp(jpg_h)
        if url.endswith('/mode'):
            return Resp(json.dumps({'ok': True, 'mode': 'L'}).encode('utf-8'))
        raise AssertionError(url)

    src = sources.DualModePiFrameSource(opener=opener, expected_rotation=180)
    frame = src.grab()
    assert frame['mode'] == 'H'
    assert (frame['width'], frame['height']) == (640, 480)
    assert src.set_mode('L') is True
    assert ('POST', 'http://127.0.0.1:8092/mode') in calls
