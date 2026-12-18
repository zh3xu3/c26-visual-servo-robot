"""Dual-resolution detector tests: 640x480 letterbox, 8400 decode, search HSV thresholds."""
import importlib
import json
from pathlib import Path

import numpy as np
import pytest


def api():
    return importlib.import_module('visual_servo_nav.detectors')


def _make_cube_image(w=640, h=480, box=(300, 180, 12, 12), color='red'):
    rgb = np.full((h, w, 3), 220, dtype=np.uint8)
    x, y, bw, bh = box
    rgb[y:y + bh, x:x + bw] = (230, 20, 20) if color == 'red' else (20, 40, 230)
    return rgb


def test_preprocess_640_letterboxes_480_into_640_square():
    rgb = np.full((480, 640, 3), 255, dtype=np.uint8)
    tensor = api().preprocess_640(rgb)
    assert tensor.shape == (1, 3, 640, 640)
    assert tensor.dtype == np.float32
    assert np.allclose(tensor[0, :, :80, :], 114.0 / 255.0)
    assert np.allclose(tensor[0, :, 80:560, :], 1.0)
    assert np.allclose(tensor[0, :, 560:, :], 114.0 / 255.0)


def test_preprocess_640_rejects_wrong_resolution():
    rgb = np.zeros((240, 320, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        api().preprocess_640(rgb)


def test_decode_640_unletterboxes_and_applies_nms():
    output = np.zeros((1, 6, 8400), dtype=np.float32)
    # Two overlapping red boxes around (320, 240) in 640x480 -> y_letterbox = 240 + 80 = 320
    output[0, :, 0] = [320.0, 320.0, 40.0, 40.0, 0.90, 0.05]
    output[0, :, 1] = [322.0, 321.0, 40.0, 40.0, 0.80, 0.05]
    # Distant blue box at (100, 100) in 640x480 -> y_letterbox = 180
    output[0, :, 2] = [100.0, 180.0, 16.0, 16.0, 0.05, 0.65]

    kept = api().decode_640(output, confidence=0.25, nms_iou=0.5)
    assert len(kept) == 2
    assert kept[0]['color'] == 'red'
    assert kept[0]['box_xywh'] == pytest.approx([300.0, 220.0, 40.0, 40.0])
    assert kept[1]['color'] == 'blue'
    assert kept[1]['box_xywh'] == pytest.approx([92.0, 92.0, 16.0, 16.0])


def test_search_hsv_filter_accepts_small_far_cube_that_grasp_threshold_rejects():
    # A 6x6 red patch has 36 pixels -> rejected by strict 50px grasp filter,
    # accepted by search-mode 20px / 5px-extent filter.
    rgb = _make_cube_image(640, 480, box=(300, 140, 6, 6), color='red')
    det = [{'color': 'red', 'box_xywh': [298.0, 138.0, 10.0, 10.0], 'confidence': 0.6}]

    search_res = api().filter_color_support(
        rgb, det, min_component_pixels=20, min_component_fraction=0.015, min_component_extent=5)
    strict_res = api().filter_color_support(
        rgb, det, min_component_pixels=50, min_component_fraction=0.02, min_component_extent=8)

    assert len(search_res['accepted']) == 1
    assert len(strict_res['accepted']) == 0
    assert strict_res['rejected'][0]['reason'] == 'insufficient_color_support'


def test_scale_detections_maps_640x480_boxes_to_canonical_320x240():
    result = {
        'accepted': [{'color': 'blue', 'box_xywh': [320.0, 200.0, 40.0, 20.0], 'confidence': 0.8}],
        'rejected': [],
    }
    scaled = api().scale_detections_to_canonical(result, src_w=640, src_h=480)
    item = scaled['accepted'][0]
    assert item['box_xywh'] == pytest.approx([160.0, 100.0, 20.0, 10.0])
    assert item['raw_box_xywh'] == pytest.approx([320.0, 200.0, 40.0, 20.0])


def test_search_detector_from_config_rejects_wrong_schema(tmp_path):
    cfg = tmp_path / 'bad.json'
    cfg.write_text(json.dumps({'schema': 'wrong'}), encoding='utf-8')
    with pytest.raises(ValueError):
        api().OnnxSearchDetector.from_config(cfg)
