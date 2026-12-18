import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from visual_alignment import manual_capture_server as server


def jpeg(blocks):
    rgb = np.full((240, 320, 3), 100, dtype=np.uint8)
    for x, y, w, h, color in blocks:
        rgb[y:y+h, x:x+w] = color
    stream = io.BytesIO()
    Image.fromarray(rgb).save(stream, format='JPEG', quality=100)
    return stream.getvalue()


def preview(data, color='blue', age=.1):
    assert hasattr(server, 'vision_preview'), 'same-frame vision preview is missing'
    return server.vision_preview(data, age, color)


def test_center_is_only_visual_reference_not_grasp_acceptance():
    result = preview(jpeg([(140, 130, 48, 50, (0, 0, 255))]))
    assert result['hint'] == 'near_reference_x'
    assert result['grasp_ready'] is None
    assert result['hardware_io'] is False
    assert abs(result['delta_xy_px'][0]) < 2


@pytest.mark.parametrize('x,hint', [(70, 'image_left'), (220, 'image_right')])
def test_image_direction_relative_to_reference(x, hint):
    assert preview(jpeg([(x, 130, 40, 50, (0, 0, 255))]))['hint'] == hint


def test_clipped_candidate_overrides_direction():
    result = preview(jpeg([(290, 130, 30, 50, (0, 0, 255))]))
    assert result['hint'] == 'unknown_clipped'
    assert result['delta_xy_px'] is None


def test_empty_scene_and_wrong_color_are_unknown():
    assert preview(jpeg([]))['hint'] == 'unknown_target'
    assert preview(jpeg([(100, 130, 40, 50, (255, 0, 0))]))['hint'] == 'unknown_target'


def test_multiple_selected_color_candidates_are_ambiguous():
    assert preview(jpeg([(40, 130, 30, 40, (0, 0, 255)),
                         (220, 130, 30, 40, (0, 0, 255))]))['hint'] == 'unknown_multiple'


@pytest.mark.parametrize('age', [1.1, float('nan'), -1])
def test_stale_frames_rejected(age):
    with pytest.raises(ValueError, match='fresh'):
        preview(jpeg([]), age=age)


def test_red_has_its_own_reference():
    result = preview(jpeg([(138, 140, 48, 50, (255, 0, 0))]), 'red')
    assert result['hint'] == 'near_reference_x'
    assert result['reference']['image'] == '20261011T070352_057893Z_7294cf.jpg'


def test_invalid_color_rejected():
    with pytest.raises(ValueError, match='color'):
        preview(jpeg([]), 'green')


def test_centered_small_high_block_is_far_appearance_not_grasp_ready():
    result = preview(jpeg([(115, 83, 93, 30, (0, 0, 255))]))
    assert result['hint'] == 'near_reference_x'
    assert result.get('range_hint') == 'far_appearance'
    assert result['distance_mm'] is None
    assert result['grasp_ready'] is None


def test_small_region_alone_does_not_imply_far():
    result = preview(jpeg([(140, 145, 48, 30, (0, 0, 255))]))
    assert result.get('range_hint') == 'unknown_range'


def test_moderately_smaller_and_higher_region_reports_appearance_change():
    result = preview(jpeg([(103, 110, 134, 48, (0, 0, 255))]))
    assert result['range_hint'] == 'smaller_higher'
    assert result['distance_mm'] is None


def test_clipped_target_has_no_range_estimate():
    result = preview(jpeg([(290, 100, 30, 30, (0, 0, 255))]))
    assert result.get('range_hint') == 'unknown_range'
    assert result['scale_ratios'] is None


def test_original_fixed_camera_far_and_reference_samples():
    root = Path('D:/c26_isaac/arm_runs/visual_alignment/20261011_manual_scene_review')
    if not (root / 'manifest.jsonl').exists():
        pytest.skip('real camera review artifacts unavailable')
    rows = [json.loads(line) for line in (root / 'manifest.jsonl').read_text(encoding='utf-8').splitlines()]
    checked = 0
    for row in rows:
        if row['image'] in [ref['image'] for ref in server.VISUAL_REFERENCES.values()] or row['label'].endswith('偏远'):
            color = 'blue' if row['label'].startswith('蓝') else 'red'
            result = preview((root / row['image']).read_bytes(), color)
            expected = 'far_appearance' if row['label'].endswith('偏远') else 'reference_appearance'
            assert result.get('range_hint') == expected, row['image']
            checked += 1
    assert checked == 5
