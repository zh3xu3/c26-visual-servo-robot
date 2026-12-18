import importlib
import hashlib
import json
import numpy as np
import pytest


def detect(image):
    return importlib.import_module('visual_alignment.color_baseline').detect_colors(image)


def test_red_blue_components_are_separate_and_have_no_pose_claim():
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    image[120:160, 30:70] = (255, 0, 0)
    image[140:180, 200:240] = (0, 0, 255)
    result = detect(image)
    assert result['status'] == 'color_candidates'
    assert [d['color'] for d in result['detections']] == ['red', 'blue']
    assert result['detections'][0]['bbox_xywh'] == [30, 120, 40, 40]
    assert result['pose_available'] is False
    assert result['grasp_ready'] is None
    assert result['hardware_io'] is False


def test_border_touching_candidate_is_not_complete_geometry():
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    image[210:, 100:150] = (0, 0, 255)
    candidate = detect(image)['detections'][0]
    assert candidate['touches_image_border'] is True
    assert candidate['geometry_status'] == 'unknown_clipped'


def test_empty_gray_and_small_specks_produce_unknown():
    image = np.full((240, 320, 3), 80, dtype=np.uint8)
    image[120:123, 60:63] = (255, 0, 0)
    assert detect(image)['status'] == 'unknown'


def test_background_object_not_selected_as_foreground():
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    image[:25, :25] = (0, 0, 255)
    result = detect(image)
    assert len(result['detections']) == 1
    assert result['foreground_candidates'] == []
    assert result['status'] == 'unknown'


@pytest.mark.parametrize('image', [np.zeros((120, 160, 3), np.uint8),
    np.zeros((240, 320, 3), np.float32), np.zeros((240, 320), np.uint8)])
def test_invalid_contract_rejected(image):
    with pytest.raises(ValueError):
        detect(image)


def test_recording_report_verifies_hash_and_never_overwrites(tmp_path):
    import cv2
    module = importlib.import_module('visual_alignment.color_baseline')
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    image[120:160, 30:70] = (0, 0, 255)
    path = tmp_path / 'frame.jpg'
    cv2.imwrite(str(path), image)
    manifest = tmp_path / 'groups.json'
    row = {'index': 2, 'file': 'frame.jpg', 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
           'foreground_color': 'red', 'visual_group': 'near_middle'}
    manifest.write_text(json.dumps({'schema': 'c26-exploratory-visual-groups-v1', 'images': [row]}))
    report = module.analyze(manifest, tmp_path / 'output')
    assert report['matched_foreground_color'] == [1, 1]
    assert report['pose_available'] is False
    with pytest.raises(FileExistsError):
        module.analyze(manifest, tmp_path / 'output')
    path.write_bytes(b'changed')
    with pytest.raises(ValueError, match='SHA256'):
        module.analyze(manifest, tmp_path / 'tampered')
