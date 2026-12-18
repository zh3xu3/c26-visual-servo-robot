import importlib
import importlib.util
import json

import cv2
import numpy as np
import pytest

from visual_alignment.geometry import PoseEstimate
from visual_alignment.observations import TargetEstimate
from visual_alignment.replay import ReplayEntry


def require_annotations_api():
    assert importlib.util.find_spec('visual_alignment.annotations') is not None, (
        'annotation and session-safe evaluation API has not been implemented')
    return importlib.import_module('visual_alignment.annotations')


def row(session_id='session-a', frame_id=1, *, status='present', keypoints=None,
        visible=None, image='frames/frame.png'):
    if keypoints is None:
        keypoints = [[10.0 + index, 20.0] for index in range(8)]
    if visible is None:
        visible = [True] * 8
    return {
        'session_id': session_id,
        'frame_id': frame_id,
        'captured_at': float(frame_id),
        'image': image,
        'status': status,
        'keypoints_xy': keypoints,
        'visible': visible,
    }


def write_manifest(tmp_path, rows):
    frames = tmp_path / 'frames'
    frames.mkdir(parents=True, exist_ok=True)
    for item in rows:
        image = tmp_path / item['image']
        image.parent.mkdir(parents=True, exist_ok=True)
        assert cv2.imwrite(str(image), np.zeros((240, 320, 3), dtype=np.uint8))
    manifest = tmp_path / 'annotations.jsonl'
    manifest.write_text(''.join(json.dumps(item) + '\n' for item in rows),
                        encoding='utf-8')
    return manifest


def estimate(session_id, frame_id, *, dx=0.0):
    corners = tuple((10.0 + index + dx, 20.0) for index in range(8))
    pose = PoseEstimate(True, 'ok', (0.01, 0.0, 0.4),
                        ((1, 0, 0), (0, 1, 0), (0, 0, 1)), 0.2, 8)
    return TargetEstimate(session_id, frame_id, corners, (True,) * 8,
                          (0.9,) * 8, 0.95, pose, True, 'ok')


def test_annotation_loader_validates_present_absent_and_ambiguous_rows(tmp_path):
    api = require_annotations_api()
    hidden = [None] * 8
    invisible = [False] * 8
    rows = [
        row(),
        row('session-b', status='absent', keypoints=hidden, visible=invisible,
            image='frames/absent.png'),
        row('session-c', status='ambiguous', keypoints=hidden, visible=invisible,
            image='frames/ambiguous.png'),
    ]

    annotations = api.load_annotations(write_manifest(tmp_path, rows))

    assert [item.status for item in annotations] == ['present', 'absent', 'ambiguous']
    assert annotations[0].keypoints_xy[0] == (10.0, 20.0)
    assert annotations[1].keypoints_xy == (None,) * 8


def test_annotation_loader_rejects_coordinate_visibility_mismatch(tmp_path):
    api = require_annotations_api()
    invalid = row(visible=[False] + [True] * 7)

    with pytest.raises(ValueError, match='visibility'):
        api.load_annotations(write_manifest(tmp_path, [invalid]))


@pytest.mark.parametrize('bad_point', [[float('nan'), 20.0], [-0.1, 20.0], [320.0, 20.0]])
def test_annotation_loader_rejects_nonfinite_or_out_of_frame_keypoints(tmp_path, bad_point):
    api = require_annotations_api()
    points = [[10.0 + index, 20.0] for index in range(8)]
    points[0] = bad_point

    with pytest.raises(ValueError, match='keypoint'):
        api.load_annotations(write_manifest(tmp_path, [row(keypoints=points)]))


def test_annotation_loader_rejects_duplicate_frames_and_path_escape(tmp_path):
    api = require_annotations_api()
    duplicate = [row(), row(image='frames/other.png')]
    with pytest.raises(ValueError, match='duplicate'):
        api.load_annotations(write_manifest(tmp_path, duplicate))

    escaped = row(image='../outside.png')
    manifest = write_manifest(tmp_path / 'escape', [escaped])
    with pytest.raises(ValueError, match='recording root'):
        api.load_annotations(manifest)


def test_annotation_loader_rejects_duplicate_json_fields(tmp_path):
    api = require_annotations_api()
    image_dir = tmp_path / 'frames'
    image_dir.mkdir()
    assert cv2.imwrite(str(image_dir / 'frame.png'),
                       np.zeros((240, 320, 3), dtype=np.uint8))
    manifest = tmp_path / 'annotations.jsonl'
    manifest.write_text(
        '{"session_id":"good","session_id":"overwritten",'
        '"frame_id":1,"captured_at":1.0,"image":"frames/frame.png",'
        '"status":"absent","keypoints_xy":' + json.dumps([None] * 8) +
        ',"visible":' + json.dumps([False] * 8) + '}\n',
        encoding='utf-8')

    with pytest.raises(ValueError, match='duplicate JSON field'):
        api.load_annotations(manifest)


def test_session_split_requires_complete_disjoint_session_assignments(tmp_path):
    api = require_annotations_api()
    rows = [row(f'session-{index}', image=f'frames/{index}.png') for index in range(3)]
    annotations = api.load_annotations(write_manifest(tmp_path, rows))

    splits = api.split_by_session(annotations, {
        'session-0': 'train', 'session-1': 'validation', 'session-2': 'test'})
    assert {name: len(records) for name, records in splits.items()} == {
        'train': 1, 'validation': 1, 'test': 1}
    with pytest.raises(ValueError, match='every session'):
        api.split_by_session(annotations, {'session-0': 'train', 'session-1': 'validation'})


def test_replay_evaluation_reports_visible_keypoint_error_and_false_accepts(tmp_path):
    api = require_annotations_api()
    present = row('session-present', frame_id=1)
    absent = row('session-absent', frame_id=1, status='absent',
                 keypoints=[None] * 8, visible=[False] * 8,
                 image='frames/absent.png')
    annotations = api.load_annotations(write_manifest(tmp_path, [present, absent]))
    entries = (
        ReplayEntry(1, 'session-present', 'valid', 'ok',
                    estimate('session-present', 1, dx=3.0)),
        ReplayEntry(1, 'session-absent', 'valid', 'ok',
                    estimate('session-absent', 1)),
    )

    report = api.evaluate_replay(annotations, entries)

    assert report.accepted_present_count == 1
    assert report.false_accept_count == 1
    assert report.present_acceptance_rate == 1.0
    assert report.visible_keypoint_count == 8
    assert report.matched_visible_keypoint_count == 8
    assert report.visible_keypoint_recall == 1.0
    assert report.visible_keypoint_precision == 0.5
    assert report.keypoint_pixel_mae == pytest.approx(3.0)
    assert report.keypoint_pixel_p95 == pytest.approx(3.0)


def test_replay_evaluation_requires_exact_frame_alignment(tmp_path):
    api = require_annotations_api()
    annotations = api.load_annotations(write_manifest(tmp_path, [row()]))

    with pytest.raises(ValueError, match='exact frame set'):
        api.evaluate_replay(annotations, ())


def test_replay_evaluation_rejects_malformed_valid_estimate(tmp_path):
    api = require_annotations_api()
    annotations = api.load_annotations(write_manifest(tmp_path, [row()]))
    malformed = ReplayEntry(1, 'session-a', 'valid', 'ok', 'not-a-target-estimate')

    with pytest.raises(ValueError, match='valid replay estimate'):
        api.evaluate_replay(annotations, (malformed,))
