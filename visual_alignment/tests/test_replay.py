import importlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import cv2

from visual_alignment.geometry import PoseEstimate
from visual_alignment.observations import FrameObservation, TargetEstimate


def require_replay_api():
    assert importlib.util.find_spec('visual_alignment.replay') is not None, (
        'recorded-frame replay API has not been implemented')
    return importlib.import_module('visual_alignment.replay')


def observation(frame_id, captured_at, session_id='s1'):
    return FrameObservation(np.zeros((240, 320, 3), dtype=np.uint8),
                            frame_id, captured_at, session_id)


def target(frame):
    pose = PoseEstimate(True, 'ok', (0.01, 0.0, 0.4),
                        ((1, 0, 0), (0, 1, 0), (0, 0, 1)), 0.2, 8)
    return TargetEstimate(frame.session_id, frame.frame_id,
                          ((0.0, 0.0),) * 8, (True,) * 8,
                          (0.9,) * 8, 0.95, pose, True, 'ok')


def test_replay_passes_only_session_local_history_to_predictor():
    api = require_replay_api()
    frames = (observation(1, 1.0), observation(2, 2.0),
              observation(1, 0.5, 's2'))
    seen = []

    def predictor(current, history):
        seen.append((current.session_id, tuple(item.frame_id for item in history)))
        return target(current)

    entries = api.replay_frames(frames, predictor, history_size=2)
    assert seen == [('s1', (1,)), ('s1', (1, 2)), ('s2', (1,))]
    assert [entry.status for entry in entries] == ['valid', 'valid', 'valid']
    assert not hasattr(entries[0], 'transport')


def test_replay_marks_frame_or_session_mismatched_estimate_unknown():
    api = require_replay_api()
    current = observation(2, 2.0)
    wrong = target(observation(1, 1.0))
    entry = api.replay_frames((current,), lambda *_: wrong)[0]
    assert entry.status == 'unknown'
    assert entry.reason == 'estimate_frame_mismatch'


@pytest.mark.parametrize('prediction,reason', [
    (None, 'no_target'),
    ('not-an-estimate', 'invalid_prediction'),
])
def test_replay_records_missing_or_invalid_predictions_as_unknown(prediction, reason):
    api = require_replay_api()
    entry = api.replay_frames((observation(1, 1.0),), lambda *_: prediction)[0]
    assert entry.status == 'unknown'
    assert entry.reason == reason


def test_replay_contains_predictor_exception_without_emitting_commands():
    api = require_replay_api()

    def broken_predictor(*_):
        raise RuntimeError('synthetic model failure')

    entries = api.replay_frames((observation(1, 1.0),), broken_predictor)
    assert entries[0].status == 'unknown'
    assert entries[0].reason == 'predictor_error'
    assert not hasattr(api, 'ArmTransport')


def test_replay_rejects_nonmonotonic_frames_before_prediction():
    api = require_replay_api()
    calls = []
    frames = (observation(2, 2.0), observation(1, 3.0))
    with pytest.raises(ValueError, match='increase'):
        api.replay_frames(frames, lambda *_: calls.append(True))
    assert calls == []


def test_recording_loader_reads_rgb_frames_from_strict_jsonl_manifest(tmp_path):
    api = require_replay_api()
    image_dir = tmp_path / 'frames'
    image_dir.mkdir()
    bgr = np.zeros((240, 320, 3), dtype=np.uint8)
    bgr[0, 0] = (11, 22, 233)
    assert cv2.imwrite(str(image_dir / 'frame.png'), bgr)
    manifest = tmp_path / 'manifest.jsonl'
    manifest.write_text(json.dumps({
        'session_id': 'recorded-a', 'frame_id': 7, 'captured_at': 1.25,
        'image': 'frames/frame.png',
    }) + '\n', encoding='utf-8')

    (frame,) = tuple(api.load_recording_frames(manifest))
    assert frame.rgb[0, 0].tolist() == [233, 22, 11]
    assert (frame.session_id, frame.frame_id, frame.captured_at) == (
        'recorded-a', 7, 1.25)


def test_recording_loader_rejects_path_escape_and_extra_state_fields(tmp_path):
    api = require_replay_api()
    outside = tmp_path / 'outside.png'
    assert cv2.imwrite(str(outside), np.zeros((240, 320, 3), dtype=np.uint8))
    manifest = tmp_path / 'manifest.jsonl'
    row = {'session_id': 'recorded-a', 'frame_id': 1, 'captured_at': 1.0,
           'image': '../outside.png'}
    manifest.write_text(json.dumps(row) + '\n', encoding='utf-8')
    with pytest.raises(ValueError, match='recording root'):
        tuple(api.load_recording_frames(manifest))

    row['image'] = 'inside.png'
    row['joint_state'] = [0.0] * 5
    manifest.write_text(json.dumps(row) + '\n', encoding='utf-8')
    with pytest.raises(ValueError, match='exactly'):
        tuple(api.load_recording_frames(manifest))
