import importlib
import importlib.util

import numpy as np
import pytest


def load_api():
    if importlib.util.find_spec('visual_alignment.observations') is None:
        return None
    return importlib.import_module('visual_alignment.observations')


def frame(api, *, frame_id=1, captured_at=1.0, session_id='session-a', rgb=None):
    if rgb is None:
        rgb = np.zeros((240, 320, 3), dtype=np.uint8)
    return api.FrameObservation(rgb, frame_id, captured_at, session_id)


def test_frame_observation_copies_and_freezes_rgb():
    api = load_api()
    assert api is not None, 'session-scoped frame observation API has not been implemented'
    source = np.zeros((240, 320, 3), dtype=np.uint8)
    observation = frame(api, rgb=source)
    source[0, 0, 0] = 255
    assert observation.rgb.shape == (240, 320, 3)
    assert observation.rgb.dtype == np.uint8
    assert observation.rgb[0, 0, 0] == 0
    with pytest.raises(ValueError):
        observation.rgb[0, 0, 0] = 1


@pytest.mark.parametrize('rgb', [
    np.zeros((240, 320), dtype=np.uint8),
    np.zeros((240, 320, 4), dtype=np.uint8),
    np.zeros((120, 160, 3), dtype=np.uint8),
    np.zeros((240, 320, 3), dtype=np.float32),
])
def test_frame_observation_rejects_wrong_image_contract(rgb):
    api = load_api()
    assert api is not None, 'session-scoped frame observation API has not been implemented'
    with pytest.raises(ValueError):
        frame(api, rgb=rgb)


@pytest.mark.parametrize('frame_id,captured_at,session_id', [
    (True, 1.0, 'session-a'),
    (-1, 1.0, 'session-a'),
    (1, float('nan'), 'session-a'),
    (1, '1.0', 'session-a'),
    (1, 1.0, ''),
])
def test_frame_observation_rejects_invalid_identity(frame_id, captured_at, session_id):
    api = load_api()
    assert api is not None, 'session-scoped frame observation API has not been implemented'
    with pytest.raises(ValueError):
        frame(api, frame_id=frame_id, captured_at=captured_at, session_id=session_id)


def test_frame_window_is_bounded_and_monotonic():
    api = load_api()
    assert api is not None, 'session-scoped frame observation API has not been implemented'
    window = api.FrameWindow('session-a', max_frames=2)
    window.append(frame(api, frame_id=1, captured_at=1.0))
    window.append(frame(api, frame_id=2, captured_at=2.0))
    window.append(frame(api, frame_id=3, captured_at=3.0))
    assert [item.frame_id for item in window.snapshot()] == [2, 3]
    with pytest.raises(ValueError):
        window.append(frame(api, frame_id=3, captured_at=4.0))
    with pytest.raises(ValueError):
        window.append(frame(api, frame_id=4, captured_at=2.5))


def test_frame_window_rejects_cross_session_data_until_explicit_reset():
    api = load_api()
    assert api is not None, 'session-scoped frame observation API has not been implemented'
    window = api.FrameWindow('session-a', max_frames=3)
    original = frame(api, frame_id=1, captured_at=1.0)
    window.append(original)
    with pytest.raises(ValueError, match='session'):
        window.append(frame(api, frame_id=2, captured_at=2.0, session_id='session-b'))
    assert window.snapshot() == (original,)
    window.reset('session-b')
    assert window.snapshot() == ()
    window.append(frame(api, frame_id=1, captured_at=0.5, session_id='session-b'))
    assert [item.session_id for item in window.snapshot()] == ['session-b']


def require_target_api():
    api = load_api()
    assert api is not None and hasattr(api, 'TargetEstimate'), (
        'frame-bound target estimate type has not been implemented')
    return api


def test_target_estimate_is_bound_to_exact_frame_and_session():
    api = require_target_api()
    observation = frame(api, frame_id=8, captured_at=8.0)
    pose = api.PoseEstimate(True, 'ok', (0.01, 0.02, 0.4),
                            ((1, 0, 0), (0, 1, 0), (0, 0, 1)), 0.2, 8)
    target = api.TargetEstimate(
        'session-a', 8, tuple((float(i), float(i + 1)) for i in range(8)),
        (True,) * 8, (0.9,) * 8, 0.95, pose, True, 'ok')
    assert target.matches(observation)
    assert not target.matches(frame(api, frame_id=9, captured_at=9.0))
    assert not target.matches(frame(api, frame_id=8, captured_at=8.0,
                                    session_id='session-b'))


@pytest.mark.parametrize('visible_count', [0, 4, 5])
def test_valid_target_requires_sufficient_visible_corners(visible_count):
    api = require_target_api()
    pose = api.PoseEstimate(True, 'ok', (0.01, 0.02, 0.4),
                            ((1, 0, 0), (0, 1, 0), (0, 0, 1)), 0.2, 8)
    with pytest.raises(ValueError):
        api.TargetEstimate('session-a', 1, ((0.0, 0.0),) * 8,
                           tuple(i < visible_count for i in range(8)), (0.9,) * 8,
                           0.95, pose, True, 'ok')


def test_target_estimate_rejects_nonfinite_and_out_of_range_confidence():
    api = require_target_api()
    pose = api.PoseEstimate(False, 'insufficient_visible_points', visible_count=3)
    base = dict(session_id='session-a', frame_id=1, corners_xy=((0.0, 0.0),) * 8,
                visible=(True, True, True, False, False, False, False, False),
                corner_confidence=(0.9,) * 8, presence_confidence=0.5,
                pose=pose, valid=False, reason='unknown')
    with pytest.raises(ValueError):
        api.TargetEstimate(**{**base, 'corners_xy': ((float('nan'), 0.0),) * 8})
    with pytest.raises(ValueError):
        api.TargetEstimate(**{**base, 'presence_confidence': 1.1})
    with pytest.raises(ValueError):
        api.TargetEstimate(**{**base, 'corner_confidence': (0.9,) * 7 + (float('inf'),)})


def test_target_estimate_unknown_is_explicit_and_immutable():
    api = require_target_api()
    pose = api.PoseEstimate(False, 'pnp_failed', visible_count=6)
    target = api.TargetEstimate('session-a', 1, ((0.0, 0.0),) * 8,
                                (True,) * 6 + (False,) * 2, (0.9,) * 8,
                                0.3, pose, False, 'low_confidence')
    assert not target.valid
    assert target.reason == 'low_confidence'
    with pytest.raises((AttributeError, TypeError)):
        target.reason = 'ok'
