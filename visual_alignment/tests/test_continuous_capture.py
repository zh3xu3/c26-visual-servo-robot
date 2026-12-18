import importlib
import io
import json
import time
import hashlib

import pytest
from PIL import Image


def recorder(root, source=None):
    from visual_alignment.manual_capture_server import save_sample
    assert importlib.util.find_spec('visual_alignment.continuous_capture'), 'continuous recorder missing'
    module = importlib.import_module('visual_alignment.continuous_capture')
    stream = io.BytesIO()
    Image.new('RGB', (320, 240), 'blue').save(stream, format='JPEG')
    return module.SessionRecorder(root, source or (lambda: (stream.getvalue(), .02)),
                                  save_sample, lambda: {'motion_enabled': False, 'commands_us': None})


def wait_finished(r):
    deadline = time.monotonic() + 4
    while r.status()['active'] and time.monotonic() < deadline:
        time.sleep(.02)
    assert not r.status()['active']
    return r.status()


def test_bounded_capture_persists_session_and_hashed_frames(tmp_path):
    r = recorder(tmp_path)
    session = r.new_session('室内灯光，蓝块，独立采集A')
    r.start('蓝块-过渡', duration_s=.5, interval_s=.1)
    result = wait_finished(r)
    assert result['reason'] == 'duration_complete'
    assert result['saved_count'] >= 2
    clip = tmp_path / session['session_id'] / result['clip_id']
    rows = [json.loads(x) for x in (clip / 'manifest.jsonl').read_text(encoding='utf-8').splitlines()]
    for i, row in enumerate(rows):
        assert row['sha256'] == hashlib.sha256((clip / row['image']).read_bytes()).hexdigest()
        assert row['session_id'] == session['session_id']
        assert row['frame_index'] == i
        assert row['rotation_degrees'] == 180
        assert row['annotation_verified'] is False
    assert json.loads((clip / 'clip.json').read_text(encoding='utf-8'))['active'] is False


def test_stop_finishes_writing_before_return(tmp_path):
    r = recorder(tmp_path)
    r.new_session('session stop test')
    r.start('no-target', duration_s=5, interval_s=.1)
    time.sleep(.15)
    status = r.stop()
    assert not status['active']
    count = status['saved_count']
    time.sleep(.2)
    assert r.status()['saved_count'] == count
    assert status['reason'] == 'operator_stop'


def test_source_failure_preserves_prior_frames(tmp_path):
    stream = io.BytesIO()
    Image.new('RGB', (320, 240)).save(stream, format='JPEG')
    calls = []
    def source():
        calls.append(1)
        if len(calls) > 1:
            raise ValueError('camera disconnected')
        return stream.getvalue(), .1
    r = recorder(tmp_path, source)
    r.new_session('disconnect test')
    r.start('blue', duration_s=1, interval_s=.1)
    result = wait_finished(r)
    assert result['saved_count'] == 1
    assert result['reason'] == 'capture_error'
    assert 'disconnected' in result['error']


def test_stale_frames_are_not_saved(tmp_path):
    r = recorder(tmp_path, lambda: (b'invalid', 2))
    r.new_session('stale frame test')
    r.start('blue', duration_s=.5, interval_s=.1)
    result = wait_finished(r)
    assert result['saved_count'] == 0
    assert result['reason'] == 'capture_error'


def test_sessions_and_clips_cannot_overlap(tmp_path):
    r = recorder(tmp_path)
    with pytest.raises(ValueError, match='session'):
        r.start('blue')
    r.new_session('initial session')
    r.start('blue', duration_s=5)
    try:
        with pytest.raises(ValueError, match='active'):
            r.start('red')
        with pytest.raises(ValueError, match='active'):
            r.new_session('new session')
    finally:
        r.stop()


@pytest.mark.parametrize('kwargs', [{'duration_s':1000}, {'interval_s':0}, {'duration_s':float('nan')}])
def test_invalid_recording_limits(tmp_path, kwargs):
    r = recorder(tmp_path)
    r.new_session('limits test')
    with pytest.raises(ValueError):
        r.start('blue', **kwargs)
    assert not r.status()['active']
