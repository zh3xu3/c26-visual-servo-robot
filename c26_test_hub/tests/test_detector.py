"""Detector service: area resampling, frozen model and explicit readiness."""
import hashlib
import json
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from c26_test_hub import detector as detector_module
from c26_test_hub import detector_service as detector_service_module


class FakeFrozen:
    """Stands in for the frozen 320x240 detector; records what it receives."""

    def __init__(self, boxes=None):
        self.shapes = []
        self.dtypes = []
        self.boxes = boxes or []

    def infer(self, rgb):
        self.shapes.append(tuple(rgb.shape))
        self.dtypes.append(rgb.dtype)
        return {'accepted': [dict(b) for b in self.boxes], 'rejected': [],
                'latency_ms': 3.5, 'status': 'color_supported_candidates',
                'grasp_ready': None, 'pose_available': False, 'hardware_io': False}


class FakeSource:
    def __init__(self, jpeg, frame_id=10):
        self.jpeg = jpeg
        self.frame_id = frame_id
        self.calls = 0

    def grab(self):
        self.calls += 1
        return {'jpeg': self.jpeg, 'width': 640, 'height': 480,
                'rotation_degrees': 180, 'age_s': 0.05,
                'frame_id': self.frame_id, 'mode': 'H'}


def runtime_file(tmp_path, monkeypatch, runtime=None, model=b'weights'):
    model_path = tmp_path / 'model.onnx'
    model_path.write_bytes(model)
    digest = hashlib.sha256(model).hexdigest()
    payload = runtime or {
        'schema': 'c26-cube-onnx-cpu-v1', 'model': 'model.onnx',
        'model_sha256': digest, 'classes': ['red', 'blue'],
        'rotation_degrees': 180, 'motion_enabled': False,
        'confidence': 0.25, 'nms_iou': 0.7,
    }
    path = tmp_path / 'runtime.json'
    path.write_text(json.dumps(payload), encoding='utf-8')
    return path


def service(tmp_path, monkeypatch, frozen, source, runtime=None):
    path = runtime_file(tmp_path, monkeypatch, runtime=runtime)
    built = {}

    def factory(config):
        built['config'] = config
        return frozen

    svc = detector_module.DetectorService(
        runtime_path=path, source=source, detector_factory=factory,
        search640_runtime=tmp_path / 'runtime_search_640.json')
    return svc, built


def test_native_640_is_area_resampled_to_320_before_the_frozen_model(
        tmp_path, monkeypatch, jpeg_bytes):
    frozen = FakeFrozen([{'color': 'red', 'box_xywh': [10, 20, 30, 40], 'confidence': 0.9}])
    svc, built = service(tmp_path, monkeypatch, frozen, FakeSource(jpeg_bytes()))
    result = svc.detect()
    assert frozen.shapes == [(240, 320, 3)]
    assert frozen.dtypes == [np.uint8]
    assert result['source_resolution'] == [640, 480]
    assert result['canonical_resolution'] == [320, 240]
    assert result['resampling'] == 'area'
    assert result['frame_id'] == 10
    assert result['detections'][0]['color'] == 'red'
    assert result['detections'][0]['confidence'] == pytest.approx(0.9)
    assert result['latency_ms'] >= 0
    assert built['config']['model_sha256'] == hashlib.sha256(b'weights').hexdigest()


def test_resampling_matches_opencv_inter_area(monkeypatch):
    import cv2
    rng = np.random.default_rng(7)
    frame = rng.integers(0, 256, size=(480, 640, 3), dtype=np.uint8)
    expected = cv2.resize(frame, (320, 240), interpolation=cv2.INTER_AREA)
    actual = detector_module.area_to_canonical(frame)
    assert actual.shape == (240, 320, 3)
    assert np.array_equal(actual, expected)


def test_non_640_frame_is_refused(tmp_path, monkeypatch, jpeg_bytes):
    frozen = FakeFrozen()
    svc, _ = service(tmp_path, monkeypatch, frozen, FakeSource(jpeg_bytes(320, 240)))
    with pytest.raises(ValueError):
        svc.detect()


def test_missing_model_is_reported_as_not_ready(tmp_path, monkeypatch):
    frozen = FakeFrozen()
    path = runtime_file(tmp_path, monkeypatch)
    (tmp_path / 'model.onnx').unlink()
    svc = detector_module.DetectorService(
        runtime_path=path, source=FakeSource(b''),
        detector_factory=lambda config: frozen,
        search640_runtime=tmp_path / 'runtime_search_640.json')
    status = svc.status()
    assert status['ready'] is False
    assert status['reason'] == 'missing_model'
    with pytest.raises(detector_module.NotReady):
        svc.detect()


def test_tampered_model_hash_is_not_ready(tmp_path, monkeypatch):
    frozen = FakeFrozen()
    path = runtime_file(tmp_path, monkeypatch)
    (tmp_path / 'model.onnx').write_bytes(b'tampered')
    svc = detector_module.DetectorService(
        runtime_path=path, source=FakeSource(b''),
        detector_factory=lambda config: frozen,
        search640_runtime=tmp_path / 'runtime_search_640.json')
    assert svc.status()['reason'] == 'model_hash_mismatch'


def test_640_option_is_waiting_when_its_artifacts_are_absent(
        tmp_path, monkeypatch, jpeg_bytes):
    frozen = FakeFrozen()
    svc, _ = service(tmp_path, monkeypatch, frozen, FakeSource(jpeg_bytes()))
    options = svc.status()['options']
    assert options['frozen320']['ready'] is True
    assert options['search640']['ready'] is False
    assert options['search640']['reason'] == 'missing_runtime_search_640'
    assert options['search640']['detail'] == \
        'runtime_search_640.json / model_search_640.onnx 尚未部署'


def test_status_reports_the_model_hash_and_thread_contract(
        tmp_path, monkeypatch, jpeg_bytes):
    frozen = FakeFrozen()
    svc, _ = service(tmp_path, monkeypatch, frozen, FakeSource(jpeg_bytes()))
    status = svc.status()
    assert status['model_sha256'] == hashlib.sha256(b'weights').hexdigest()
    assert status['threads'] == 2
    assert status['input_resolution'] == [640, 480]
    assert status['canonical_resolution'] == [320, 240]
    assert status['motion_enabled'] is False


def test_detector_result_never_claims_motion_or_hardware(tmp_path, monkeypatch, jpeg_bytes):
    frozen = FakeFrozen()
    svc, _ = service(tmp_path, monkeypatch, frozen, FakeSource(jpeg_bytes()))
    result = svc.detect()
    assert result['motion_enabled'] is False
    assert result['hardware_io'] is False


def test_search640_runs_on_native_640x480_when_deployed(tmp_path, monkeypatch, jpeg_bytes):
    frozen = FakeFrozen()
    search_det = FakeFrozen([{
        'color': 'blue',
        'box_xywh': [50.0, 60.0, 20.0, 20.0],
        'raw_box_xywh': [100.0, 120.0, 40.0, 40.0],
        'confidence': 0.88,
    }])
    path = runtime_file(tmp_path, monkeypatch)
    s_model = tmp_path / 'model_search_640.onnx'
    s_model.write_bytes(b'search640-weights')
    s_sha = hashlib.sha256(b'search640-weights').hexdigest()
    s_rt = tmp_path / 'runtime_search_640.json'
    s_rt.write_text(json.dumps({
        'schema': 'c26-cube-onnx-search640-v1',
        'model': 'model_search_640.onnx',
        'model_sha256': s_sha,
        'classes': ['red', 'blue'],
        'rotation_degrees': 180,
        'motion_enabled': False,
        'confidence': 0.25,
        'nms_iou': 0.7,
    }), encoding='utf-8')
    svc = detector_module.DetectorService(
        runtime_path=path,
        source=FakeSource(jpeg_bytes(), frame_id=42),
        detector_factory=lambda config: frozen,
        search640_runtime=s_rt,
        search640_factory=lambda runtime_path: search_det,
    )
    status = svc.status()
    assert status['options']['search640']['ready'] is True
    result = svc.detect(model='search640')
    assert search_det.shapes == [(480, 640, 3)]
    assert frozen.shapes == []
    assert result['model'] == 'search640'
    assert result['resampling'] == 'native_640'
    assert result['model_sha256'] == s_sha
    assert result['detections'][0]['raw_box_xywh'] == [100.0, 120.0, 40.0, 40.0]
    assert result['frame_age_s'] == pytest.approx(0.05)
    assert result['frame_repeated'] is False
    assert result['motion_enabled'] is False
    assert result['hardware_io'] is False
    # Calling again with identical frame_id explicitly flags frame_repeated=True.
    again = svc.detect(model='search640')
    assert again['frame_repeated'] is True


def test_grasp320_runs_on_area_resampled_320x240_when_deployed(tmp_path, monkeypatch, jpeg_bytes):
    frozen = FakeFrozen()
    grasp_det = FakeFrozen([{'color': 'red', 'box_xywh': [40.0, 50.0, 25.0, 25.0], 'confidence': 0.93}])
    path = runtime_file(tmp_path, monkeypatch)
    g_model = tmp_path / 'model_grasp_320.onnx'
    g_model.write_bytes(b'grasp320-weights')
    g_sha = hashlib.sha256(b'grasp320-weights').hexdigest()
    g_rt = tmp_path / 'runtime_grasp_320.json'
    g_rt.write_text(json.dumps({
        'schema': 'c26-cube-onnx-cpu-v1',
        'model': 'model_grasp_320.onnx',
        'model_sha256': g_sha,
        'classes': ['red', 'blue'],
        'rotation_degrees': 180,
        'motion_enabled': False,
        'confidence': 0.25,
        'nms_iou': 0.7,
    }), encoding='utf-8')
    svc = detector_module.DetectorService(
        runtime_path=path,
        source=FakeSource(jpeg_bytes(), frame_id=77),
        detector_factory=lambda config: frozen,
        grasp320_runtime=g_rt,
        grasp320_factory=lambda runtime_path: grasp_det,
    )
    assert svc.status()['options']['grasp320']['ready'] is True
    res = svc.detect(model='grasp320')
    assert grasp_det.shapes == [(240, 320, 3)]
    assert res['model'] == 'grasp320'
    assert res['resampling'] == 'area'
    assert res['model_sha256'] == g_sha
    assert res['motion_enabled'] is False


class RewindingSource(FakeSource):
    """Simulates the 8092 OpenMV bridge restarting and rewinding frame_id."""

    def __init__(self, jpeg, frame_id=10, *, rewinds=1, message='camera frame identity rewound',
                 track_identity=True):
        super().__init__(jpeg, frame_id=frame_id)
        self.rewinds = int(rewinds)
        self.message = message
        if track_identity:
            self._last_frame_id = int(frame_id) + 5
        self.grab_calls = 0

    def grab(self):
        self.grab_calls += 1
        if self.rewinds > 0:
            self.rewinds -= 1
            raise ValueError(self.message)
        self._last_frame_id = int(self.frame_id)
        return super().grab()


def test_detector_self_heals_once_when_camera_frame_identity_rewinds(
        tmp_path, monkeypatch, jpeg_bytes):
    frozen = FakeFrozen([{'color': 'red', 'box_xywh': [10, 20, 30, 40], 'confidence': 0.9}])
    source = RewindingSource(jpeg_bytes(), frame_id=3, rewinds=1)
    svc, _ = service(tmp_path, monkeypatch, frozen, source)

    result = svc.detect()
    assert result['detections'][0]['color'] == 'red'
    assert result['frame_id'] == 3
    assert result['bridge_restarted'] is True
    assert svc.bridge_restarts == 1
    assert svc.status()['bridge_restarts'] == 1
    # Tracker was reset to None, then cleanly advanced to the new post-restart frame id.
    assert source._last_frame_id == 3
    assert source.grab_calls == 2
    assert frozen.shapes == [(240, 320, 3)]

    # A subsequent healthy frame does not claim another restart.
    source.frame_id = 4
    again = svc.detect()
    assert again['frame_id'] == 4
    assert again['bridge_restarted'] is False
    assert again['frame_repeated'] is False
    assert svc.bridge_restarts == 1
    assert source.grab_calls == 3


def test_detector_retries_only_once_and_propagates_second_rewind(
        tmp_path, monkeypatch, jpeg_bytes):
    frozen = FakeFrozen()
    source = RewindingSource(jpeg_bytes(), frame_id=7, rewinds=2)
    svc, _ = service(tmp_path, monkeypatch, frozen, source)
    with pytest.raises(ValueError, match='camera frame identity rewound'):
        svc.detect()
    assert source.grab_calls == 2
    assert svc.bridge_restarts == 1
    assert source._last_frame_id is None
    assert frozen.shapes == []


def test_detector_does_not_retry_unrelated_value_errors(
        tmp_path, monkeypatch, jpeg_bytes):
    frozen = FakeFrozen()
    source = RewindingSource(jpeg_bytes(), frame_id=9, rewinds=1,
                             message='camera frame is stale or of unknown age')
    svc, _ = service(tmp_path, monkeypatch, frozen, source)
    with pytest.raises(ValueError, match='stale'):
        svc.detect()
    assert source.grab_calls == 1
    assert svc.bridge_restarts == 0
    assert source._last_frame_id == 14


def test_detector_reports_restart_for_grasp320_branch_and_preserves_frame_repeat_flag(
        tmp_path, monkeypatch, jpeg_bytes):
    frozen = FakeFrozen()
    grasp_det = FakeFrozen([{'color': 'blue', 'box_xywh': [40, 50, 25, 25], 'confidence': 0.9}])
    path = runtime_file(tmp_path, monkeypatch)
    g_model = tmp_path / 'model_grasp_320.onnx'
    g_model.write_bytes(b'grasp320-weights')
    g_sha = hashlib.sha256(b'grasp320-weights').hexdigest()
    g_rt = tmp_path / 'runtime_grasp_320.json'
    g_rt.write_text(json.dumps({
        'schema': 'c26-cube-onnx-cpu-v1',
        'model': 'model_grasp_320.onnx',
        'model_sha256': g_sha,
        'classes': ['red', 'blue'],
        'rotation_degrees': 180,
        'motion_enabled': False,
        'confidence': 0.25,
        'nms_iou': 0.7,
    }), encoding='utf-8')
    source = RewindingSource(jpeg_bytes(), frame_id=11, rewinds=1)
    svc = detector_module.DetectorService(
        runtime_path=path, source=source, detector_factory=lambda config: frozen,
        grasp320_runtime=g_rt, grasp320_factory=lambda runtime_path: grasp_det,
    )
    res = svc.detect(model='grasp320')
    assert res['model'] == 'grasp320'
    assert res['bridge_restarted'] is True
    assert res['frame_id'] == 11
    # First frame of the new bridge stream is never mislabelled as a repeat.
    assert res['frame_repeated'] is False
    assert res['detections'][0]['color'] == 'blue'
    assert source.grab_calls == 2


def test_detector_retries_rewind_even_when_source_has_no_tracker_attribute(
        tmp_path, monkeypatch, jpeg_bytes):
    frozen = FakeFrozen()
    source = RewindingSource(jpeg_bytes(), frame_id=5, rewinds=1, track_identity=False)
    svc, _ = service(tmp_path, monkeypatch, frozen, source)
    result = svc.detect()
    assert result['frame_id'] == 5
    assert result['bridge_restarted'] is True
    assert source.grab_calls == 2
    assert svc.bridge_restarts == 1


# ---------------------------------------------------------------------------
# Async background frame prefetch (thread-safe, strict freshness, rewind-safe)
# ---------------------------------------------------------------------------
class _PrefetchFakeClock:
    def __init__(self, start=0.0):
        self.now = float(start)

    def __call__(self):
        return self.now


class SequenceFrameSource:
    """Thread-safe source returning incrementing frame identities."""

    def __init__(self, jpeg, *, start_id=1, age_s=0.05, repeat_ids=None,
                 fixed_id=None):
        self.jpeg = jpeg
        self.age_s = float(age_s)
        self._next_id = int(start_id)
        self._repeat_plan = list(repeat_ids or [])
        self._fixed_id = fixed_id
        self.calls = 0
        self.lock = threading.Lock()
        self._changed = threading.Condition(self.lock)
        self.on_grab = None

    def grab(self):
        with self.lock:
            self.calls += 1
            if self._fixed_id is not None:
                fid = self._fixed_id
            elif self._repeat_plan:
                fid = self._repeat_plan.pop(0)
            else:
                fid = self._next_id
                self._next_id += 1
            frame = {
                'jpeg': self.jpeg, 'width': 640, 'height': 480,
                'rotation_degrees': 180, 'age_s': self.age_s,
                'frame_id': fid, 'mode': 'H',
            }
            callback = self.on_grab
            self._changed.notify_all()
        if callback is not None:
            callback()
        return frame

    def wait_for_calls(self, count, timeout=2.0):
        with self.lock:
            return self._changed.wait_for(
                lambda: self.calls >= count, timeout=timeout)


def _wait_until_buffered(prefetch, timeout=2.0):
    with prefetch._cond:
        return prefetch._cond.wait_for(
            lambda: prefetch._buffer is not None, timeout=timeout)


def test_prefetching_source_prefetches_next_frame_while_inference_runs(
        tmp_path, jpeg_bytes):
    jpeg = jpeg_bytes()
    source = SequenceFrameSource(jpeg, age_s=0.05)
    prefetched = {'ready': False}

    class ProbeFrozen(FakeFrozen):
        def infer(self, rgb):
            prefetched['ready'] = source.wait_for_calls(2, timeout=1.5)
            return super().infer(rgb)

    frozen = ProbeFrozen()
    path = runtime_file(tmp_path, None)
    svc = detector_module.DetectorService(
        runtime_path=path, source=source,
        detector_factory=lambda config: frozen,
        prefetch=True, prefetch_wait_timeout_s=1.0,
    )
    try:
        first = svc.detect()
        assert first['frame_id'] == 1
        assert first['frame_repeated'] is False
        assert prefetched['ready'] is True, 'next frame was not prefetched during inference'
        assert isinstance(svc.source, detector_module.PrefetchingFrameSource)
        worker = svc.source._thread
        assert worker is not None and worker.is_alive()
        second = svc.detect()
        assert second['frame_id'] == 2
        assert second['frame_repeated'] is False
        assert frozen.shapes == [(240, 320, 3), (240, 320, 3)]
    finally:
        svc.close()
    assert not worker.is_alive()
    assert svc.source._thread is None or not svc.source._thread.is_alive()
    with pytest.raises(RuntimeError, match='closed'):
        svc.source.grab()


def test_prefetching_source_never_serves_repeated_or_stale_frames(jpeg_bytes):
    jpeg = jpeg_bytes()
    # Repeated identities are skipped until a fresh frame id arrives.
    source = SequenceFrameSource(
        jpeg, start_id=11, age_s=0.05, repeat_ids=[10, 10, 10])
    prefetch = detector_module.PrefetchingFrameSource(
        source, wait_timeout_s=1.0)
    try:
        first = prefetch.grab()
        assert first['frame_id'] == 10
        second = prefetch.grab()
        assert second['frame_id'] == 11
    finally:
        prefetch.close()

    # A source that only ever repeats one identity times out instead of returning a repeat.
    stuck = SequenceFrameSource(jpeg, age_s=0.05, fixed_id=7)
    prefetch = detector_module.PrefetchingFrameSource(
        stuck, wait_timeout_s=0.15)
    try:
        assert prefetch.grab()['frame_id'] == 7
        with pytest.raises(ValueError, match='no fresh frame'):
            prefetch.grab()
    finally:
        prefetch.close()

    # Frames whose age exceeds the freshness gate are never served.
    stale = SequenceFrameSource(jpeg, age_s=0.9)
    prefetch = detector_module.PrefetchingFrameSource(
        stale, max_age_s=0.75, wait_timeout_s=0.15)
    try:
        with pytest.raises(ValueError, match='stale'):
            prefetch.grab()
    finally:
        prefetch.close()

    # A frame buffered while inference runs becomes stale in the buffer and is discarded.
    clock = _PrefetchFakeClock(0.0)
    source = SequenceFrameSource(jpeg, age_s=0.05)
    prefetch = detector_module.PrefetchingFrameSource(
        source, clock=clock, max_age_s=0.75, wait_timeout_s=1.0)
    try:
        first = prefetch.grab()
        assert first['frame_id'] == 1
        assert _wait_until_buffered(prefetch) is True
        clock.now = 2.0  # buffered frame is now ~2.05 s old -> stale
        fresh = prefetch.grab()
        assert fresh['frame_id'] >= 3  # frame 2 was discarded as stale
        assert fresh['age_s'] == pytest.approx(0.05, abs=0.02)
    finally:
        prefetch.close()


def test_prefetching_source_rejects_rewind_and_proxies_identity_reset(jpeg_bytes):
    source = SequenceFrameSource(jpeg_bytes(), start_id=10)
    source._last_frame_id = 10
    prefetch = detector_module.PrefetchingFrameSource(
        source, wait_timeout_s=1.0)
    try:
        assert prefetch.grab()['frame_id'] == 10
        assert prefetch._last_frame_id == 10
        source._next_id = 3  # bridge restart rewinds frame identity
        with pytest.raises(ValueError, match='camera frame identity rewound'):
            prefetch.grab()
        prefetch.reset_frame_identity()
        assert source._last_frame_id is None
        source._next_id = 4
        recovered = prefetch.grab()
        assert recovered['frame_id'] == 4
    finally:
        prefetch.close()


def test_detector_prefetch_keeps_camera_bridge_rewind_recovery(
        tmp_path, monkeypatch, jpeg_bytes):
    frozen = FakeFrozen([{'color': 'red', 'box_xywh': [10, 20, 30, 40], 'confidence': 0.9}])
    source = RewindingSource(jpeg_bytes(), frame_id=3, rewinds=1)
    path = runtime_file(tmp_path, monkeypatch)
    svc = detector_module.DetectorService(
        runtime_path=path, source=source,
        detector_factory=lambda config: frozen,
        search640_runtime=tmp_path / 'runtime_search_640.json',
        prefetch=True, prefetch_wait_timeout_s=1.0,
    )
    try:
        result = svc.detect()
        assert result['frame_id'] == 3
        assert result['bridge_restarted'] is True
        assert result['frame_repeated'] is False
        assert result['detections'][0]['color'] == 'red'
        assert svc.bridge_restarts == 1
        assert source._last_frame_id == 3
        assert frozen.shapes == [(240, 320, 3)]
        source.frame_id = 4
        again = svc.detect()
        assert again['frame_id'] == 4
        assert again['bridge_restarted'] is False
        assert again['frame_repeated'] is False
        assert svc.bridge_restarts == 1
    finally:
        svc.close()


def test_detector_prefetch_is_thread_safe_for_concurrent_grabs(jpeg_bytes):
    source = SequenceFrameSource(jpeg_bytes(), start_id=1, age_s=0.05)
    prefetch = detector_module.PrefetchingFrameSource(
        source, clock=time.monotonic, wait_timeout_s=2.0)
    results = []
    errors = []
    barrier = threading.Barrier(2)

    def worker():
        try:
            barrier.wait(timeout=2.0)
            results.append(prefetch.grab())
            results.append(prefetch.grab())
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(2)]
    try:
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=5.0)
        assert not errors, errors
        assert len(results) == 4
        ids = [frame['frame_id'] for frame in results]
        assert len(set(ids)) == 4
        assert max(ids) == 4
    finally:
        prefetch.close()


def test_detector_constructor_defaults_to_no_prefetch_and_build_enables_it(
        tmp_path, jpeg_bytes):
    frozen = FakeFrozen()
    source = FakeSource(jpeg_bytes(), frame_id=10)
    path = runtime_file(tmp_path, None)
    svc = detector_module.DetectorService(
        runtime_path=path, source=source,
        detector_factory=lambda config: frozen,
        search640_runtime=tmp_path / 'runtime_search_640.json',
    )
    assert svc.prefetch is False
    assert svc.source is source
    assert not isinstance(svc.source, detector_module.PrefetchingFrameSource)

    built = detector_service_module.build(
        runtime=path, source=FakeSource(jpeg_bytes(), frame_id=10),
        prefetch=True)
    built_default = detector_service_module.build(
        runtime=path, source=FakeSource(jpeg_bytes(), frame_id=10))
    try:
        assert built.prefetch is True
        assert isinstance(built.source, detector_module.PrefetchingFrameSource)
        assert built_default.prefetch is True
        assert isinstance(built_default.source, detector_module.PrefetchingFrameSource)
        built_off = detector_service_module.build(
            runtime=path, source=source, prefetch=False)
        assert built_off.prefetch is False
        assert isinstance(built_off.source, FakeSource)
    finally:
        built.close()
        built_default.close()
