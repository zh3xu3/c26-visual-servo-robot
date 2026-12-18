"""Detector panel: area-resample native VGA, then run the frozen 320 model.

The frozen detector was qualified at 320x240, so the only accepted reduction is
``cv2.INTER_AREA`` over a real 640x480 frame. The 640 search model is a separate
option and stays explicitly *waiting* until both its ONNX file and its runtime
JSON are deployed and hash-verified.
"""
import hashlib
import json
import logging
import math
import threading
import time
from pathlib import Path

import cv2
import numpy as np

CANON_W, CANON_H = 320, 240
SOURCE_W, SOURCE_H = 640, 480
THREADS = 2
SEARCH640_DETAIL = 'runtime_search_640.json / model_search_640.onnx 尚未部署'
REWOUND_ERROR_FRAGMENT = 'camera frame identity rewound'
logger = logging.getLogger(__name__)


class NotReady(RuntimeError):
    """The model bundle is not usable; the reason is carried in ``reason``."""

    def __init__(self, reason, detail):
        super().__init__(f'{reason}: {detail}')
        self.reason = reason
        self.detail = detail


def area_to_canonical(rgb):
    """Native 640x480 RGB -> 320x240 RGB through the navigation INTER_AREA path."""
    if not isinstance(rgb, np.ndarray) or rgb.shape != (SOURCE_H, SOURCE_W, 3) \
            or rgb.dtype != np.uint8:
        raise ValueError('expected native 640x480 uint8 RGB image')
    return cv2.resize(rgb, (CANON_W, CANON_H), interpolation=cv2.INTER_AREA)


def _decode_vga(jpeg):
    if not isinstance(jpeg, (bytes, bytearray)):
        raise ValueError('JPEG bytes required')
    bgr = cv2.imdecode(np.frombuffer(bytes(jpeg), np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError('undecodable JPEG')
    if bgr.shape != (SOURCE_H, SOURCE_W, 3):
        raise ValueError(
            f'expected native 640x480 JPEG, got {bgr.shape[1]}x{bgr.shape[0]}')
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


class PrefetchingFrameSource:
    """Thread-safe single-slot prefetcher around a fresh-frame camera source.

    The worker keeps at most one frame ahead: as soon as a consumer takes a
    fresh frame, the worker grabs the next one in the background while ONNX
    inference runs. Every delivered frame is strictly validated:

      * repeated frame identities are discarded, never returned;
      * a lower frame identity surfaces the exact camera-bridge rewind
        ``ValueError`` so ``DetectorService`` can reset identity and retry;
      * effective age (reported age + buffer dwell time) must stay within
        ``max_age_s`` so buffered stale frames are never served.

    ``close()`` stops and joins the worker cleanly; ``grab()`` afterwards raises
    ``RuntimeError``.
    """

    def __init__(self, source, *, clock=time.monotonic, max_age_s=0.75,
                 wait_timeout_s=2.0):
        if source is None or not callable(getattr(source, 'grab', None)):
            raise ValueError('source with callable grab() is required')
        if not callable(clock):
            raise ValueError('clock must be callable')
        for name, value in (('max_age_s', max_age_s), ('wait_timeout_s', wait_timeout_s)):
            if type(value) not in (int, float) or not math.isfinite(float(value)) \
                    or float(value) <= 0.0:
                raise ValueError(f'{name} must be a positive finite number')
        self.source = source
        self._clock = clock
        self.max_age_s = float(max_age_s)
        self.wait_timeout_s = float(wait_timeout_s)
        self._cond = threading.Condition()
        self._grab_lock = threading.Lock()
        self._stop = False
        self._demand = False
        self._in_flight = False
        self._buffer = None
        self._error = None
        self._last_delivered_id = None
        self._last_delivered_jpeg = None
        self._thread = None
        self._start_worker()

    def _start_worker(self):
        with self._cond:
            if self._stop:
                return
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(
                    target=self._run, name='c26-frame-prefetch', daemon=True)
                self._thread.start()

    def start(self):
        self._start_worker()
        return self

    def _run(self):
        while True:
            with self._cond:
                while not self._stop and not self._demand:
                    self._cond.wait()
                if self._stop:
                    return
                self._demand = False
                self._in_flight = True
            frame = None
            err = None
            try:
                frame = self.source.grab()
            except Exception as exc:  # noqa: BLE001 - surfaced to the consumer
                err = exc
            fetched_at = self._clock()
            with self._cond:
                self._in_flight = False
                if self._stop:
                    self._cond.notify_all()
                    return
                if err is not None:
                    self._error = err
                else:
                    self._buffer = (frame, fetched_at)
                self._cond.notify_all()

    def _validate_frame(self, frame, fetched_at, now):
        if not isinstance(frame, dict):
            return False, 'invalid', None
        age_raw = frame.get('age_s', 0.0)
        if type(age_raw) not in (int, float) or not math.isfinite(float(age_raw)) \
                or float(age_raw) < 0.0:
            return False, 'stale', None
        try:
            dwell = max(0.0, float(now) - float(fetched_at))
        except (TypeError, ValueError):
            dwell = 0.0
        effective_age = float(age_raw) + dwell
        if not math.isfinite(effective_age) or effective_age > self.max_age_s:
            return False, 'stale', None
        frame_id = frame.get('frame_id')
        if frame_id is not None:
            last_id = self._last_delivered_id
            if last_id is not None:
                try:
                    if frame_id == last_id:
                        return False, 'repeated', None
                    if frame_id < last_id:
                        return False, 'rewind', None
                except TypeError:
                    if frame_id == last_id:
                        return False, 'repeated', None
        else:
            jpeg = frame.get('jpeg')
            if (self._last_delivered_jpeg is not None
                    and isinstance(jpeg, (bytes, bytearray))
                    and bytes(jpeg) == self._last_delivered_jpeg):
                return False, 'repeated', None
        out = dict(frame)
        out['age_s'] = effective_age
        return True, None, out

    def grab(self):
        self._start_worker()
        with self._grab_lock:
            deadline = time.monotonic() + self.wait_timeout_s
            last_reason = None
            with self._cond:
                while True:
                    if self._stop:
                        raise RuntimeError('prefetching frame source is closed')
                    if self._error is not None:
                        err = self._error
                        self._error = None
                        raise err
                    if self._buffer is not None:
                        frame, fetched_at = self._buffer
                        self._buffer = None
                        now = self._clock()
                        ok, reason, out_frame = self._validate_frame(
                            frame, fetched_at, now)
                        if ok:
                            fid = out_frame.get('frame_id')
                            self._last_delivered_id = fid
                            if fid is None:
                                jpeg = out_frame.get('jpeg')
                                self._last_delivered_jpeg = (
                                    bytes(jpeg)
                                    if isinstance(jpeg, (bytes, bytearray)) else None)
                            else:
                                self._last_delivered_jpeg = None
                            # Start prefetching the next fresh frame immediately.
                            self._demand = True
                            self._cond.notify_all()
                            return out_frame
                        last_reason = reason
                        if reason == 'rewind':
                            raise ValueError('camera frame identity rewound')
                        # Brief backoff avoids hot-spinning on a source that
                        # keeps returning the same repeated/stale frame.
                        self._cond.wait(timeout=0.005)
                    if (not self._in_flight and not self._demand
                            and self._buffer is None and self._error is None):
                        self._demand = True
                        self._cond.notify_all()
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        if last_reason == 'stale':
                            raise ValueError('camera frame is stale or of unknown age')
                        if last_reason == 'repeated':
                            raise ValueError(
                                f'no fresh frame within {self.wait_timeout_s:.3f}s '
                                '(repeated frame identity)')
                        raise ValueError(
                            f'no fresh frame within {self.wait_timeout_s:.3f}s')
                    self._cond.wait(timeout=min(max(remaining, 0.001), 0.05))

    def reset_frame_identity(self):
        reset_hook = getattr(self.source, 'reset_frame_identity', None)
        if callable(reset_hook):
            reset_hook()
        if hasattr(self.source, '_last_frame_id'):
            setattr(self.source, '_last_frame_id', None)
        with self._cond:
            self._last_delivered_id = None
            self._last_delivered_jpeg = None
            self._buffer = None
            self._error = None
            self._cond.notify_all()

    @property
    def _last_frame_id(self):
        return getattr(self.source, '_last_frame_id', None)

    @_last_frame_id.setter
    def _last_frame_id(self, value):
        if value is None:
            with self._cond:
                self._last_delivered_id = None
                self._last_delivered_jpeg = None
                self._buffer = None
                self._error = None
        if hasattr(self.source, '_last_frame_id'):
            setattr(self.source, '_last_frame_id', value)

    def close(self):
        with self._cond:
            self._stop = True
            self._demand = True
            self._buffer = None
            self._error = None
            self._cond.notify_all()
            thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def __getattr__(self, name):
        return getattr(self.source, name)


class DetectorService:
    """The frozen 320 detector over the deployed VGA stream, observation only."""

    def __init__(self, *, runtime_path, source, detector_factory,
                 search640_runtime=None, search640_factory=None,
                 grasp320_runtime=None, grasp320_factory=None,
                 clock=time.perf_counter, prefetch=False,
                 prefetch_max_age_s=0.75, prefetch_wait_timeout_s=2.0):
        self.runtime_path = Path(runtime_path)
        if type(prefetch) is not bool:
            raise ValueError('prefetch must be a boolean')
        self.prefetch = bool(prefetch)
        self._prefetch_source = None
        if self.prefetch:
            self._prefetch_source = PrefetchingFrameSource(
                source, clock=clock, max_age_s=prefetch_max_age_s,
                wait_timeout_s=prefetch_wait_timeout_s)
            self.source = self._prefetch_source
        else:
            self.source = source
        self._factory = detector_factory
        self.search640_runtime = (Path(search640_runtime)
                                  if search640_runtime else None)
        self._search640_factory = search640_factory
        self.grasp320_runtime = (Path(grasp320_runtime)
                                 if grasp320_runtime else None)
        self._grasp320_factory = grasp320_factory
        self.clock = clock
        self._lock = threading.Lock()
        self._detector = None
        self._config = None
        self._search640 = None
        self._search640_sha = None
        self._grasp320 = None
        self._grasp320_sha = None
        self._last_frame_id_by_model = {}
        self.bridge_restarts = 0
        self.last_bridge_restart_at = None

    # --- readiness ----------------------------------------------------
    def _load_config(self):
        try:
            payload = json.loads(self.runtime_path.read_text(encoding='utf-8'))
        except FileNotFoundError:
            raise NotReady('missing_runtime', str(self.runtime_path)) from None
        except (OSError, json.JSONDecodeError) as exc:
            raise NotReady('bad_runtime', str(exc)) from None
        if not isinstance(payload, dict) or payload.get('schema') != 'c26-cube-onnx-cpu-v1':
            raise NotReady('bad_runtime', 'schema must be c26-cube-onnx-cpu-v1')
        if payload.get('motion_enabled') is not False:
            raise NotReady('bad_runtime', 'runtime must declare motion_enabled=false')
        model = (self.runtime_path.parent / payload.get('model', '')).resolve()
        if not model.is_relative_to(self.runtime_path.parent.resolve()):
            raise NotReady('bad_runtime', 'model path escapes the runtime directory')
        if not model.is_file():
            raise NotReady('missing_model', str(model))
        digest = hashlib.sha256(model.read_bytes()).hexdigest()
        if digest != payload.get('model_sha256'):
            raise NotReady('model_hash_mismatch',
                           f'{model.name} sha256 does not match runtime.json')
        return payload, model

    def _build(self):
        if self._detector is not None:
            return self._detector
        payload, model = self._load_config()
        detector = self._factory(dict(payload, model_path=str(model)))
        self._config = dict(payload, model_path=str(model), model_sha256=payload['model_sha256'])
        self._detector = detector
        return detector

    def status(self):
        options = {}
        reason = detail = None
        model_sha = None
        try:
            payload, model = self._load_config()
            self._build()
            options['frozen320'] = {
                'ready': True, 'detail': '冻结 320x240 检测器已就绪',
                'model': model.name, 'model_sha256': payload['model_sha256'],
                'input': [SOURCE_W, SOURCE_H], 'canonical': [CANON_W, CANON_H],
                'resampling': 'area', 'confidence': payload.get('confidence'),
                'nms_iou': payload.get('nms_iou')}
            model_sha = payload['model_sha256']
        except NotReady as exc:
            reason, detail = exc.reason, exc.detail
            options['frozen320'] = {'ready': False, 'reason': exc.reason,
                                    'detail': exc.detail}
        search_ready, search_reason = self._search640_state()
        options['search640'] = {
            'ready': search_ready,
            'reason': None if search_ready else search_reason,
            'detail': None if search_ready else SEARCH640_DETAIL,
            'model': 'model_search_640.onnx',
            'runtime': 'runtime_search_640.json',
        }
        grasp_ready, grasp_reason = self._grasp320_state()
        options['grasp320'] = {
            'ready': grasp_ready,
            'reason': None if grasp_ready else grasp_reason,
            'detail': '新 320x240 快推模型已就绪' if grasp_ready else 'runtime_grasp_320.json / model_grasp_320.onnx 尚未部署',
            'model': 'model_grasp_320.onnx',
            'runtime': 'runtime_grasp_320.json',
        }
        return {
            'module': 'detector',
            'ready': reason is None,
            'reason': reason,
            'detail': detail,
            'options': options,
            'model_sha256': model_sha,
            'threads': THREADS,
            'input_resolution': [SOURCE_W, SOURCE_H],
            'canonical_resolution': [CANON_W, CANON_H],
            'resampling': 'area',
            'bridge_restarts': int(self.bridge_restarts),
            'prefetch': bool(self.prefetch),
            'motion_enabled': False,
            'hardware_io': False,
        }

    def close(self):
        prefetch_source = self._prefetch_source
        if prefetch_source is not None:
            prefetch_source.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def _search640_state(self):
        if self.search640_runtime is None:
            return False, 'missing_runtime_search_640'
        if not self.search640_runtime.is_file():
            return False, 'missing_runtime_search_640'
        try:
            payload = json.loads(self.search640_runtime.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError):
            return False, 'bad_runtime_search_640'
        model = (self.search640_runtime.parent / payload.get('model', '')).resolve()
        if not model.is_file():
            return False, 'missing_model_search_640'
        digest = hashlib.sha256(model.read_bytes()).hexdigest()
        if digest != payload.get('model_sha256'):
            return False, 'model_search_640_hash_mismatch'
        return True, None

    def _build_search640(self):
        ready, reason = self._search640_state()
        if not ready:
            raise NotReady(reason or 'missing_runtime_search_640', SEARCH640_DETAIL)
        payload = json.loads(self.search640_runtime.read_text(encoding='utf-8'))
        sha = payload.get('model_sha256')
        if self._search640 is not None and self._search640_sha == sha:
            return self._search640, sha
        factory = self._search640_factory
        if factory is None:
            from visual_servo_nav.detectors import OnnxSearchDetector
            factory = lambda path: OnnxSearchDetector.from_config(str(path))
        self._search640 = factory(self.search640_runtime)
        self._search640_sha = sha
        return self._search640, sha

    def _grasp320_state(self):
        if self.grasp320_runtime is None or not self.grasp320_runtime.is_file():
            return False, 'missing_runtime_grasp_320'
        try:
            payload = json.loads(self.grasp320_runtime.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError):
            return False, 'bad_runtime_grasp_320'
        if payload.get('schema') != 'c26-cube-onnx-cpu-v1' or payload.get('motion_enabled') is not False:
            return False, 'bad_runtime_grasp_320'
        model = (self.grasp320_runtime.parent / payload.get('model', '')).resolve()
        if not model.is_file():
            return False, 'missing_model_grasp_320'
        digest = hashlib.sha256(model.read_bytes()).hexdigest()
        if digest != payload.get('model_sha256'):
            return False, 'model_grasp_320_hash_mismatch'
        return True, None

    def _build_grasp320(self):
        ready, reason = self._grasp320_state()
        if not ready:
            raise NotReady(reason or 'missing_runtime_grasp_320',
                           'runtime_grasp_320.json / model_grasp_320.onnx 尚未部署')
        payload = json.loads(self.grasp320_runtime.read_text(encoding='utf-8'))
        sha = payload.get('model_sha256')
        if self._grasp320 is not None and self._grasp320_sha == sha:
            return self._grasp320, sha
        factory = self._grasp320_factory
        if factory is None:
            from visual_alignment.onnx_detection import OnnxCubeDetector
            factory = lambda path: OnnxCubeDetector.from_config(str(path))
        self._grasp320 = factory(self.grasp320_runtime)
        self._grasp320_sha = sha
        return self._grasp320, sha

    # --- inference ----------------------------------------------------
    def _grab_source_frame(self):
        """Grab one frame, self-healing once if the 8092 bridge restarted.

        ``FixedVgaFrameSource`` treats a lower ``frame_id`` as a fatal rewind.
        When the OpenMV camera service restarts its frame counter resets to zero,
        so 8098 resets the source's identity tracker once and retries the grab
        exactly once instead of failing every detection until 8098 is restarted.
        """
        try:
            return self.source.grab(), False
        except ValueError as exc:
            message = str(exc).lower()
            if REWOUND_ERROR_FRAGMENT not in message:
                raise
            previous = getattr(self.source, '_last_frame_id', None)
            reset_done = False
            reset_hook = getattr(self.source, 'reset_frame_identity', None)
            if callable(reset_hook):
                reset_hook()
                reset_done = True
            if hasattr(self.source, '_last_frame_id'):
                setattr(self.source, '_last_frame_id', None)
                reset_done = True
            self.bridge_restarts += 1
            self.last_bridge_restart_at = float(self.clock())
            logger.warning(
                'camera frame identity rewound (previous=%r, tracker_reset=%s); '
                'treating as 8092 bridge restart and retrying grab once',
                previous, reset_done)
            frame = self.source.grab()
            return frame, True

    def detect(self, model=None):
        chosen = model or 'frozen320'
        if chosen not in ('frozen320', 'grasp320', 'search640'):
            raise ValueError(f'unknown detector model: {chosen!r}')
        bridge_restarted = False
        with self._lock:
            if chosen == 'search640':
                detector, model_sha = self._build_search640()
                captured, bridge_restarted = self._grab_source_frame()
                started = self.clock()
                rgb = _decode_vga(captured['jpeg'])
                result = detector.infer(rgb)
                latency_ms = (self.clock() - started) * 1000.0
                resampling = 'native_640'
            elif chosen == 'grasp320':
                detector, model_sha = self._build_grasp320()
                captured, bridge_restarted = self._grab_source_frame()
                started = self.clock()
                rgb = _decode_vga(captured['jpeg'])
                canonical = area_to_canonical(rgb)
                result = detector.infer(canonical)
                latency_ms = (self.clock() - started) * 1000.0
                resampling = 'area'
            else:
                status = self.status()
                if not status['ready']:
                    raise NotReady(status['reason'], status['detail'] or '')
                detector = self._build()
                captured, bridge_restarted = self._grab_source_frame()
                started = self.clock()
                rgb = _decode_vga(captured['jpeg'])
                canonical = area_to_canonical(rgb)
                result = detector.infer(canonical)
                latency_ms = (self.clock() - started) * 1000.0
                model_sha = status['model_sha256']
                resampling = 'area'
        detections = []
        for item in result.get('accepted', []):
            box = item.get('box_xywh') or [0, 0, 0, 0]
            detections.append({
                'color': item.get('color'),
                'confidence': item.get('confidence'),
                'box_xywh': [float(v) for v in box],
                'raw_box_xywh': item.get('raw_box_xywh'),
            })
        frame_id = captured.get('frame_id')
        prev_frame_id = self._last_frame_id_by_model.get(chosen)
        if bridge_restarted:
            # First frame of the new bridge stream is never a repeat of the old one.
            prev_frame_id = None
        frame_repeated = (frame_id is not None and prev_frame_id is not None
                          and frame_id == prev_frame_id)
        if frame_id is not None:
            self._last_frame_id_by_model[chosen] = frame_id
        return {
            'module': 'detector',
            'model': chosen,
            'frame_id': frame_id,
            'frame_age_s': captured.get('age_s'),
            'frame_repeated': frame_repeated,
            'bridge_restarted': bool(bridge_restarted),
            'bridge_restarts': int(self.bridge_restarts),
            'source_resolution': [SOURCE_W, SOURCE_H],
            'canonical_resolution': [CANON_W, CANON_H],
            'resampling': resampling,
            'detections': detections,
            'rejected': result.get('rejected', []),
            'latency_ms': latency_ms,
            'model_latency_ms': result.get('latency_ms'),
            'model_sha256': model_sha,
            'threads': THREADS,
            'motion_enabled': False,
            'hardware_io': False,
        }
