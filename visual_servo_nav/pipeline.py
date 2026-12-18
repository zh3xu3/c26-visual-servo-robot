"""Frame source wiring: HTTP camera, recorded replay, and the detector bridge."""
import json
from pathlib import Path

from .sources import PiFrameSource, ReplayFrameSource, decode_rgb


def open_source(kind, *, base='http://127.0.0.1:8092', directory=None,
                expected_rotation=180):
    if kind == 'http':
        return PiFrameSource(base=base, expected_rotation=expected_rotation)
    if kind == 'replay':
        if directory is None:
            raise ValueError('replay requires an image directory')
        return ReplayFrameSource(directory)
    raise ValueError('source must be http or replay')


class DetectorBridge:
    """Wraps the deployed ``OnnxCubeDetector`` so the loop sees plain dicts.

    The detector is injected, never constructed here, so this module stays
    importable without onnxruntime installed.
    """

    def __init__(self, detector):
        if detector is None or not hasattr(detector, 'infer'):
            raise ValueError('a callable detector with infer() is required')
        self.detector = detector

    def detect(self, rgb):
        result = self.detector.infer(rgb)
        if not isinstance(result, dict):
            raise ValueError('detector must return a result object')
        accepted = result.get('accepted')
        if not isinstance(accepted, list):
            raise ValueError('detector result needs an accepted list')
        return {'accepted': accepted, 'rejected': result.get('rejected', []),
                'latency_ms': result.get('latency_ms'),
                'color_supported': bool(accepted)}


def load_detector(runtime_path):
    """Build the frozen CPU detector from a runtime.json, verified by SHA-256."""
    from visual_alignment.onnx_detection import OnnxCubeDetector
    return OnnxCubeDetector.from_config(runtime_path)


class TraceWriter:
    """Append-only JSONL trace; one row per frame, flushed for crash evidence."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.path.open('a', encoding='utf-8')

    def __call__(self, row):
        self._handle.write(json.dumps(dict(row), allow_nan=False) + '\n')
        self._handle.flush()

    def close(self):
        if not self._handle.closed:
            self._handle.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False
