"""Camera panel: read the deployed fixed-VGA service, never touch the camera.

The already-deployed 8092 service owns the OpenMV port. This client only issues
two read-only HTTP GETs (``/status`` and ``/frame``), decodes the JPEG to prove
the real geometry, and reports the frame identity and age that the producer
published. It never opens a serial device and never calls ``/mode``.
"""
import hashlib
import json
from urllib.parse import urlparse

import cv2
import numpy as np

from visual_servo_nav.sources import MAX_JPEG

EXPECTED_W, EXPECTED_H = 640, 480
_ALLOWED_HOSTS = ('127.0.0.1', 'localhost')


def _default_opener(url, timeout=None):
    from urllib.request import ProxyHandler, build_opener
    return build_opener(ProxyHandler({})).open(url, timeout=timeout)


class PiCameraClient:
    """Strict, motion-free reader for the deployed 640x480 camera service."""

    def __init__(self, base='http://127.0.0.1:8092', *, timeout=.75, opener=None):
        if not isinstance(base, str):
            raise ValueError('explicit http base url required')
        parsed = urlparse(base)
        if parsed.scheme != 'http' or parsed.hostname not in _ALLOWED_HOSTS:
            raise ValueError('camera base must be a loopback http url')
        if parsed.port is None:
            raise ValueError('camera base must name an explicit port')
        self.base = base.rstrip('/')
        self.port = parsed.port
        self.timeout = float(timeout)
        self._opener = opener or _default_opener

    def _get(self, path):
        try:
            with self._opener(self.base + path, timeout=self.timeout) as response:
                return response.read()
        except Exception as exc:                       # transport is a fault, not a crash
            raise ValueError(f'camera transport failed: {exc}') from None

    def status(self):
        """Return a normalised snapshot; failures become ``ok: False`` + error."""
        try:
            raw = self._get('/status')
            payload = json.loads(raw.decode('utf-8'))
            if not isinstance(payload, dict):
                raise ValueError('camera status must be an object')
        except ValueError as exc:
            return {'ok': False, 'error': str(exc), 'source': str(self.port),
                    'width': None, 'height': None, 'rotation_degrees': None,
                    'frame_id': None, 'age_s': None, 'geometry': None}
        error = payload.get('last_error')
        width, height = payload.get('width'), payload.get('height')
        return {
            'ok': not error,
            'error': error,
            'source': str(self.port),
            'width': width,
            'height': height,
            'geometry': f'{width}x{height}' if width and height else None,
            'rotation_degrees': payload.get('rotation_degrees'),
            'frame_id': payload.get('frame_id'),
            'age_s': payload.get('last_frame_age_s', payload.get('age_s')),
        }

    def snapshot(self):
        """Fetch one frame and prove it really decodes to native 640x480."""
        status = self.status()
        if not status['ok']:
            raise ValueError(status['error'] or 'camera reports a fault')
        if (status['width'], status['height']) != (EXPECTED_W, EXPECTED_H):
            raise ValueError(
                f"camera reports {status['width']}x{status['height']}, "
                f'expected {EXPECTED_W}x{EXPECTED_H}')
        jpeg = self._get('/frame')
        if not 100 <= len(jpeg) <= MAX_JPEG:
            raise ValueError('camera served an implausible JPEG body')
        buffer = np.frombuffer(bytes(jpeg), np.uint8)
        bgr = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError('undecodable JPEG')
        if bgr.shape != (EXPECTED_H, EXPECTED_W, 3):
            raise ValueError(
                f'expected native 640x480 pixels, got {bgr.shape[1]}x{bgr.shape[0]}')
        return {
            'width': int(bgr.shape[1]),
            'height': int(bgr.shape[0]),
            'frame_id': status['frame_id'],
            'age_s': status['age_s'],
            'rotation_degrees': status['rotation_degrees'],
            'jpeg_bytes': len(jpeg),
            'jpeg_sha256': hashlib.sha256(bytes(jpeg)).hexdigest(),
            'decoded': True,
        }
