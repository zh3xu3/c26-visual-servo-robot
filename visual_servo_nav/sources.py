"""Frames for the servo loop: Pi HTTP camera and offline replay.

Both sources are motion-free. Decoding, colour detection and control all happen
outside this module; it only answers "give me the next 320x240 RGB frame".
"""
import json
import math
from pathlib import Path
import time
from urllib.request import Request, build_opener, ProxyHandler

import cv2
import numpy as np

FRAME_W, FRAME_H = 320, 240
MIN_JPEG, MAX_JPEG = 100, 1048576
IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png'}


def decode_rgb(jpeg, *, expected_size=(FRAME_W, FRAME_H)):
    """Decode a JPEG body into an exact (H, W, 3) uint8 RGB array."""
    if not isinstance(jpeg, (bytes, bytearray)):
        raise ValueError('JPEG bytes required')
    exp_w, exp_h = expected_size
    buffer = np.frombuffer(bytes(jpeg), np.uint8)
    bgr = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError('undecodable JPEG')
    if bgr.shape != (exp_h, exp_w, 3):
        raise ValueError(f'expected {exp_w}x{exp_h} camera geometry, got {bgr.shape}')
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


class PiFrameSource:
    """Strict mirror of the deployed ``serve.py`` freshness/orientation checks."""

    def __init__(self, opener=None, base='http://127.0.0.1:8092', timeout=.5,
                 expected_rotation=180):
        if not isinstance(base, str) or not base.startswith('http'):
            raise ValueError('explicit http base url required')
        if expected_rotation not in (0, 180):
            raise ValueError('expected rotation must be 0 or 180')
        self.base = base.rstrip('/')
        self.timeout = timeout
        self.expected_rotation = expected_rotation
        self._opener = opener or build_opener(ProxyHandler({})).open

    def _get(self, url):
        try:
            with self._opener(url, timeout=self.timeout) as response:
                return response.read(MAX_JPEG + 1)
        except Exception as exc:
            raise ValueError(f'camera transport failed: {exc}') from None

    def _get_frame(self):
        """Fetch ``/frame`` and any identity header bound to those pixels.

        Returns ``(jpeg, identity)`` where identity is an int, ``None`` when the
        header is absent, or ``False`` when a header was present but unusable.
        """
        try:
            with self._opener(self.base + '/frame', timeout=self.timeout) as response:
                jpeg = response.read(MAX_JPEG + 1)
                header = response.headers.get('X-C26-Frame-Id') \
                    if hasattr(response, 'headers') else None
        except Exception as exc:
            raise ValueError(f'camera transport failed: {exc}') from None
        if header is None:
            return jpeg, None
        try:
            return jpeg, int(header)
        except (TypeError, ValueError):
            return jpeg, False

    def grab(self):
        raw = self._get(self.base + '/status')
        try:
            status = json.loads(raw.decode('utf-8'))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise ValueError('camera status is not JSON') from None
        if not isinstance(status, dict):
            raise ValueError('camera status must be an object')
        if status.get('last_error'):
            raise ValueError(f"camera reports error: {status['last_error']}")
        if status.get('rotation_degrees') != self.expected_rotation:
            raise ValueError('camera rotation does not match the deployment contract')
        age = status.get('last_frame_age_s')
        if type(age) not in (int, float) or not math.isfinite(age) or not 0 <= age <= .75:
            raise ValueError('camera frame is stale or of unknown age')

        jpeg = self._get(self.base + '/frame')
        if not MIN_JPEG <= len(jpeg) <= MAX_JPEG:
            raise ValueError('camera served an implausible JPEG body')
        return {'jpeg': jpeg, 'rotation_degrees': self.expected_rotation, 'age_s': float(age)}


class ReplayFrameSource:
    """Walk recorded images in filename order; stop once exhausted."""

    def __init__(self, directory):
        try:
            root = Path(directory).resolve(strict=True)
        except (OSError, TypeError, ValueError):
            raise ValueError('existing replay directory required') from None
        if not root.is_dir():
            raise ValueError('replay source must be a directory')
        self.paths = sorted(p for p in root.iterdir()
                            if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
        if not self.paths:
            raise ValueError('replay directory holds no images')
        self._index = 0
        self.exhausted = False

    def grab(self):
        if self._index >= len(self.paths):
            self.exhausted = True
            return None
        path = self.paths[self._index]
        self._index += 1
        self.exhausted = self._index >= len(self.paths)
        data = path.read_bytes()
        if not MIN_JPEG <= len(data) <= MAX_JPEG:
            raise ValueError(f'implausible image size for {path.name}')
        return {'jpeg': data, 'rotation_degrees': 180, 'age_s': 0., 'path': str(path)}


class FixedVgaFrameSource(PiFrameSource):
    """Strict native 640x480 source: one resolution for the whole run.

    Unlike :class:`DualModePiFrameSource` this source has no ``set_mode``: the
    producer is expected to stream VGA continuously. QVGA, a mislabelled mode, a
    stale frame, a missing/duplicated identity or a body whose real geometry is
    not VGA are refused rather than papered over.

    The producer replaces frames at its own rate (~11 FPS measured), so a caller
    that grabs faster legitimately sees the same identity again. That is "no new
    frame yet", not a fault: the source waits up to ``frame_wait_s`` for a newer
    identity and never counts a repeat as an accepted frame. A *lower* identity
    is a real rewind and still fails immediately. ``/status`` and ``/frame`` are
    separate requests, so a frame that advances between them is retried until
    both describe one consistent pair, also within the same bound.
    """

    FRAME_W, FRAME_H = 640, 480
    # 250 ms = ~2.8 frame periods at the measured 11.2 FPS, comfortably below
    # the 0.75 s stale gate and the 0.3 s settle/feedback window.
    DEFAULT_FRAME_WAIT_S = .25
    RETRY_SLEEP_S = .01

    def __init__(self, *args, frame_wait_s=None, clock=None, sleep=None, **kwargs):
        super().__init__(*args, **kwargs)
        if frame_wait_s is None:
            frame_wait_s = self.DEFAULT_FRAME_WAIT_S
        if (type(frame_wait_s) not in (int, float)
                or not math.isfinite(frame_wait_s)
                or not 0 < frame_wait_s < .75):
            raise ValueError('frame_wait_s must be finite in (0, 0.75)')
        self.frame_wait_s = float(frame_wait_s)
        self._clock = clock or time.monotonic
        self._sleep = sleep or time.sleep
        self._last_frame_id = None

    def _read_status(self):
        raw = self._get(self.base + '/status')
        try:
            status = json.loads(raw.decode('utf-8'))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise ValueError('camera status is not JSON') from None
        if not isinstance(status, dict):
            raise ValueError('camera status must be an object')
        if status.get('last_error'):
            raise ValueError(f"camera reports error: {status['last_error']}")
        if status.get('rotation_degrees') != self.expected_rotation:
            raise ValueError('camera rotation does not match the deployment contract')
        if status.get('mode', 'H') != 'H':
            raise ValueError('fixed-VGA source received a non-VGA camera mode')
        width = status.get('width', self.FRAME_W)
        height = status.get('height', self.FRAME_H)
        if (width, height) != (self.FRAME_W, self.FRAME_H):
            raise ValueError('fixed-VGA source requires native 640x480 geometry')
        age = status.get('last_frame_age_s')
        if type(age) not in (int, float) or not math.isfinite(age) or not 0 <= age <= .75:
            raise ValueError('camera frame is stale or of unknown age')
        return status, float(age)

    def _decode_vga(self, jpeg):
        buffer = np.frombuffer(bytes(jpeg), np.uint8)
        bgr = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError('undecodable JPEG')
        if bgr.shape != (self.FRAME_H, self.FRAME_W, 3):
            raise ValueError(
                f'expected native 640x480 pixels, got {bgr.shape[1]}x{bgr.shape[0]}')

    def grab(self):
        deadline = self._clock() + self.frame_wait_s
        attempts = 0
        while True:
            attempts += 1
            status, age = self._read_status()
            jpeg, header_id = self._get_frame()
            if not MIN_JPEG <= len(jpeg) <= MAX_JPEG:
                raise ValueError('camera served an implausible JPEG body')
            if header_id is None or header_id is False:
                raise ValueError('fixed-VGA source requires a reliable frame identity')

            status_id = status.get('frame_id')
            if status_id is not None and status_id != header_id:
                # Transient split read: the frame advanced between the two
                # requests. Re-read both until one consistent pair appears.
                if self._clock() >= deadline:
                    raise ValueError(
                        'camera status and body did not converge on one frame')
                self._sleep(self.RETRY_SLEEP_S)
                continue

            if self._last_frame_id is not None:
                if header_id < self._last_frame_id:
                    # A real rewind is not pacing: fail immediately.
                    raise ValueError('camera frame identity rewound')
                if header_id == self._last_frame_id:
                    # Nothing new yet; wait for the producer rather than fault.
                    if self._clock() >= deadline:
                        raise ValueError(
                            f'no new frame within {self.frame_wait_s:.3f}s '
                            f'(identity stuck at {header_id})')
                    self._sleep(self.RETRY_SLEEP_S)
                    continue

            self._decode_vga(jpeg)
            self._last_frame_id = header_id
            return {
                'jpeg': jpeg,
                'mode': 'H',
                'width': self.FRAME_W,
                'height': self.FRAME_H,
                'rotation_degrees': self.expected_rotation,
                'age_s': age,
                'frame_id': header_id,
                'mode_generation': status.get('mode_generation'),
                'grab_attempts': attempts,
            }


class DualModePiFrameSource(PiFrameSource):
    """HTTP client for ``pi_openmv_bridge`` supporting ``H`` (640x480) and ``L`` (320x240).

    Frame identity travels with the pixels: the ``X-C26-Frame-Id`` header of the
    ``/frame`` response is authoritative, and the ``/status`` snapshot taken
    *before* the fetch must agree with it. A mismatch means the two requests saw
    different frames, which is reported rather than papered over.
    """

    def grab(self):
        raw = self._get(self.base + '/status')
        try:
            status = json.loads(raw.decode('utf-8'))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise ValueError('camera status is not JSON') from None
        if not isinstance(status, dict):
            raise ValueError('camera status must be an object')
        if status.get('last_error'):
            raise ValueError(f"camera reports error: {status['last_error']}")
        if status.get('rotation_degrees') != self.expected_rotation:
            raise ValueError('camera rotation does not match the deployment contract')
        mode = status.get('mode', 'L')
        if mode not in ('H', 'L'):
            raise ValueError(f'unexpected camera mode: {mode}')
        width = status.get('width', 640 if mode == 'H' else 320)
        height = status.get('height', 480 if mode == 'H' else 240)
        age = status.get('last_frame_age_s')
        if type(age) not in (int, float) or not math.isfinite(age) or not 0 <= age <= .75:
            raise ValueError('camera frame is stale or of unknown age')

        jpeg, header_id = self._get_frame()
        if not MIN_JPEG <= len(jpeg) <= MAX_JPEG:
            raise ValueError('camera served an implausible JPEG body')

        if header_id is False:
            # A malformed identity header is not the same as a missing one: the
            # bridge tried to identify the frame and failed, so identity is unknown.
            frame_id = None
        elif header_id is not None:
            frame_id = header_id
        else:
            frame_id = status.get('frame_id')
        if header_id is not False and header_id is not None \
                and status.get('frame_id') is not None and header_id != status['frame_id']:
            # Status and body describe different frames: identity is unknown.
            frame_id = None

        return {
            'jpeg': jpeg,
            'mode': mode,
            'width': int(width),
            'height': int(height),
            'rotation_degrees': self.expected_rotation,
            'age_s': float(age),
            'frame_id': frame_id,
            'mode_generation': status.get('mode_generation'),
        }

    def set_mode(self, mode):
        if mode not in ('H', 'L'):
            raise ValueError('mode must be H or L')
        body = json.dumps({'mode': mode}).encode('utf-8')
        req = Request(self.base + '/mode', data=body,
                      headers={'Content-Type': 'application/json'}, method='POST')
        try:
            with self._opener(req, timeout=self.timeout) as response:
                payload = json.loads(response.read(1024).decode('utf-8'))
        except Exception as exc:
            raise ValueError(f'camera mode switch failed: {exc}') from None
        if not isinstance(payload, dict) or payload.get('ok') is not True:
            raise ValueError(f'camera rejected mode switch to {mode}')
        return True
