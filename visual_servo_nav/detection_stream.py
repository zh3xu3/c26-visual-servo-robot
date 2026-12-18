"""Live 8098/8092 detection stream consumed by the mission orchestrator.

Wraps the deployed loopback detector service (GET/POST /detect) into an iterator of
orchestrator frames, applying the freshness rules the mission needs:

  * a frame whose declared age is >= max_age_s is dropped, never forwarded;
  * a repeated frame_id carries no new evidence and is dropped;
  * capture time never regresses;
  * when no usable frame arrives within timeout_s the iterator ends instead of
    spinning forever (the caller then faults the mission).

Capture times are reported on the stream's own timeline (seconds since the first
fetch) so they compose with the orchestrator's synthetic mission clock instead of
jumping to absolute wall-clock values. Nothing here opens a serial port.
"""
import json
import math

DEFAULT_DETECTOR_URL = 'http://127.0.0.1:8098/detect'


def normalize_detect_payload(payload, *, captured_at):
    """Map one /detect response into the orchestrator frame contract.

    The detector reports the frame age, not an absolute capture time, so the
    capture time is derived from when the response was observed.
    """
    if not isinstance(payload, dict):
        raise ValueError('a detector payload must be a JSON object')
    age_raw = payload.get('frame_age_s', 0.0)
    try:
        age = float(age_raw)
    except (TypeError, ValueError):
        raise ValueError('frame_age_s must be a finite number') from None
    if not math.isfinite(age) or age < 0:
        raise ValueError('frame_age_s must be a finite non-negative number')
    observed = float(captured_at)
    if not math.isfinite(observed):
        raise ValueError('captured_at must be finite')
    accepted = []
    for item in payload.get('detections') or []:
        if not isinstance(item, dict):
            continue
        box = item.get('box_xywh') or [0.0, 0.0, 0.0, 0.0]
        try:
            x, y, width, height = [float(v) for v in list(box)[:4]]
        except (TypeError, ValueError):
            continue
        if not all(math.isfinite(v) for v in (x, y, width, height)):
            continue
        confidence = item.get('confidence')
        accepted.append({
            'color': item.get('color'),
            'score': confidence,
            'confidence': confidence,
            'box_xywh': [x, y, width, height],
            'cx': x + width / 2.0,
            'cy': y + height / 2.0,
        })
    return {
        'captured_at': observed - age,
        'age_s': age,
        'frame_id': payload.get('frame_id'),
        'model': payload.get('model'),
        'detections': {'accepted': accepted,
                       'rejected': list(payload.get('rejected') or [])},
    }


class LiveDetectionStream:
    """Iterator of fresh, monotonic orchestrator frames from a live detector."""

    def __init__(self, fetch=None, *, url=None, model=None, opener=None,
                 max_age_s=0.75, timeout_s=2.0, poll_s=0.05, max_frames=None,
                 http_timeout_s=2.0, clock=None, sleep=None):
        if fetch is not None and not callable(fetch):
            raise ValueError('fetch must be callable')
        if fetch is None and not isinstance(url, str):
            raise ValueError('a fetch callable or a detector url is required')
        for name, value in (('max_age_s', max_age_s), ('timeout_s', timeout_s),
                            ('poll_s', poll_s), ('http_timeout_s', http_timeout_s)):
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be a positive finite number')
        if max_frames is not None and (type(max_frames) is not int or max_frames <= 0):
            raise ValueError('max_frames must be a positive integer')
        self.max_age_s = float(max_age_s)
        self.timeout_s = float(timeout_s)
        self.poll_s = float(poll_s)
        self.http_timeout_s = float(http_timeout_s)
        self.max_frames = max_frames
        self.url = url
        self.model = model
        self._fetch = fetch
        self._opener = opener or _default_opener()
        self._clock = clock or _monotonic
        self._sleep = sleep or _sleep
        self.last_error = None
        self._origin = None
        self._last_success_at = None
        self._last_captured = None
        self._seen_ids = set()
        self._emitted = 0

    def __iter__(self):
        return self

    def _transport_error(self, exc):
        self.last_error = f'detector transport error: {exc}'
        return None

    def _fetch_once(self):
        if self._fetch is not None:
            try:
                return self._fetch()
            except Exception as exc:  # noqa: BLE001 - a dead source is not a frame
                return self._transport_error(exc)
        try:
            payload = self._http_get()
        except Exception as exc:  # noqa: BLE001
            return self._transport_error(exc)
        return payload

    def _http_get(self):
        from urllib.request import Request
        if self.model:
            body = json.dumps({'model': self.model}).encode('utf-8')
            request = Request(self.url, data=body, method='POST',
                              headers={'Content-Type': 'application/json'})
        else:
            request = Request(self.url, method='GET')
        with self._opener(request, timeout=self.http_timeout_s) as response:
            raw = response.read()
        return json.loads(raw.decode('utf-8'))

    def __next__(self):
        while True:
            now = float(self._clock())
            if self._origin is None:
                self._origin = now
                self._last_success_at = now
            if self.max_frames is not None and self._emitted >= self.max_frames:
                raise StopIteration
            if now - self._last_success_at > self.timeout_s:
                self.last_error = (self.last_error
                                   or f'no detector frame within {self.timeout_s}s')
                raise StopIteration
            payload = self._fetch_once()
            if not isinstance(payload, dict):
                if payload is not None:
                    self.last_error = 'detector payload was not an object'
                self._sleep(self.poll_s)
                continue
            try:
                frame = normalize_detect_payload(payload, captured_at=now - self._origin)
            except ValueError as exc:
                self.last_error = f'invalid detector payload: {exc}'
                self._sleep(self.poll_s)
                continue
            self._last_success_at = float(self._clock())
            if frame['age_s'] >= self.max_age_s:
                self.last_error = f'stale frame dropped (age {frame["age_s"]:.3f}s)'
                self._sleep(self.poll_s)
                continue
            frame_id = frame.get('frame_id')
            if frame_id is not None:
                if frame_id in self._seen_ids:
                    self._sleep(self.poll_s)
                    continue
                self._seen_ids.add(frame_id)
            captured = frame['captured_at']
            if self._last_captured is not None and captured < self._last_captured:
                # Never hand the mission a regressing timeline: clamp instead.
                captured = self._last_captured
            if captured < 0.0:
                captured = 0.0
            frame['captured_at'] = captured
            self._last_captured = captured
            self._emitted += 1
            return frame


def _default_opener():
    from urllib.request import ProxyHandler, build_opener
    return build_opener(ProxyHandler({})).open


def _monotonic():
    import time
    return time.monotonic()


def _sleep(seconds):
    import time
    time.sleep(seconds)
