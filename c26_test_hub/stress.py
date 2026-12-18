"""Pi stress panel: fixed durations, one job at a time, hard deadline reclaim.

The job never opens a device: it drives an injected ``run()`` callable with the
fixed replay input the caller supplied. The service only owns scheduling,
statistics, cancellation and the deadline that guarantees a stuck runtime cannot
keep the slot forever.
"""
import math
import threading
import time
from collections import deque

DURATIONS = (30, 300)
TIMEOUT_GRACE_S = 30.0
MAX_SAMPLES = 400000


class StressUnavailable(RuntimeError):
    """The requested model is known but not ready (e.g. missing artifacts)."""


def percentiles(samples):
    if not samples:
        return {'count': 0, 'p50_ms': None, 'p95_ms': None, 'p99_ms': None,
                'mean_ms': None, 'max_ms': None, 'min_ms': None}
    ordered = sorted(samples)
    n = len(ordered)

    def pick(q):
        index = min(n - 1, max(0, int(math.ceil(q * n)) - 1))
        return float(ordered[index])

    return {
        'count': n,
        'p50_ms': pick(.50),
        'p95_ms': pick(.95),
        'p99_ms': pick(.99),
        'mean_ms': float(sum(ordered) / n),
        'max_ms': float(ordered[-1]),
        'min_ms': float(ordered[0]),
    }


def _default_memory_mb():
    try:
        with open('/proc/self/status', encoding='utf-8') as handle:
            for line in handle:
                if line.startswith('VmRSS:'):
                    return round(int(line.split()[1]) / 1024.0, 1)
    except OSError:
        pass
    return None


def _default_temperature_c():
    try:
        with open('/sys/class/thermal/thermal_zone0/temp', encoding='utf-8') as handle:
            return round(int(handle.read().strip()) / 1000.0, 2)
    except (OSError, ValueError):
        return None


def _default_load():
    try:
        return tuple(round(v, 2) for v in __import__('os').getloadavg())
    except (OSError, AttributeError):
        return None


class StressService:
    """One job at a time over an allow-listed model map."""

    def __init__(self, *, models, clock=time.monotonic, sleep=time.sleep,
                 timeout_grace_s=TIMEOUT_GRACE_S, memory_reader=_default_memory_mb,
                 temperature_reader=_default_temperature_c, load_reader=_default_load):
        if not isinstance(models, dict):
            raise ValueError('models must be a mapping')
        if type(timeout_grace_s) not in (int, float) or timeout_grace_s < 0:
            raise ValueError('timeout_grace_s must be non-negative')
        self.models = models
        self.clock = clock
        self.sleep = sleep
        self.timeout_grace_s = float(timeout_grace_s)
        self.memory_reader = memory_reader
        self.temperature_reader = temperature_reader
        self.load_reader = load_reader
        self._lock = threading.RLock()
        self._thread = None
        self._cancel = threading.Event()
        self._job = None
        self._sequence = 0

    # --- public surface ----------------------------------------------
    def status(self):
        with self._lock:
            job = dict(self._job) if self._job else None
            busy = bool(self._thread and self._thread.is_alive())
            if job:
                job['busy'] = busy
            return {
                'module': 'stress',
                'durations_s': list(DURATIONS),
                'models': {name: _public_model(spec)
                           for name, spec in self.models.items()},
                'job': job,
                'busy': busy,
                'motion_enabled': False,
                'hardware_io': False,
            }

    def start(self, model_id, duration_s):
        if type(duration_s) is not int or duration_s not in DURATIONS:
            raise ValueError(f'duration must be one of {DURATIONS}')
        if not isinstance(model_id, str) or model_id not in self.models:
            raise ValueError(f'unknown model: {model_id!r}')
        spec = self.models[model_id]
        if not spec.get('ready'):
            raise StressUnavailable(spec.get('reason') or 'model_not_ready')
        with self._lock:
            if self._thread and self._thread.is_alive():
                return {'result': 'busy', 'state': 'running',
                        'job': dict(self._job) if self._job else None}
            self._sequence += 1
            self._cancel = threading.Event()
            self._job = {
                'id': self._sequence, 'model': model_id, 'duration_s': duration_s,
                'state': 'running', 'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ',
                                                                 time.gmtime()),
                'cancel_requested': False, 'metrics': None, 'reason': None,
            }
            self._thread = threading.Thread(
                target=self._work, args=(model_id, duration_s, spec, self._cancel),
                name=f'c26-stress-{self._sequence}', daemon=True)
            self._thread.start()
            return {'result': 'started', 'state': 'running',
                    'job': dict(self._job)}

    def cancel(self):
        with self._lock:
            if not self._thread or not self._thread.is_alive():
                return {'result': 'not_running', 'state': self._job['state']
                        if self._job else 'idle'}
            self._cancel.set()
            if self._job:
                self._job['cancel_requested'] = True
            return {'result': 'cancel_requested', 'state': 'cancelling'}

    def wait(self, timeout_s=10.0):
        thread = self._thread
        if thread is not None:
            thread.join(timeout=timeout_s)
        return self.status()

    # --- worker ------------------------------------------------------
    def _work(self, model_id, duration_s, spec, cancel):
        run = spec['run']
        samples = []
        errors = 0
        last_error = None
        started = self.clock()
        deadline = started + duration_s + self.timeout_grace_s
        state = 'finished'
        reason = None
        try:
            while True:
                if cancel.is_set():
                    state, reason = 'cancelled', 'cancel_requested'
                    break
                now = self.clock()
                if now >= deadline:
                    state, reason = 'timeout', 'deadline_exceeded'
                    break
                if now - started >= duration_s:
                    break
                try:
                    latency = run()
                except Exception as exc:                      # noqa: BLE001
                    errors += 1
                    last_error = f'{type(exc).__name__}: {exc}'
                    self.sleep(.01)
                    continue
                if type(latency) not in (int, float) or not math.isfinite(latency):
                    errors += 1
                    last_error = 'runner returned a non-finite latency'
                    continue
                if len(samples) < MAX_SAMPLES:
                    samples.append(float(latency))
                self.sleep(0)
        finally:
            elapsed = max(0.0, self.clock() - started)
            stats = percentiles(samples)
            load = self.load_reader() if self.load_reader else None
            with self._lock:
                self._job.update(
                    state=state, reason=reason,
                    metrics={
                        **stats,
                        'throughput_per_s': round(stats['count'] / elapsed, 3)
                        if elapsed > 0 else None,
                        'elapsed_s': round(elapsed, 3),
                        'target_s': duration_s,
                        'errors': errors,
                        'last_error': last_error,
                        'memory_mb': self.memory_reader() if self.memory_reader else None,
                        'temperature_c': self.temperature_reader()
                        if self.temperature_reader else None,
                        'load_1m': load[0] if load else None,
                        'load_5m': load[1] if load else None,
                        'load_15m': load[2] if load else None,
                        'model_sha256': spec.get('sha256'),
                        'threads': spec.get('threads'),
                        'fixed_input': spec.get('fixed_input'),
                        'motion_enabled': False,
                    })


def _public_model(spec):
    return {key: spec.get(key) for key in
            ('ready', 'reason', 'sha256', 'threads', 'fixed_input')}
