"""Process manager for the pinned units behind the hub.

Only ``systemctl --user`` verbs against catalogue units are reachable. A port
that is already taken is reported as a conflict and the process that owns it is
left running: the hub never stops, kills or rebinds a foreign listener.
"""
import math
import subprocess
import threading
import time

from . import catalog

MAX_LOG_LINES = 1000
SYSTEMCTL_TIMEOUT_S = 25.0
#: A managed module may load an ONNX bundle before it answers ``/status``;
#: 25 s covers the measured Pi start plus model hashing without being unbounded.
DEFAULT_WAIT_S = 25.0


def _run(argv, timeout=None):
    return subprocess.run(list(argv), capture_output=True, text=True,
                          timeout=timeout or SYSTEMCTL_TIMEOUT_S, check=False)


def _never(port):
    return False


class ServiceManager:
    """State machine over the catalogue's user units."""

    def __init__(self, runner=None, *, port_probe=None, health_probe=None,
                 clock=time.monotonic, sleep=time.sleep, wait_s=DEFAULT_WAIT_S):
        if not callable(clock) or not callable(sleep):
            raise ValueError('clock and sleep must be callable')
        if type(wait_s) not in (int, float) or not math.isfinite(wait_s) or wait_s < 0:
            raise ValueError('wait_s must be a non-negative finite number')
        self._runner = runner or _run
        self.port_probe = port_probe or _never
        self.health_probe = health_probe or (lambda module: True)
        self.clock = clock
        self.sleep = sleep
        self.wait_s = float(wait_s)
        self._lock = threading.RLock()
        self._expected = set()          # units we started and still owe liveness
        self._last = {}

    # --- helpers ------------------------------------------------------
    def _listening(self, module):
        """Probe the address the service actually publishes."""
        try:
            return bool(self.port_probe(module))
        except TypeError:
            # Older probe signature: a bare port number.
            return bool(self.port_probe(module.port))

    def _systemctl(self, *args, timeout=None):
        argv = ['systemctl', '--user', *args]
        self._last['argv'] = argv
        return self._runner(argv, timeout=timeout)

    def _active(self, unit):
        result = self._systemctl('is-active', unit)
        return getattr(result, 'returncode', 1) == 0

    def _active_state(self, unit):
        """``ActiveState`` as systemd sees it (``active``/``activating``/``failed``)."""
        result = self._systemctl('show', '-p', 'ActiveState', '--value', unit)
        if getattr(result, 'returncode', 1) != 0:
            return 'unknown'
        return (getattr(result, 'stdout', '') or '').strip() or 'unknown'

    def _module(self, module_id):
        return catalog.module(module_id)

    # --- queries ------------------------------------------------------
    def status(self, module_id):
        module = self._module(module_id)
        in_use = self._listening(module)
        if module.kind == 'external':
            return self._status(module, 'external', 'already_deployed', in_use)
        if module.kind == 'embedded':
            return self._status(module, 'embedded', 'served_by_hub', in_use)
        with self._lock:
            active = self._active(module.unit)
            if active:
                # systemd says it is up. Actual readiness is the health probe
                # on the pinned port; a missing listener is reported separately
                # by ``probe_health`` instead of being guessed here.
                return self._status(module, 'running', None, in_use)
            if in_use:
                return self._status(module, 'conflict', 'port_conflict', in_use)
            if module.id in self._expected:
                return self._status(module, 'fault', 'process_exited', in_use)
            return self._status(module, 'stopped', None, in_use)

    def _status(self, module, state, detail, in_use):
        return {
            'module': module.id,
            'title': module.title,
            'unit': module.unit,
            'port': module.port,
            'kind': module.kind,
            'state': state,
            'detail': detail,
            'running': state in ('running', 'external', 'embedded'),
            'port_in_use': in_use,
        }

    def is_running(self, module_id):
        return self.status(module_id)['state'] in ('running', 'external', 'embedded')

    # --- actions ------------------------------------------------------
    def start(self, module_id):
        module = self._module(module_id)
        if module.kind == 'external':
            return self._result(module, 'external', 'already_deployed')
        if module.kind == 'embedded':
            return self._result(module, 'embedded', 'served_by_hub')
        with self._lock:
            current = self.status(module_id)
            if current['state'] == 'running':
                return self._result(module, 'already_running', None)
            if current['state'] == 'conflict' or self._listening(module):
                # Bring-up would bind a second listener on a taken port.
                return self._result(module, 'conflict', 'port_conflict')
            result = self._systemctl('start', module.unit)
            if getattr(result, 'returncode', 1) != 0:
                detail = (getattr(result, 'stderr', '') or 'start_failed').strip()
                return self._result(module, 'error', 'start_failed',
                                    detail_extra=detail[:500])
            self._expected.add(module.id)
            if self._wait_ready(module):
                return self._result(module, 'started', None)
            detail = 'health_timeout'
            if not self._active(module.unit):
                detail = 'process_exited'
                self._expected.discard(module.id)
            return self._result(module, 'error', detail)

    def _wait_ready(self, module):
        """Poll until the unit is active *and* its health path answers.

        A unit that systemd already reports as ``failed``/``inactive`` is a
        crash-loop, not slow start-up: report it at once instead of burning the
        whole readiness window. Bounded by both the wall clock and an attempt
        cap, so a frozen or non-advancing clock can never hang a start request.
        """
        deadline = self.clock() + self.wait_s
        max_attempts = int(self.wait_s / .02) + 10
        for attempt in range(max(1, max_attempts)):
            if self._active(module.unit) and self.health_probe(module):
                return True
            if self.clock() >= deadline:
                return False
            if attempt >= 5 and self._active_state(module.unit) in (
                    'failed', 'inactive', 'unknown'):
                return False
            self.sleep(.02)
        return False

    def stop(self, module_id):
        module = self._module(module_id)
        if module.kind != 'managed':
            return self._result(module, 'external' if module.kind == 'external'
                                else 'embedded', 'not_managed')
        with self._lock:
            if not self._active(module.unit):
                self._expected.discard(module.id)
                return self._result(module, 'already_stopped', None)
            result = self._systemctl('stop', module.unit)
            self._expected.discard(module.id)
            if getattr(result, 'returncode', 1) != 0:
                detail = (getattr(result, 'stderr', '') or 'stop_failed').strip()
                return self._result(module, 'error', 'stop_failed',
                                    detail_extra=detail[:500])
            return self._result(module, 'stopped', None)

    def logs(self, module_id, lines=200):
        module = self._module(module_id)
        if type(lines) is not int or not 1 <= lines <= MAX_LOG_LINES:
            raise ValueError(f'lines must be an integer 1..{MAX_LOG_LINES}')
        if module.unit is None:
            raise ValueError('this module has no unit log')
        # ``journalctl`` is its own binary; ``systemctl`` has no journal verb.
        argv = ['journalctl', '--user', '-u', module.unit, '-n', str(lines),
                '--no-pager', '-o', 'cat']
        self._last['argv'] = argv
        result = self._runner(argv, timeout=20)
        if getattr(result, 'returncode', 1) != 0:
            detail = (getattr(result, 'stderr', '') or 'journal unavailable').strip()
            raise RuntimeError(f'logs unavailable: {detail[:300]}')
        return getattr(result, 'stdout', '') or ''

    def _result(self, module, result, detail, *, detail_extra=None):
        payload = {'module': module.id, 'result': result, 'detail': detail,
                   'state': self.status(module.id)['state']}
        if detail_extra:
            payload['message'] = detail_extra
        return payload
