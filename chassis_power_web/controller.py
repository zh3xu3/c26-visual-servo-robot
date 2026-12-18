"""Chassis power-web backend: locked-by-default jog controller.

This module owns the only state machine allowed to write chassis motion for the
manual powered test. Every rule below is a safety requirement from the plan:

  * nothing non-zero is written unless an unlock was explicitly requested and
    confirmed by the board's ``@C26:ARMED:1!`` reply for *this* jog;
  * each jog re-arms from scratch, so a previous grant can never be reused;
  * release, hold-cap, lease gap, serial fault, service exit, second owner,
    duplicate request id and stale sequence all stop and latch;
  * measured wheel speed is not available in this project, so it is always
    reported as unknown rather than invented.
"""
import json
import math
import secrets
import threading
import time
from pathlib import Path

# Documented first-round command ceilings. Configuration may lower these.
MAX_LINEAR_LIMIT = .05
MAX_YAW_LIMIT = .10
MAX_JOG_S = .5
MIN_LEASE_S = .05
MAX_LEASE_S = .30

DIRECTIONS = ('forward', 'backward', 'left', 'right', 'turn_left', 'turn_right')


def wheel_signs(vx, vy, omega, wheel_base, track_width):
    """Return the four wheel signs produced by ``control_link.wheel_speeds``.

    Reimplemented from the same formula so the web page can show the expected
    direction pattern without importing serial support. Values are the signs of
    ``[FL, FR, RL, RR]`` as encoded by ``$Car:``.
    """
    values = (vx, vy, omega, wheel_base, track_width)
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in values):
        raise ValueError('finite wheel geometry and twist required')
    if wheel_base <= 0 or track_width <= 0:
        raise ValueError('invalid wheel geometry')
    turn = omega * (wheel_base + track_width) / 2
    speeds = [vx - vy - turn, vx + vy + turn, vx + vy - turn, vx - vy + turn]
    return tuple(0 if abs(v) < 1e-9 else (1 if v > 0 else -1) for v in speeds)


def twist_for(direction, linear_limit, yaw_limit):
    """Map one of the six allowed directions to a bounded twist."""
    if direction not in DIRECTIONS:
        raise ValueError('bad_direction')
    table = {
        'forward': (linear_limit, 0., 0.),
        'backward': (-linear_limit, 0., 0.),
        'left': (0., linear_limit, 0.),
        'right': (0., -linear_limit, 0.),
        'turn_left': (0., 0., yaw_limit),
        'turn_right': (0., 0., -yaw_limit),
    }
    return table[direction]


class JogController:
    """Single-owner, latched, lease-bound jog controller."""

    def __init__(self, link_factory, *, clock=time.monotonic, journal=None,
                 hardware=False, wheel_base, track_width, max_speed,
                 linear_limit, yaw_limit, max_jog_s=MAX_JOG_S,
                 lease_timeout_s=.15, arm_timeout_s=.3):
        for name, value in (('wheel_base', wheel_base), ('track_width', track_width),
                            ('max_speed', max_speed)):
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be a positive finite number')
        if not 0 < max_speed <= 1.5:
            raise ValueError('max_speed must be within the protocol limit')
        for name, value, ceiling in (('linear_limit', linear_limit, MAX_LINEAR_LIMIT),
                                     ('yaw_limit', yaw_limit, MAX_YAW_LIMIT)):
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be a positive finite number')
            if value > ceiling:
                raise ValueError(f'{name} must not exceed the documented ceiling {ceiling}')
        for name, value, ceiling in (('max_jog_s', max_jog_s, 1.0),
                                     ('lease_timeout_s', lease_timeout_s, MAX_LEASE_S),
                                     ('arm_timeout_s', arm_timeout_s, 1.0)):
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be a positive finite number')
            if value > ceiling:
                raise ValueError(f'{name} must not exceed {ceiling}')

        self._link_factory = link_factory
        self.clock = clock
        self.journal = Path(journal) if journal else None
        self.hardware = bool(hardware)
        self.wheel_base = float(wheel_base)
        self.track_width = float(track_width)
        self.max_speed = float(max_speed)
        self.linear_limit = float(linear_limit)
        self.yaw_limit = float(yaw_limit)
        self.max_jog_s = float(max_jog_s)
        self.lease_timeout_s = float(lease_timeout_s)
        self.arm_timeout_s = float(arm_timeout_s)

        self._lock = threading.RLock()
        self._link = None
        self._owner = None
        self._grant = None
        self._locked = True
        self._unlock_confirmed = False
        self._last_stop_reason = None
        self._current_request = None
        self._current_direction = None
        self._current_twist = None
        self._jog_started_at = None
        self._last_keepalive_at = None
        self._arm_requested_at = None
        self._sequence = None
        self._seen_requests = set()
        self._expected_wheels = None
        self._closed = False

    # --- journal ------------------------------------------------------
    def _record(self, event, **fields):
        if self.journal is None:
            return
        row = dict(stamp=time.time(), event=event,
                   measured_wheel_speeds=None, **fields)
        try:
            self.journal.parent.mkdir(parents=True, exist_ok=True)
            with self.journal.open('a', encoding='utf-8') as handle:
                handle.write(json.dumps(row, ensure_ascii=False,
                                        allow_nan=False) + '\n')
        except OSError:
            # Evidence must never break the stop path.
            pass

    # --- link plumbing ------------------------------------------------
    def _ensure_link(self):
        if self._link is None:
            self._link = self._link_factory()
        return self._link

    def replace_link(self, link):
        with self._lock:
            self._link = link
            self._locked = True
            self._unlock_confirmed = False
            self._grant = None
            self._current_request = None

    def _stop_locked(self, reason, *, use_link=True):
        """Always called with the lock held. Stops at most once per latched state."""
        already = self._locked and self._last_stop_reason == reason
        self._locked = True
        self._unlock_confirmed = False
        self._grant = None
        self._current_request = None
        self._current_direction = None
        self._current_twist = None
        self._jog_started_at = None
        self._last_keepalive_at = None
        self._arm_requested_at = None
        self._sequence = None
        self._expected_wheels = None
        self._last_stop_reason = reason
        if already:
            return
        if use_link:
            link = self._link
            if link is not None:
                try:
                    link.stop()
                except OSError:
                    pass
        self._record('stopped', reason=reason)

    # --- session ------------------------------------------------------
    def session(self):
        """Issue a fresh owner token; any previous owner loses control."""
        with self._lock:
            if self._current_request is not None or not self._locked:
                self._stop_locked('session_taken')
            self._owner = secrets.token_hex(24)
            return self._owner

    def owner_valid(self, owner):
        with self._lock:
            return isinstance(owner, str) and owner is not None and owner == self._owner

    # --- unlock -------------------------------------------------------
    def unlock(self, *, tethered_confirmed, power_cutoff_confirmed, owner=None):
        """Explicitly request one bounded unlock. Returns a single-jog grant."""
        if tethered_confirmed is not True or power_cutoff_confirmed is not True:
            raise ValueError('the wheels must be off the ground, the frame secured '
                             'and a physical power cutoff available before unlocking')
        with self._lock:
            if owner is not None and not self.owner_valid(owner):
                raise ValueError('stale session')
            self._locked = False
            self._unlock_confirmed = False
            self._grant = secrets.token_hex(16)
            self._last_stop_reason = None
            # Replay detection outlives a single grant: a request id that was
            # already used must never be accepted again, even after re-unlock.
            self._record('unlock_requested', hardware_mode=self.hardware,
                         linear_limit=self.linear_limit, yaw_limit=self.yaw_limit)
            return self._grant

    # --- jog ----------------------------------------------------------
    def jog(self, *, grant, request_id, direction, sequence, phase, owner=None):
        """Start or keep alive one held-direction jog."""
        with self._lock:
            if owner is not None and not self.owner_valid(owner):
                return self._refuse('stale_session')
            if self._closed:
                return self._refuse('closed')
            if self._locked:
                return self._refuse('not_unlocked')
            if not isinstance(grant, str) or grant != self._grant:
                return self._refuse('bad_grant')
            if direction not in DIRECTIONS:
                return self._refuse('bad_direction')
            if not isinstance(request_id, str) or not 1 <= len(request_id) <= 100:
                return self._refuse('bad_request_id')
            if type(sequence) is not int or sequence < 1:
                return self._refuse('bad_sequence')
            if phase not in ('start', 'keepalive'):
                return self._refuse('bad_phase')

            if phase == 'start':
                if request_id in self._seen_requests:
                    return self._refuse('duplicate_request')
                if len(self._seen_requests) >= 512:
                    return self._refuse('request_budget_exhausted')
                self._seen_requests.add(request_id)
                self._current_request = request_id
                self._current_direction = direction
                self._sequence = sequence
                vx, vy, omega = twist_for(direction, self.linear_limit, self.yaw_limit)
                self._current_twist = (vx, vy, omega)
                self._expected_wheels = wheel_signs(vx, vy, omega, self.wheel_base,
                                                    self.track_width)
                self._jog_started_at = self.clock()
                self._last_keepalive_at = self._jog_started_at
                link = self._ensure_link()
                self._arm_requested_at = self.clock()
                try:
                    link.request_arm()
                except OSError:
                    self._stop_locked('serial_error')
                    return self._refuse('serial_error')
                self._record('jog_started', direction=direction,
                             request_id=request_id, sequence=sequence,
                             command=list(self._current_twist),
                             expected_wheel_signs=list(self._expected_wheels))
                # Motion is emitted only by tick(), after the reply is observed.
                return self._result(True, 'arming')

            # keepalive
            if request_id != self._current_request:
                return self._refuse('not_the_current_request')
            if direction != self._current_direction:
                return self._refuse('direction_changed')
            if self._sequence is not None and sequence <= self._sequence:
                return self._refuse('stale_sequence')
            self._sequence = sequence
            self._last_keepalive_at = self.clock()
            return self._result(True, 'keepalive')

    def _refuse(self, code):
        self._record('command_refused', reason=code)
        return self._result(False, code)

    def _result(self, accepted, code):
        return {'accepted': bool(accepted), 'error_code': None if accepted else code,
                'state': self.snapshot()}

    # --- periodic evaluation -----------------------------------------
    def tick(self):
        """Advance timers: arm confirmation, hold cap, lease expiry."""
        with self._lock:
            if self._closed or self._locked or self._current_request is None:
                return
            now = self.clock()
            link = self._link
            if link is None:
                self._stop_locked('serial_error', use_link=False)
                return

            # The shared MotionLink needs its own tick to drain the reply buffer
            # and to run its 20 Hz heartbeat. A background thread may also do
            # this, in which case ticking again is harmless.
            link_tick = getattr(link, 'tick', None)
            if callable(link_tick):
                try:
                    link_tick()
                except OSError:
                    self._stop_locked('serial_error')
                    return

            # 1) Wait for this jog's own arm acknowledgement.
            if not self._unlock_confirmed:
                if getattr(link, 'armed', False):
                    self._unlock_confirmed = True
                    self._record('unlock_confirmed', request_id=self._current_request)
                elif now - self._arm_requested_at > self.arm_timeout_s:
                    self._stop_locked('arm_timeout')
                    return
                else:
                    return          # still arming: no motion yet

            # 2) Hold cap (backend-owned timer).
            if now - self._jog_started_at > self.max_jog_s:
                self._stop_locked('hold_cap')
                return

            # 3) Keepalive lease.
            if now - self._last_keepalive_at > self.lease_timeout_s:
                self._stop_locked('lease_expired')
                return

            # 4) Emit the held command.
            try:
                link.submit_twist(*self._current_twist)
            except OSError:
                self._stop_locked('serial_error')
                return

    # --- stop ---------------------------------------------------------
    def release(self, reason='released'):
        with self._lock:
            self._stop_locked(reason)
            return self.snapshot()

    def stop(self, reason='operator'):
        return self.release(reason)

    def close(self):
        with self._lock:
            self._stop_locked('service_exit')
            self._closed = True
            if self._link is not None:
                try:
                    self._link.close()
                except OSError:
                    pass

    # --- reporting ----------------------------------------------------
    def snapshot(self):
        with self._lock:
            known = True
            measured = None
            # This project has no wheel-speed telemetry; report it as unknown.
            known = False
            return {
                'hardware_mode': self.hardware,
                'mode_label': 'real_tethered' if self.hardware else 'fake_serial',
                'locked': self._locked,
                'unlock_confirmed': self._unlock_confirmed,
                'current_request': self._current_request,
                'current_direction': self._current_direction,
                'wheel_commands': (list(self._current_twist)
                                   if self._current_twist else None),
                'expected_wheel_signs': (list(self._expected_wheels)
                                         if self._expected_wheels else None),
                'measured_wheel_speeds': measured,
                'measured_wheels_known': known,
                'last_stop_reason': self._last_stop_reason,
                'linear_limit': self.linear_limit,
                'yaw_limit': self.yaw_limit,
                'max_jog_s': self.max_jog_s,
                'lease_timeout_s': self.lease_timeout_s,
                'arm_timeout_s': self.arm_timeout_s,
                'closed': self._closed,
            }
