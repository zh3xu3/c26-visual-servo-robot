"""C26 protocol v1. No device discovery, implicit arming, or measured feedback.

One owner per physical controller: share this link between chassis and arm.
All distances are metres, chassis speeds m/s and yaw rate rad/s.
"""
import math
import threading
import time


def wheel_speeds(vx, vy, omega, wheel_base, track_width, max_speed):
    values = (vx, vy, omega, wheel_base, track_width, max_speed)
    if any(v is None or not math.isfinite(v) for v in values):
        raise ValueError('explicit finite wheel geometry and speed limit required')
    if wheel_base <= 0 or track_width <= 0 or not 0 < max_speed <= 1.5:
        raise ValueError('invalid wheel geometry or protocol speed limit')
    turn = omega * (wheel_base + track_width) / 2
    speeds = [vx-vy-turn, vx+vy+turn, vx+vy-turn, vx-vy+turn]
    if not all(math.isfinite(v) for v in speeds):
        raise ValueError('wheel speed overflow')
    scale = max(1., max(abs(v) for v in speeds) / max_speed)
    return [v / scale for v in speeds]


def encode_wheels(speeds):
    speeds = list(speeds)
    if len(speeds) != 4 or any(not math.isfinite(v) or abs(v) > 1.5 for v in speeds):
        raise ValueError('expected four finite signed wheel speeds within protocol limit')
    return ('$Car:' + ','.join(f'{0 if v == 0 else v:.6f}' for v in speeds) + '!').encode('ascii')


def parse_c26_diag(frame):
    """Parse a read-only ``C26DIAG ...`` frame (without trailing ``!``).

    Returns a structured dict with ``rt_mps`` (four measured wheel speeds in m/s)
    or ``None`` if the frame is not a valid diagnostic reply. Never raises on
    hostile/truncated serial data.
    """
    if isinstance(frame, (bytes, bytearray)):
        try:
            text = frame.decode('ascii')
        except UnicodeDecodeError:
            return None
    elif isinstance(frame, str):
        text = frame
    else:
        return None
    text = text.strip()
    if text.endswith('!'):
        text = text[:-1]
    if not text.startswith('C26DIAG '):
        return None
    fields = {}
    for token in text.split()[1:]:
        if '=' not in token:
            return None
        key, value = token.split('=', 1)
        if not key or not value:
            return None
        fields[key] = value
    required = ('build', 'armed', 'locked', 'timeout', 'last', 'reason',
                'age_ms', 'commits', 'tg_mmps', 'rt_mmps', 'pwm')
    if any(k not in fields for k in required):
        return None

    def _int4(raw):
        parts = raw.split(',')
        if len(parts) != 4 or any(not p for p in parts):
            return None
        try:
            return [int(p) for p in parts]
        except ValueError:
            return None

    try:
        armed = int(fields['armed'])
        locked = int(fields['locked'])
        timeout = int(fields['timeout'])
        last = int(fields['last'])
        reason = int(fields['reason'])
        age_ms = int(fields['age_ms'])
        commits = int(fields['commits'])
    except ValueError:
        return None
    if armed not in (0, 1) or locked not in (0, 1) or timeout not in (0, 1):
        return None
    if age_ms < 0 or commits < 0:
        return None
    tg_mmps = _int4(fields['tg_mmps'])
    rt_mmps = _int4(fields['rt_mmps'])
    pwm = _int4(fields['pwm'])
    if tg_mmps is None or rt_mmps is None or pwm is None:
        return None
    return {
        'build': fields['build'],
        'armed': bool(armed),
        'locked': bool(locked),
        'timeout': bool(timeout),
        'last': last,
        'reason': reason,
        'age_ms': age_ms,
        'commits': commits,
        'tg_mmps': tg_mmps,
        'rt_mmps': rt_mmps,
        'rt_mps': [v / 1000.0 for v in rt_mmps],
        'pwm': pwm,
    }


class MotionLink:
    """Explicit arm handshake, 20Hz heartbeat, and 300ms upstream expiry.

    Wire must use nonblocking reads and a bounded write timeout. A write success
    means bytes accepted by the host transport, not movement or grasp success.
    """
    def __init__(self, wire, *, clock=time.monotonic, wheel_base=None,
                 track_width=None, max_speed=None, servo_config=None,
                 quiet_window_s=0.08):
        if type(quiet_window_s) not in (int, float) or not math.isfinite(quiet_window_s) \
                or quiet_window_s < 0.0:
            raise ValueError('quiet_window_s must be a non-negative finite number')
        self.wire, self.clock = wire, clock
        self.geometry = (wheel_base, track_width, max_speed)
        self.servo_config = servo_config
        self.quiet_window_s = float(quiet_window_s)
        self.armed = False
        self._pending = False
        self._updated = self.clock()
        self._last_sent = None
        self._desired = [0.]*4
        self._chassis_updated = None
        self._rx = b''
        self._targets = {}
        self._latest_diag = None
        self._diag_seq = 0
        self._servo_quiet_until = 0.0
        self.wire_tx_log = []
        self._lock = threading.RLock()
        self._exit = threading.Event()
        self._thread = None

    def _invalidate(self):
        self.armed = self._pending = False
        self._desired = [0.]*4
        self._chassis_updated = None
        self._rx = b''
        self._targets.clear()

    def _write(self, data):
        try:
            if self.wire.write(data) != len(data):
                raise OSError('partial protocol write')
            if len(self.wire_tx_log) >= 40:
                del self.wire_tx_log[:-39]
            self.wire_tx_log.append(data.decode('ascii', 'replace'))
            return True
        except (OSError, TimeoutError):
            self._invalidate()
            return False

    def request_arm(self):
        with self._lock:
            self._invalidate()
            try:
                self.wire.reset_input_buffer()
            except (OSError, AttributeError):
                return False
            self._pending = True
            self._updated = self.clock()
            if not self._write(b'$C26ARM!'):
                return False
            return True

    def stop(self):
        with self._lock:
            self._invalidate()
            return self._write(b'$DST!')

    def replace_wire(self, wire):
        with self._lock:
            self._invalidate()
            self.wire = wire

    def submit_twist(self, vx, vy, omega):
        with self._lock:
            if not self.armed:
                return False
            if self._expired(self.clock()):
                self.stop()
                return False
            try:
                desired = wheel_speeds(vx, vy, omega, *self.geometry)
            except (ValueError, TypeError):
                self.stop()
                raise ValueError('invalid or missing chassis configuration/input') from None
            self._desired = desired
            self._updated = self.clock()
            self._chassis_updated = self._updated
            return True

    def send_servos(self, targets, time_ms, *, bare_single=False, quiet_window_s=None):
        with self._lock:
            if not self.armed:
                raise ValueError('motion link is locked')
            if self._expired(self.clock()):
                self.stop()
                return False
            try:
                window_s = self.quiet_window_s if quiet_window_s is None else quiet_window_s
                if type(window_s) not in (int, float) or not math.isfinite(window_s) \
                        or window_s < 0.0:
                    raise ValueError('invalid servo quiet window')
                config = self.servo_config
                if not config or not isinstance(config.get('installation_id'), str) or not config['installation_id'].strip():
                    raise ValueError('installation identity required')
                channels = config['channels']
                if not targets or type(time_ms) is not int or not 1 <= time_ms <= 9999:
                    raise ValueError('invalid servo targets or duration')
                parts = []
                for channel, pwm in targets.items():
                    if type(channel) is not int or not 0 <= channel < 6 or channel not in channels:
                        raise ValueError('unconfigured servo channel')
                    low, high = channels[channel]
                    if type(pwm) is not int or not 500 <= low <= pwm <= high <= 2500:
                        raise ValueError('servo target outside installation limits')
                    parts.append(f'#{channel:03d}P{pwm:04d}T{time_ms:04d}!')
            except (KeyError, TypeError, ValueError):
                self.stop()
                raise ValueError('valid installation, channels and servo limits required') from None
            # When bare_single=True and only one servo is targeted, emit plain
            # #xxxPxxxxTxxxx! (identical to the verified 8095 wire format).
            wire_frame = parts[0] if (bare_single and len(parts) == 1) else ('{' + ''.join(parts) + '}')
            if not self._write(wire_frame.encode('ascii')):
                return False
            self._targets.update(targets)
            now = self.clock()
            self._updated = now
            if window_s > 0.0:
                # Hold periodic $Car: writes briefly so STM32 processes the servo
                # frame cleanly, whether it is a bare single-channel frame or a
                # grouped multi-servo {...} frame.
                self._servo_quiet_until = max(
                    self._servo_quiet_until, now + float(window_s))
            return True

    def request_diag(self):
        """Send read-only ``$C26DIAG!`` query; never arms or feeds the motor watchdog."""
        with self._lock:
            return self._write(b'$C26DIAG!')

    def latest_diag(self):
        """Return a copy of the latest parsed ``$C26DIAG!`` snapshot, or None."""
        with self._lock:
            if self._latest_diag is None:
                return None
            snap = dict(self._latest_diag)
            snap['age_s'] = max(0.0, self.clock() - snap['captured_at'])
            return snap

    def wheel_feedback(self):
        """Return measured wheel speeds in ``PostZeroStopGate`` schema, or None."""
        with self._lock:
            if self._latest_diag is None:
                return None
            snap = self._latest_diag
            return {
                'captured_at': snap['captured_at'],
                'wheel_speeds': list(snap['rt_mps']),
                'age_s': max(0.0, self.clock() - snap['captured_at']),
                'seq': snap['seq'],
                'clock': 'monotonic',
                'build': snap['build'],
                'armed': snap['armed'],
                'locked': snap['locked'],
                'pwm': list(snap['pwm']),
            }

    def feedback(self):
        with self._lock:
            return {'armed': self.armed, 'command_targets': dict(self._targets),
                    'measured_positions': None, 'grasp_verified': None,
                    'wheel_feedback': self.wheel_feedback()}

    def _expired(self, now):
        return ((self.armed or self._pending) and now-self._updated > .300) or (
            self.armed and any(self._desired) and self._chassis_updated is not None
            and now-self._chassis_updated > .300)

    def tick(self):
        with self._lock:
            now = self.clock()
            # Expiry takes precedence over late acknowledgements.
            if self._expired(now):
                self.stop()
                return
            try:
                n = min(self.wire.in_waiting, 256)
                if n:
                    self._rx = (self._rx + self.wire.read(n))[-512:]
                while b'!' in self._rx:
                    frame, self._rx = self._rx.split(b'!', 1)
                    if self._pending and frame == b'@C26:ARMED:1':
                        self._pending = False
                        self.armed = True
                        self._updated = now
                        self._last_sent = None
                    elif frame == b'@C26:LOCKED:1':
                        self._invalidate()
                    elif frame.startswith(b'C26DIAG '):
                        parsed = parse_c26_diag(frame)
                        if parsed is not None:
                            self._diag_seq += 1
                            parsed['captured_at'] = now
                            parsed['seq'] = self._diag_seq
                            self._latest_diag = parsed
            except (OSError, TimeoutError):
                self._invalidate()
                return
            if self.armed and now >= self._servo_quiet_until and (self._last_sent is None or now-self._last_sent >= .049):
                if self._write(encode_wheels(self._desired)):
                    self._last_sent = now

    def start(self):
        if self._thread is not None:
            return
        def run():
            while not self._exit.wait(.05):
                self.tick()
        self._thread = threading.Thread(target=run, daemon=True, name='c26-safe-link')
        self._thread.start()

    def close(self):
        self._exit.set()
        if self._thread is not None:
            self._thread.join(timeout=.3)
        self.stop()


def open_link(port, *, baud=115200, **kwargs):
    """Call only after device identity is checked. Never selects a default port."""
    if not isinstance(port, str) or not port.strip():
        raise ValueError('explicit verified controller port required')
    import serial
    wire = serial.Serial(port, baud, timeout=0, write_timeout=.1)
    link = MotionLink(wire, **kwargs)
    link.start()
    return link
