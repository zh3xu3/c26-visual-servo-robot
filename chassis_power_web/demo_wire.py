"""Fake serial wire for the chassis power test.

Behaves like the STM32 controller for the two frames this page needs: it
acknowledges ``$C26ARM!`` with ``@C26:ARMED:1!`` and ``$DST!`` /
``$C26STATUS!`` with ``@C26:LOCKED:1!``, and it records every wheel frame so a
test can prove that nothing non-zero was written while locked.

It never touches a real device and never reports measured wheel speed, because
the protocol has none.
"""
import threading

ARM = b'$C26ARM!'
STATUS = b'$C26STATUS!'
STOP = b'$DST!'
WHEEL_PREFIX = b'$Car:'


class DemoWire:
    """In-memory wire satisfying the ``MotionLink`` wire protocol."""

    def __init__(self):
        self._rx = b''
        self._lock = threading.RLock()
        self.wheel_frames = []
        self.received = []
        self.closed = False
        self.arm_count = 0
        self.stop_count = 0

    # --- MotionLink wire contract ---------------------------------------
    @property
    def in_waiting(self):
        with self._lock:
            return len(self._rx)

    def read(self, count):
        with self._lock:
            data, self._rx = self._rx[:count], self._rx[count:]
            return data

    def write(self, data):
        with self._lock:
            self.received.append(bytes(data))
            if data == ARM:
                self.arm_count += 1
                self._rx += b'@C26:ARMED:1!'
            elif data in (STOP, STATUS):
                self.stop_count += 1 if data == STOP else 0
                self._rx += b'@C26:LOCKED:1!'
            elif data.startswith(WHEEL_PREFIX):
                self.wheel_frames.append(bytes(data))
            return len(data)

    def reset_input_buffer(self):
        with self._lock:
            self._rx = b''

    def flush(self):
        return None

    def close(self):
        self.closed = True

    # --- evidence helpers ----------------------------------------------
    def non_zero_wheel_frames(self):
        """Every wheel frame that asked any wheel to move."""
        moving = []
        for frame in self.wheel_frames:
            body = frame[len(WHEEL_PREFIX):-1].decode('ascii', 'replace')
            values = [part for part in body.split(',') if part]
            if any(abs(float(value)) > 1e-9 for value in values if value):
                moving.append(frame)
        return moving


def fake_link_factory(wires=None):
    """Build a factory that hands out one DemoWire-backed link per call."""
    from c26_isaac.control_link import MotionLink

    created = wires if wires is not None else []

    def factory():
        wire = DemoWire()
        link = MotionLink(wire, wheel_base=.225, track_width=.205, max_speed=.3)
        created.append((wire, link))
        return link

    factory.wires = created
    return factory
