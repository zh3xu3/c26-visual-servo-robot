"""Persistent STM32 serial session for the supervised C26 arm station (8095).

This module owns the single long-lived ``$C26ARM!`` session so repeated slider
moves never reset the CH340 bridge or trigger a mid-move ``#255PDST!``.  The
safety contract is implemented here, not in the UI:

  * every move is bracketed by ``$C26STATUS!`` -> (re-arm) -> ``#xxxPxxxxTxxxx!``
    frames -> zero-wheel ``$Car:0,0,0,0!`` frames, paced at >= 100 ms per servo
    frame so the 4-slot STM32 UART queue can never overflow during ``OLED_CLS()``;
  * a 20 Hz zero-wheel keepalive feeds the 500 ms chassis watchdog while the
    session is armed;
  * ``$DST!`` is the only stop latch (idle timeout, serial write error, Esc);
  * ID 4 (``wrist_roll``) is permanently broken hardware and is rejected
    structurally, before any byte can reach the port.

No hardware is opened unless the caller explicitly unlocks with the onsite
safety acknowledgement.  The demo wire keeps the whole contract testable on a
developer machine without a serial port.
"""
from __future__ import annotations

import os
import re
import secrets
import threading
import time

EXPECTED_STM32_PORT = '/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0'

ARM_FRAME = b'$C26ARM!'
STOP_FRAME = b'$DST!'
STATUS_FRAME = b'$C26STATUS!'
DIAG_FRAME = b'$C26DIAG!'
ZERO_WHEEL_FRAME = b'$Car:0.000000,0.000000,0.000000,0.000000!'

ARMED_REPLY = b'@C26:ARMED:1!'
LOCKED_REPLY = b'@C26:LOCKED:1!'
DIAG_END = b'!'

#: 20 Hz zero-wheel heartbeat: five frames per 500 ms chassis-watchdog window.
KEEPALIVE_INTERVAL_S = 0.05
#: STM32 UART queue is only 4 deep -> keep at least 100 ms between servo frames.
SERVO_FRAME_TICK_S = 0.10

#: Broken wrist-roll channel: structurally disabled, never receives a PWM.
DISABLED_CHANNEL = 4
LIVE_AXIS_CHANNELS = (0, 1, 2, 3)
GRIPPER_CHANNEL = 5
ALLOWED_MOTION_CHANNELS = LIVE_AXIS_CHANNELS + (GRIPPER_CHANNEL,)
PWM_ABS_MIN, PWM_ABS_MAX = 500, 2500

_SERVO_FRAME_RE = re.compile(r'^#(\d{3})P(\d{4})T(\d{4})!$')


class DemoSerialWire:
    """In-memory STM32 protocol emulator for dry-run / unit testing."""

    def __init__(self):
        self.rx = b''
        self.frames = []
        self.closed = False
        self.armed = False

    def write(self, data):
        self.frames.append(bytes(data))
        if data == ARM_FRAME:
            self.armed = True
            self.rx += b'@C26:ARMED:1!'
        elif data == STOP_FRAME:
            self.armed = False
            self.rx += b'@C26:LOCKED:1!'
        elif data == STATUS_FRAME:
            self.rx += b'@C26:ARMED:1!' if self.armed else b'@C26:LOCKED:1!'
        elif data == DIAG_FRAME:
            self.rx += f'@C26:DIAG:build=demo,armed={1 if self.armed else 0},reason=0,frames=0,age_ms=0,enc=0,0,0,0!'.encode('ascii')
        return len(data)

    def read(self, n):
        chunk, self.rx = self.rx[:n], self.rx[n:]
        return chunk

    def reset_input_buffer(self):
        self.rx = b''

    def close(self):
        self.closed = True


def real_hardware_opener(port):
    """Return a callable opening the one operator-verified STM32 USB serial path."""
    if port != EXPECTED_STM32_PORT:
        raise ValueError(f'必须使用已核对的 STM32 串口路径: {EXPECTED_STM32_PORT}')

    def open_wire():
        import serial
        # Disable HUPCL before opening where possible to minimize CH340 DTR/RTS reset glitches
        try:
            import termios
            fd = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
            try:
                attrs = termios.tcgetattr(fd)
                attrs[2] = attrs[2] & ~termios.HUPCL
                termios.tcsetattr(fd, termios.TCSANOW, attrs)
            finally:
                os.close(fd)
        except Exception:  # noqa: BLE001
            pass
        w = serial.Serial(port=None, baudrate=115200, timeout=0.02, write_timeout=0.2, exclusive=True)
        w.dtr = False
        w.rts = False
        w.port = port
        w.open()
        return w

    return open_wire


def format_servo_frame(channel, pwm, duration_ms):
    """Build one ZX bus-servo frame: ``#<ch 3d>P<pwm 4d>T<dur 4d>!``."""
    return f'#{int(channel):03d}P{int(pwm):04d}T{int(duration_ms):04d}!'


def assert_motion_channel(channel, *, context='运动指令'):
    """Structurally refuse ID 4 and every channel outside the live 4+1 axis set."""
    ch = int(channel)
    if ch == DISABLED_CHANNEL:
        raise RuntimeError(
            f'内部安全错误：ID 4 (wrist_roll) 已永久禁用，绝不允许出现在{context}中')
    if ch not in ALLOWED_MOTION_CHANNELS:
        raise RuntimeError(f'{context}只允许 ID 0–3 与夹爪 ID 5，收到 ID {ch}')
    return ch


def read_reply(wire, expected, timeout_s=0.35):
    """Read until ``expected`` appears or the timeout elapses; never raises."""
    buf = b''
    end = time.monotonic() + timeout_s
    while time.monotonic() < end and len(buf) < 512:
        chunk = wire.read(128)
        if chunk:
            buf += chunk
            if expected in buf:
                return True, buf.decode('ascii', 'replace')
        else:
            time.sleep(0.005)
    return (expected in buf), buf.decode('ascii', 'replace')


def expect_reply(wire, expected, timeout_s=0.35):
    """Boolean variant of :func:`read_reply` for handshake checks."""
    ok, _ = read_reply(wire, expected, timeout_s=timeout_s)
    return ok


class SerialSession:
    """One persistent, armed STM32 wire plus the 20 Hz zero-wheel heartbeat.

    The controller supplies the shared state/wire locks and a command logger, so
    session state (``unlocked``/``unlock_token``/``status_msg``) is observable
    through the exact same snapshot as the rest of the station.
    """

    def __init__(self, open_wire, *, hardware=False, sleep_fn=time.sleep,
                 log_cmd=None, state_lock=None, wire_lock=None,
                 idle_timeout_s=600.0):
        if not callable(open_wire):
            raise ValueError('open_wire must be callable')
        self._open_wire = open_wire
        self.hardware = bool(hardware)
        self._sleep = sleep_fn
        self._log = log_cmd if log_cmd is not None else (lambda _msg: None)
        self._state_lock = state_lock or threading.RLock()
        self._wire_lock = wire_lock or threading.RLock()
        self.idle_timeout_s = float(idle_timeout_s)
        self._hb_stop = threading.Event()
        self._hb_thread = None
        self._active_wire = None
        self._last_activity = 0.0
        self.unlocked = False
        self.unlock_token = None
        self.status_msg = '已锁定（未打开串口，未发送任何舵机指令）'

    # --- state helpers --------------------------------------------------
    @property
    def active_wire(self):
        return self._active_wire

    def touch(self):
        """Record operator activity so the idle timeout restarts."""
        with self._state_lock:
            self._last_activity = time.monotonic()

    def _lock_now(self, message):
        with self._state_lock:
            self.unlocked = False
            self.unlock_token = None
            self.status_msg = message
        self._log(message)

    # --- wire lifetime --------------------------------------------------
    def close(self, *, send_stop=True):
        """Stop the heartbeat and close the wire, optionally latching ``$DST!``."""
        self._hb_stop.set()
        thread = self._hb_thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=0.5)
        self._hb_thread = None
        with self._wire_lock:
            wire = self._active_wire
            self._active_wire = None
            if wire is not None:
                try:
                    if send_stop:
                        wire.write(STOP_FRAME)
                except OSError:
                    pass
                try:
                    wire.close()
                except Exception:  # noqa: BLE001
                    pass

    def read_diag(self):
        """Read-only ``$C26DIAG!`` query without arming or moving anything."""
        with self._wire_lock:
            if self._active_wire is not None:
                wire = self._active_wire
                if hasattr(wire, 'reset_input_buffer'):
                    wire.reset_input_buffer()
                wire.write(DIAG_FRAME)
                _, raw = read_reply(wire, DIAG_END, timeout_s=0.45)
                if self.unlocked:
                    wire.write(ZERO_WHEEL_FRAME)
            else:
                wire = self._open_wire()
                try:
                    if self.hardware:
                        self._sleep(0.35)
                    if hasattr(wire, 'reset_input_buffer'):
                        wire.reset_input_buffer()
                    wire.write(DIAG_FRAME)
                    _, raw = read_reply(wire, DIAG_END, timeout_s=0.45)
                finally:
                    try:
                        wire.close()
                    except Exception:  # noqa: BLE001
                        pass
        clean = raw.strip() or '(empty)'
        self._log(f'DIAG -> {clean}')
        return clean

    def unlock(self, *, onsite_confirmed):
        """Open one persistent session and arm STM32 once ($C26STATUS! -> $C26ARM!)."""
        if onsite_confirmed is not True:
            raise ValueError('必须勾选“已确认机械臂周围无碰撞且现场有人监护”才能解锁')
        # Open one persistent serial session and arm STM32 once so repeated slider
        # adjustments never reset the MCU via CH340 or trigger mid-move #255PDST!
        self.close(send_stop=False)
        wire = self._open_wire()
        try:
            if self.hardware:
                # Allow STM32 boot settle if CH340 toggled RTS once on initial open
                self._sleep(0.35)
            if hasattr(wire, 'reset_input_buffer'):
                wire.reset_input_buffer()
            wire.write(STATUS_FRAME)
            if not expect_reply(wire, LOCKED_REPLY, timeout_s=0.45):
                wire.write(STOP_FRAME)
                if not expect_reply(wire, LOCKED_REPLY, timeout_s=0.45):
                    raise RuntimeError('未收到 STM32 @C26:LOCKED:1! 回执，请检查 USB 连接与电源')
            wire.write(ARM_FRAME)
            if not expect_reply(wire, ARMED_REPLY, timeout_s=0.45):
                raise RuntimeError('STM32 拒绝解锁（未收到 @C26:ARMED:1!）')
            wire.write(ZERO_WHEEL_FRAME)
        except Exception:
            try:
                wire.close()
            except Exception:  # noqa: BLE001
                pass
            raise

        with self._state_lock:
            with self._wire_lock:
                self._active_wire = wire
            self.unlocked = True
            self.unlock_token = secrets.token_hex(16)
            self._last_activity = time.monotonic()
            self.status_msg = '已解锁持续会话（20 Hz 零轮速保活，可连续多次调姿；空闲 10 分钟自动回锁）'
        self._log('UNLOCK -> $C26ARM! OK (persistent session)')
        self._start_keepalive()
        return {'unlocked': True, 'unlock_token': self.unlock_token, 'status': self.status_msg}

    def estop(self):
        """Latch ``$DST!`` on the active (or a fresh) wire and lock immediately."""
        with self._state_lock:
            self.unlocked = False
            self.unlock_token = None
            self.status_msg = '已急停锁停 ($DST!)；请确认安全后重新解锁'
            had_wire = self._active_wire is not None
        self._log('ESTOP -> $DST! locked')
        self.close(send_stop=True)
        if not had_wire:
            try:
                wire = self._open_wire()
                try:
                    wire.write(STOP_FRAME)
                finally:
                    wire.close()
            except Exception:  # noqa: BLE001
                pass

    # --- servo frames ---------------------------------------------------
    def send_servo_frames(self, frames):
        """Send validated ``#xxxPxxxxTxxxx!`` frames over the armed session.

        Frames are re-parsed here so a transport-level bug can never smuggle an
        ID 4 / out-of-envelope command onto the wire, and consecutive frames are
        paced at >= 100 ms (hardware mode) with zero-wheel frames in between.
        """
        parts = []
        for frame in frames:
            text = str(frame)
            match = _SERVO_FRAME_RE.match(text)
            if match is None:
                raise ValueError(f'invalid servo frame: {text!r}')
            assert_motion_channel(int(match.group(1)), context='串口舵机指令')
            parts.append(text)
        if not parts:
            raise ValueError('at least one servo frame is required')
        self.touch()
        with self._wire_lock:
            wire = self._active_wire
            if wire is None:
                raise RuntimeError('串口会话已断开，请重新点击“解锁舵机控制”')
            if hasattr(wire, 'reset_input_buffer'):
                wire.reset_input_buffer()
            # Verify STM32 is still armed; if the watchdog ever elapsed, re-arm seamlessly
            wire.write(STATUS_FRAME)
            ok_status, raw_status = read_reply(wire, ARMED_REPLY, timeout_s=0.40)
            if not ok_status:
                self._log(f'STATUS not armed (got {raw_status!r}) -> re-arming $C26ARM!')
                wire.write(ARM_FRAME)
                ok_arm, raw_arm = read_reply(wire, ARMED_REPLY, timeout_s=0.45)
                if not ok_arm:
                    raise RuntimeError(
                        f'STM32 未处于解锁状态 (reply={raw_arm!r})，请检查串口并重新解锁')
            wire.write(ZERO_WHEEL_FRAME)
            if self.hardware:
                self._sleep(0.08)
            for index, part in enumerate(parts):
                wire.write(part.encode('ascii'))
                if self.hardware and index + 1 < len(parts):
                    # >= 100 ms so STM32 4-slot uart_queue never overflows during OLED_CLS()!
                    self._sleep(SERVO_FRAME_TICK_S)
                    if (index + 1) % 2 == 0:
                        wire.write(ZERO_WHEEL_FRAME)
                        self._sleep(0.05)
        self.touch()

    # --- heartbeat ------------------------------------------------------
    def _start_keepalive(self):
        self._hb_stop.clear()

        def _loop():
            while not self._hb_stop.wait(KEEPALIVE_INTERVAL_S):
                with self._state_lock:
                    if not self.unlocked:
                        break
                    if (time.monotonic() - self._last_activity) > self.idle_timeout_s:
                        self.unlocked = False
                        self.unlock_token = None
                        self.status_msg = (
                            f'空闲超过 {int(self.idle_timeout_s)} 秒已自动锁定 ($DST!)；'
                            '重新解锁后可继续调姿')
                        self._log('idle timeout -> $DST! locked')
                        self._hb_stop.set()
                        with self._wire_lock:
                            wire = self._active_wire
                            self._active_wire = None
                            if wire is not None:
                                try:
                                    wire.write(STOP_FRAME)
                                    wire.close()
                                except Exception:  # noqa: BLE001
                                    pass
                        break
                with self._wire_lock:
                    wire = self._active_wire
                    if wire is None:
                        break
                    try:
                        wire.write(ZERO_WHEEL_FRAME)
                    except OSError:
                        self._hb_stop.set()
                        with self._state_lock:
                            self.unlocked = False
                            self.unlock_token = None
                            self.status_msg = '串口写入异常，已自动锁定'
                            self._log('serial write error -> locked')
                        break

        self._hb_thread = threading.Thread(target=_loop, daemon=True, name='c26-arm-keepalive')
        self._hb_thread.start()
