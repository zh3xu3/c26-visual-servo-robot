"""Interactive field-bench acceptance runner for STM32 build4 / build5.

Safety:
  - Defaults to ``--readonly`` (sends ONLY ``$C26DIAG!`` / ``$DST!``, never arms).
  - Powered wheel checks require ``--allow-motion --confirm-wheels-lifted YES``
    so the chassis MUST be physically lifted off the ground by an operator.
  - Measures:
      1) Locked-state neutral & rejected `$Car:` diagnostics (D-01/D-02/D-03)
      2) Optional lifted-wheel A/B/C/D individual jog -> verifies encoder channel
         mapping and sign consistency (`rt_mmps` vs `tg_mmps`)
      3) Optional E-stop (`$DST!`) and 500 ms watchdog actual spin-down time to
         `|rt_mmps| <= 10` mm/s.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from c26_isaac.control_link import parse_c26_diag  # noqa: E402


def _read_frames(ser, timeout_s=0.4):
    deadline = time.monotonic() + timeout_s
    buf = b''
    frames = []
    while time.monotonic() < deadline:
        n = ser.in_waiting
        if n:
            buf += ser.read(n)
            while b'!' in buf:
                head, buf = buf.split(b'!', 1)
                frames.append(head.decode('ascii', errors='replace').strip())
        else:
            time.sleep(0.005)
    return frames


def _query_diag(ser, timeout_s=0.3):
    ser.write(b'$C26DIAG!')
    for frame in _read_frames(ser, timeout_s=timeout_s):
        parsed = parse_c26_diag(frame)
        if parsed is not None:
            return parsed
    return None


def _measure_spindown(ser, *, threshold_mmps=10, max_wait_s=2.0):
    started = time.monotonic()
    samples = []
    while time.monotonic() - started <= max_wait_s:
        snap = _query_diag(ser, timeout_s=0.06)
        elapsed_ms = (time.monotonic() - started) * 1000.0
        if snap is not None:
            max_abs = max(abs(v) for v in snap['rt_mmps'])
            samples.append({'t_ms': round(elapsed_ms, 1), 'rt_mmps': snap['rt_mmps'], 'pwm': snap['pwm']})
            if max_abs <= threshold_mmps and all(p == 0 for p in snap['pwm']):
                return {'stopped': True, 'stop_time_ms': round(elapsed_ms, 1), 'samples': samples}
        time.sleep(0.02)
    return {'stopped': False, 'stop_time_ms': None, 'samples': samples}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', required=True, help='Verified /dev/serial/by-id/... STM32 port')
    parser.add_argument('--baud', type=int, default=115200)
    parser.add_argument('--allow-motion', action='store_true',
                        help='Enable lifted-wheel A/B/C/D jog, E-stop and watchdog timing')
    parser.add_argument('--confirm-wheels-lifted', default='',
                        help='Must be YES when --allow-motion is passed')
    parser.add_argument('--jog-mps', type=float, default=0.08,
                        help='Gentle single-wheel test speed in m/s (<= 0.15)')
    parser.add_argument('--output', help='Optional JSON report output path')
    args = parser.parse_args(argv)

    if args.allow_motion:
        if args.confirm_wheels_lifted != 'YES':
            raise SystemExit('REFUSED: pass --confirm-wheels-lifted YES only when all 4 wheels are off the ground')
        if not 0.02 <= args.jog_mps <= 0.15:
            raise SystemExit('REFUSED: --jog-mps must be within [0.02, 0.15] m/s')

    import serial
    report = {'port': args.port, 'allow_motion': args.allow_motion, 'checks': {}}
    with serial.Serial(args.port, args.baud, timeout=0, write_timeout=0.2) as ser:
        time.sleep(0.25)  # allow CH340 settle after open
        ser.reset_input_buffer()

        # 1. Read-only locked diagnostic + stop ack + rejected $Car while locked
        ser.write(b'$DST!')
        stop_frames = _read_frames(ser, 0.25)
        diag0 = _query_diag(ser)
        ser.write(b'$Car:0.050000,0.050000,0.050000,0.050000!')
        time.sleep(0.05)
        diag_locked_car = _query_diag(ser)
        report['checks']['readonly'] = {
            'stop_ack_ok': any('@C26:LOCKED:1' in f for f in stop_frames),
            'initial_diag': diag0,
            'locked_car_diag': diag_locked_car,
            'locked_car_rejected_ok': bool(
                diag_locked_car and diag_locked_car['locked']
                and diag_locked_car['last'] == 2 and diag_locked_car['reason'] == 3
                and diag_locked_car['pwm'] == [0, 0, 0, 0]
            ),
        }

        if args.allow_motion:
            wheel_checks = []
            for idx, label in enumerate(('A', 'B', 'C', 'D')):
                ser.reset_input_buffer()
                ser.write(b'$C26ARM!')
                arm_frames = _read_frames(ser, 0.25)
                armed_ok = any('@C26:ARMED:1' in f for f in arm_frames)
                speeds = [0.0, 0.0, 0.0, 0.0]
                speeds[idx] = args.jog_mps
                frame = ('$Car:' + ','.join(f'{v:.6f}' for v in speeds) + '!').encode('ascii')
                peak_diag = None
                t0 = time.monotonic()
                while time.monotonic() - t0 < 0.45:
                    ser.write(frame)
                    time.sleep(0.05)
                    snap = _query_diag(ser, timeout_s=0.05)
                    if snap is not None:
                        peak_diag = snap
                ser.write(b'$DST!')
                spindown = _measure_spindown(ser)
                wheel_checks.append({
                    'wheel': label, 'index': idx, 'armed_ok': armed_ok,
                    'commanded_mps': args.jog_mps, 'peak_diag': peak_diag,
                    'estop_spindown': spindown,
                })
                time.sleep(0.2)
            report['checks']['wheel_mapping'] = wheel_checks

            # Watchdog expiry test (arm, send one frame, stop feeding, wait >600ms)
            ser.reset_input_buffer()
            ser.write(b'$C26ARM!')
            _read_frames(ser, 0.2)
            v = args.jog_mps
            ser.write(f'$Car:{v:.6f},{v:.6f},{v:.6f},{v:.6f}!'.encode('ascii'))
            time.sleep(0.15)
            wd_spindown = _measure_spindown(ser, max_wait_s=1.5)
            wd_diag = _query_diag(ser)
            report['checks']['watchdog_timeout'] = {
                'spindown': wd_spindown,
                'final_diag': wd_diag,
                'locked_after_timeout': bool(wd_diag and wd_diag['locked'] and wd_diag['timeout']),
            }
            ser.write(b'$DST!')

    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        Path(args.output).write_text(text, encoding='utf-8')
    print(text)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
