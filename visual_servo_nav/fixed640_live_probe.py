"""Source-only live probe for a fixed-VGA producer. No motion, no serial.

The Pi RED run asked a fixed-VGA source for frames as fast as the loop could and
got 1 accepted / 23 rejected because the producer had not replaced the frame
yet. This probe reproduces exactly that access pattern with no sleep between
grabs: a correctly paced source should accept every attempt at the producer's
own frame rate.

Usage (read-only HTTP GETs against a producer you control):

    python -B -m visual_servo_nav.fixed640_live_probe \
        --base-url http://127.0.0.1:8092 --frames 92

Prints one JSON object. It never opens a serial port, starts a service or
commands motion.
"""
import argparse
import json
import time

from .sources import FixedVgaFrameSource


def probe(source, attempts):
    """Grab ``attempts`` times with no inter-grab sleep and summarise."""
    if type(attempts) is not int or attempts < 1:
        raise ValueError('attempts must be a positive integer')
    accepted = 0
    ids = []
    errors = {}
    for _ in range(attempts):
        try:
            frame = source.grab()
        except Exception as exc:              # noqa: BLE001 - report, don't hide
            key = str(exc) or exc.__class__.__name__
            errors[key] = errors.get(key, 0) + 1
            continue
        accepted += 1
        ids.append(frame['frame_id'])
    return {
        'attempts': attempts,
        'accepted': accepted,
        'unique_ids': len(set(ids)),
        'first_id': ids[0] if ids else None,
        'last_id': ids[-1] if ids else None,
        'errors': errors,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--base-url', default='http://127.0.0.1:8092')
    parser.add_argument('--frames', type=int, default=92)
    parser.add_argument('--rotation', type=int, choices=(0, 180), default=180)
    parser.add_argument('--timeout', type=float, default=.5)
    parser.add_argument('--frame-wait', type=float, default=None,
                        help='bounded wait for a new identity (default 0.25 s)')
    args = parser.parse_args(argv)

    source = FixedVgaFrameSource(
        base=args.base_url, expected_rotation=args.rotation,
        timeout=args.timeout, frame_wait_s=args.frame_wait)
    started = time.monotonic()
    summary = probe(source, args.frames)
    summary['elapsed_s'] = round(time.monotonic() - started, 3)
    summary['fps'] = round(summary['accepted'] / max(summary['elapsed_s'], 1e-9), 1)
    summary['motion_enabled'] = False
    summary['serial_opened'] = False
    print(json.dumps(summary, allow_nan=False))
    return 0 if summary['accepted'] == summary['attempts'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
