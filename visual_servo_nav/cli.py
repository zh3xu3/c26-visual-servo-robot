"""Command line entry point for monocular visual-servo navigation.

Dry run is the default. Arming needs ``--armed`` *and* ``--port`` *and* a
config with ``calibrated: true``; any one missing keeps the chassis locked.
"""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

from .config import load_config, parse_config
from .pipeline import DetectorBridge, TraceWriter, load_detector, open_source
from .runner import ServoSession
from .sources import decode_rgb

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / 'visual_servo_config.json'
WHEEL_BASE, TRACK_WIDTH, MAX_SPEED = .225, .205, .3
ARM_CONFIRM_TIMEOUT_S = .5
ARM_POLL_S = .02


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', default=str(DEFAULT_CONFIG))
    parser.add_argument('--runtime', help='runtime.json for the frozen detector')
    parser.add_argument('--color', choices=('red', 'blue'))
    parser.add_argument('--source', choices=('http', 'replay'), default='http')
    parser.add_argument('--replay-dir', help='image directory for --source replay')
    parser.add_argument('--base-url', default='http://127.0.0.1:8092')
    parser.add_argument('--fps', type=float, default=10.,
                        help='loop period for --source http (default 10 Hz)')
    parser.add_argument('--max-frames', type=int,
                        help='stop after N frames; required for replay')
    parser.add_argument('--log-dir', help='directory receiving trace.jsonl and frames')
    parser.add_argument('--save-frames', action='store_true',
                        help='write each processed frame as PNG into --log-dir')
    parser.add_argument('--dry-run', dest='dry_run', action='store_true', default=True)
    parser.add_argument('--armed', dest='dry_run', action='store_false')
    parser.add_argument('--port', help='verified /dev/serial/by-id controller path')
    parser.add_argument('--lidar', action='store_true',
                        help='read front range from an injected LiDAR callback')
    return parser


def _guard_arming(args, config):
    if args.dry_run:
        return False
    if not args.port or not str(args.port).strip():
        raise SystemExit('refusing to arm without --port <verified-by-id path>')
    if not config.calibrated:
        raise SystemExit('refusing to arm: config is not calibrated')
    return True


def _make_link(port):
    from c26_isaac.control_link import open_link
    return open_link(port, wheel_base=WHEEL_BASE, track_width=TRACK_WIDTH,
                     max_speed=MAX_SPEED)


def _wait_for_arm(link, *, timeout_s=ARM_CONFIRM_TIMEOUT_S, poll_s=ARM_POLL_S):
    if not link.request_arm():
        link.stop()
        raise SystemExit('arm handshake was not accepted by the controller')
    deadline = time.monotonic() + timeout_s
    while not getattr(link, 'armed', False):
        if time.monotonic() >= deadline:
            link.stop()
            raise SystemExit('controller did not confirm @C26:ARMED:1 within timeout')
        time.sleep(min(poll_s, max(0., deadline - time.monotonic())))


def _annotate(rgb, detections, row):
    import cv2
    canvas = rgb.copy()
    for item in detections['accepted']:
        x, y, w, h = [int(round(v)) for v in item['box_xywh']]
        cv2.rectangle(canvas, (x, y), (x + w - 1, y + h - 1), (0, 255, 0), 1)
    cv2.line(canvas, (0, int(row.get('y_bottom') or 0)),
             (319, int(row.get('y_bottom') or 0)), (0, 200, 255), 1)
    cv2.putText(canvas, f"{row['state']} ex={row.get('err_x')} ey={row.get('err_y')}",
                (4, 14), cv2.FONT_HERSHEY_SIMPLEX, .4, (255, 255, 255), 1)
    return canvas


def run(args):
    config = load_config(args.config)
    if args.color:
        payload = config.as_dict()
        payload['color'] = args.color
        # Re-validate in memory through the same gate without writing to cwd.
        config = parse_config(payload, source_path=config.source_path)

    if args.lidar:
        raise SystemExit('refusing --lidar: no live LiDAR source is wired in standalone CLI')

    armed = _guard_arming(args, config)
    detector = DetectorBridge(load_detector(args.runtime)) if args.runtime else None
    if detector is None:
        raise SystemExit('--runtime runtime.json is required to detect blocks')

    source = open_source(args.source, base=args.base_url,
                         directory=args.replay_dir,
                         expected_rotation=config.rotation_degrees)
    link = _make_link(args.port) if armed else None
    trace = TraceWriter(Path(args.log_dir) / 'trace.jsonl') if args.log_dir else None
    session = ServoSession(config, link, motion_enabled=armed, emit=trace)

    frames_dir = None
    if args.save_frames and args.log_dir:
        frames_dir = Path(args.log_dir) / 'frames'
        frames_dir.mkdir(parents=True, exist_ok=True)

    processed = 0
    try:
        if armed and link is not None:
            _wait_for_arm(link)
        while args.max_frames is None or processed < args.max_frames:
            started = time.monotonic()
            frame_time = (processed * (1. / max(args.fps, .1))
                          if args.source == 'replay' else started)
            if armed and link is not None and not getattr(link, 'armed', False):
                session.record_fault('link_disarmed', now=frame_time)
                break
            try:
                captured = source.grab()
                if captured is None:
                    break
                rgb = decode_rgb(captured['jpeg'])
                detections = detector.detect(rgb)
            except (ValueError, OSError):
                session.record_fault('source_error', now=frame_time)
                break
            frame = {'captured_at': frame_time,
                     'age_s': float(captured.get('age_s', 0.)),
                     'detections': detections}
            row = session.update(frame)
            processed += 1
            if frames_dir is not None:
                import cv2
                cv2.imwrite(str(frames_dir / f'frame-{processed:05d}.png'),
                            cv2.cvtColor(_annotate(rgb, detections, row), cv2.COLOR_RGB2BGR))
            if row['state'] in ('ARRIVED', 'FAULT_STOP'):
                break
            if args.source == 'http':
                time.sleep(max(0., 1. / max(args.fps, .1) - (time.monotonic() - started)))
    finally:
        if trace is not None:
            trace.close()
        if link is not None:
            link.close()
    return processed, session


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        processed, session = run(args)
    except (ValueError, SystemExit) as exc:
        print(json.dumps({'status': 'refused', 'error': str(exc)}), file=sys.stderr)
        return 2
    print(json.dumps({'status': 'finished', 'frames': processed,
                      'latched': session.latched, 'stop_reason': session.stop_reason,
                      'motion_enabled': session.motion_enabled}, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
