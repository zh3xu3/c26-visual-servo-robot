"""End-to-end offline replay through the frozen detector.

Runs the real ``model.onnx`` (SHA-256 pinned by its runtime.json) over recorded
320x240 frames, feeds accepted boxes into ``ServoSession`` in dry-run mode, and
records the twists the controller *would* send. No serial port is opened, no
camera is used, and no motion command leaves this process.

The template config ships with ``calibrated: false``, so ``motion_enabled`` is
false here by construction: the arming gate refuses anything else.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from visual_servo_nav import config as config_module            # noqa: E402
from visual_servo_nav.pipeline import DetectorBridge, TraceWriter, load_detector  # noqa: E402
from visual_servo_nav.runner import ServoSession                # noqa: E402
from visual_servo_nav.sources import ReplayFrameSource, decode_rgb  # noqa: E402


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--runtime', required=True)
    parser.add_argument('--frames', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args(argv)

    out = Path(args.output)
    if out.exists():
        raise SystemExit(f'refusing to overwrite {out}')
    out.mkdir(parents=True)

    config = config_module.load_config(args.config)
    detector = DetectorBridge(load_detector(args.runtime))
    source = ReplayFrameSource(args.frames)
    trace_path = out / 'trace.jsonl'
    writer = TraceWriter(trace_path)
    session = ServoSession(config, None, motion_enabled=False, emit=writer)

    processed = 0
    while True:
        captured = source.grab()
        if captured is None:
            break
        rgb = decode_rgb(captured['jpeg'])
        detections = detector.detect(rgb)
        frame = {'captured_at': processed * .1, 'age_s': 0., 'detections': detections}
        row = session.update(frame)
        processed += 1
        if row['state'] in ('ARRIVED', 'FAULT_STOP'):
            break
    writer.close()

    rows = [json.loads(line) for line in trace_path.read_text(encoding='utf-8').splitlines()]
    twists = [[r['vx'], r['vy'], r['omega']] for r in rows if r['target_visible']]
    report = {
        'scope': 'offline replay on recorded frames; no camera, no serial port, no motion',
        'motion_enabled': False,
        'hardware_qualified': False,
        'pi_arm64_verified': False,
        'color': config.color,
        'config_sha256': sha256(args.config),
        'runtime_sha256': sha256(args.runtime),
        'model_sha256': detector.detector.sha256,
        'frame_count': processed,
        'final_state': 'ARRIVED' if session.stop_reason == 'arrived' else (
            'FAULT_STOP' if session.latched else 'INCOMPLETE'),
        'stop_reason': session.stop_reason,
        'latched': session.latched,
        'commanded_twists': len(twists),
        'non_zero_twists': sum(1 for t in twists if any(t)),
        'max_abs_twist': [max((abs(t[i]) for t in twists), default=0.) for i in range(3)],
        'limit_violations': {
            'vx': sum(1 for t in twists if not -.04 <= t[0] <= config.max_vx),
            'vy': sum(1 for t in twists if abs(t[1]) > config.max_vy),
            'omega': sum(1 for t in twists if abs(t[2]) > config.max_omega),
        },
        'states_seen': sorted({r['state'] for r in rows}),
        'rows': len(rows),
    }
    (out / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
