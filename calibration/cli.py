"""Versioned, offline calibration workflow: python -m calibration.cli --help."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

from . import core


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save(path, data):
    payload = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
    with Path(path).open('x', encoding='utf-8') as stream:
        stream.write(payload)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Offline 5x5 circle-board calibration. NO hardware motion.')
    sub = parser.add_subparsers(dest='command', required=True)
    init = sub.add_parser('init')
    init.add_argument('output')
    init.add_argument('--spacing-mm', type=float, required=True)
    init.add_argument('--measured', action='store_true')
    detect = sub.add_parser('detect')
    detect.add_argument('image')
    detect.add_argument('output')
    for name in ['camera', 'plane', 'map', 'teach', 'validate']:
        p = sub.add_parser(name)
        p.add_argument('session')
        p.add_argument('output')
        if name == 'camera':
            p.add_argument('detections', nargs='+')
        if name == 'plane':
            p.add_argument('detection')
            p.add_argument('--orientation-confirmed', action='store_true')
        if name in ['plane', 'map', 'teach']:
            p.add_argument('--fixed-setup', action='store_true')
        if name == 'map':
            p.add_argument('--pixel', type=float, nargs=2, required=True)
            p.add_argument('--size', type=int, nargs=2, required=True)
        if name == 'teach':
            p.add_argument('--xy', type=float, nargs=2, required=True)
            p.add_argument('--pwm', type=int, nargs=6, required=True)
        if name == 'validate':
            p.add_argument('--target', type=float, nargs=2, required=True)
            p.add_argument('--measured', type=float, nargs=2, required=True)
    args = parser.parse_args(argv)
    try:
        if Path(args.output).exists():
            raise ValueError('Output exists; use a new filename (previous results are never overwritten)')
        if args.command == 'init':
            core.board_points(args.spacing_mm)
            if not args.measured:
                raise ValueError('Measure printed circle spacing, then add --measured')
            data = dict(schema='c26-offline-calibration-v1', motion_enabled=False,
                        spacing_mm=args.spacing_mm, frame='board_center_mm', teaching=[], validation=[])
        elif args.command == 'detect':
            im = cv2.imdecode(np.fromfile(args.image, dtype=np.uint8), cv2.IMREAD_COLOR)
            points = core.detect_grid(im)
            data = dict(points=points.tolist(), image_size=[im.shape[1], im.shape[0]],
                        source_image=str(Path(args.image).resolve()))
            for i, point in enumerate(points):
                pos = tuple(np.round(point).astype(int))
                cv2.circle(im, pos, 4, (0, 0, 255), 2)
                cv2.putText(im, str(i), (pos[0]+5, pos[1]-5), cv2.FONT_HERSHEY_SIMPLEX,
                            .5, (0, 0, 255), 1, cv2.LINE_AA)
            overlay = Path(args.output).with_suffix('.numbered.png')
            ok, encoded = cv2.imencode('.png', im)
            if not ok:
                raise ValueError('Cannot encode numbered preview')
            with overlay.open('xb') as stream:
                stream.write(encoded.tobytes())
            data['numbered_image'] = str(overlay.resolve())
        else:
            data = read(args.session)
            if data.get('schema') != 'c26-offline-calibration-v1' or data.get('motion_enabled') is not False:
                raise ValueError('Not an offline calibration session')
            if hasattr(args, 'fixed_setup') and not args.fixed_setup:
                raise ValueError('Confirm unchanged board, base and required camera/tool pose with --fixed-setup')
            if args.command == 'camera':
                detections = [read(p) for p in args.detections]
                size = detections[0]['image_size']
                if any(d['image_size'] != size for d in detections):
                    raise ValueError('All photos must have identical resolution')
                data['camera'] = core.fit_intrinsics([d['points'] for d in detections], size, data['spacing_mm'])
                data.pop('plane', None)
                if not data['camera']['accepted']:
                    raise ValueError('Camera errors too large; capture better varied images')
            elif args.command == 'plane':
                detection = read(args.detection)
                if detection['image_size'] != data['camera']['image_size']:
                    raise ValueError('Resolution changed')
                data['plane'] = core.fit_plane(detection['points'], data['camera'], data['spacing_mm'],
                                               args.orientation_confirmed)
                data['observation_detection'] = str(Path(args.detection).resolve())
            elif args.command == 'map':
                xy = core.pixel_to_board(args.pixel, data['plane'], data['camera'], args.size)
                data = dict(xy_mm=xy, motion_enabled=False, source_session=str(args.session))
            elif args.command == 'teach':
                xy = core.finite(args.xy, (2,)).tolist()
                if any(p['xy_mm'] == xy for p in data['teaching']):
                    raise ValueError('Coordinate already taught; start a new session for a changed setup')
                data['teaching'].append(dict(xy_mm=xy, pwm=core.validate_pwm(args.pwm), source='human_recorded'))
            elif args.command == 'validate':
                record = core.measured_error(args.target, args.measured)
                record.update(target_mm=args.target, measured_mm=args.measured, source='human_measured')
                data['validation'].append(record)
                errors = [p['error_mm'] for p in data['validation']]
                data['validation_summary'] = dict(count=len(errors), mean_mm=float(np.mean(errors)), max_mm=max(errors))
        save(args.output, data)
        print('Saved:', args.output, '| Motion disabled')
        return 0
    except (ValueError, OSError, KeyError, TypeError, cv2.error) as error:
        print('Calibration refused:', error, file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
