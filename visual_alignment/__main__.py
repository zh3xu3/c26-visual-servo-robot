"""Default-no-action offline tools for the manual-gripper alignment package."""
from dataclasses import asdict
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import sys

import cv2

from .annotations import evaluate_replay, load_annotations
from .geometry import PoseEstimate
from .observations import TargetEstimate
from .replay import ReplayEntry, load_recording_frames
from .fault_injection import run_fault_injection_suite
from .safety import (
    AlignmentEstimate,
    BoundedAlignmentController,
    MotionConfig,
    PreviewGateway,
)


_PREDICTION_FIELDS = {'session_id', 'frame_id', 'status', 'reason', 'estimate'}
_ESTIMATE_FIELDS = {
    'corners_xy', 'visible', 'corner_confidence', 'presence_confidence',
    'pose', 'valid', 'reason',
}
_POSE_FIELDS = {
    'valid', 'reason', 'translation_m', 'rotation_matrix',
    'reprojection_rms_px', 'visible_count',
}


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'duplicate JSON field: {key}')
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f'nonfinite JSON number: {value}')


def _parser():
    parser = argparse.ArgumentParser(
        prog='python -m visual_alignment',
        description='Offline visual-alignment audit tools. No hardware I/O is available.')
    subparsers = parser.add_subparsers(dest='command', required=True)

    audit = subparsers.add_parser(
        'audit-recording', help='validate a recording manifest and hash decoded inputs')
    audit.add_argument('--manifest', required=True)

    score = subparsers.add_parser(
        'score-replay', help='score saved predictions against human annotations')
    score.add_argument('--annotations', required=True)
    score.add_argument('--predictions', required=True)

    preview = subparsers.add_parser(
        'preview', help='run a fixed synthetic controller preview (never sends commands)')
    preview.add_argument('--scenario', choices=(
        'ideal', 'unknown', 'nan', 'stale', 'duplicate', 'manual-stop'),
        default='ideal')

    fault_injection = subparsers.add_parser(
        'fault-injection', help='run the frozen 100-case software-only safety simulation')
    fault_injection.add_argument('--output', help='write JSON to a new file; never overwrite')
    for command, argument in [('init-profile', 'output'), ('check-profile', 'profile'),
                              ('verify-package', 'root'), ('audit-firmware', 'archive')]:
        subparsers.add_parser(command).add_argument('--' + argument, required=True)
    package = subparsers.add_parser('build-package')
    package.add_argument('--output', required=True)
    infer = subparsers.add_parser('infer-recording')
    infer.add_argument('--manifest', required=True)
    infer.add_argument('--backend', choices=['torch', 'onnx'], default='torch')
    infer.add_argument('--output')
    for tool in (package, infer):
        tool.add_argument('--profile', required=tool is infer)
        tool.add_argument('--model', required=tool is infer)
        tool.add_argument('--sha256', required=tool is infer)
        tool.add_argument('--external-data-manifest')
    console = subparsers.add_parser('console')
    console.add_argument('--data-root', required=True)
    console.add_argument('--port', type=int, default=18791)
    return parser


def _hash_bytes(*parts):
    digest = hashlib.sha256()
    for part in parts:
        digest.update(len(part).to_bytes(8, 'big'))
        digest.update(part)
    return digest.hexdigest()


def _audit_recording(manifest_path):
    manifest = Path(manifest_path).resolve(strict=True)
    manifest_bytes = manifest.read_bytes()
    frames = tuple(load_recording_frames(manifest))
    if not frames:
        raise ValueError('at least one recording frame is required')
    identities = [(frame.session_id, frame.frame_id) for frame in frames]
    if len(set(identities)) != len(identities):
        raise ValueError('duplicate recording frame identity')

    digest_parts = [manifest_bytes]
    for frame in frames:
        digest_parts.extend((
            frame.session_id.encode('utf-8'),
            str(frame.frame_id).encode('ascii'),
            frame.rgb.tobytes(order='C'),
        ))
    return {
        'status': 'ok',
        'input_sha256': _hash_bytes(*digest_parts),
        'frame_count': len(frames),
        'sessions': sorted({frame.session_id for frame in frames}),
        'frame_ids': [[frame.session_id, frame.frame_id] for frame in frames],
        'hardware_io': False,
    }


def _load_predictions(prediction_path):
    path = Path(prediction_path).resolve(strict=True)
    if not path.is_file():
        raise ValueError('prediction manifest must be a file')
    entries = []
    with path.open('r', encoding='utf-8') as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line, object_pairs_hook=_unique_object,
                                 parse_constant=_reject_constant)
            except (json.JSONDecodeError, ValueError) as exc:
                raise ValueError(f'invalid prediction JSON at line {line_number}: {exc}') from None
            if not isinstance(row, dict) or set(row) != _PREDICTION_FIELDS:
                raise ValueError(
                    f'prediction line {line_number} must contain exactly the prediction fields')
            session_id = row['session_id']
            frame_id = row['frame_id']
            status = row['status']
            reason = row['reason']
            if (not isinstance(session_id, str) or not session_id.strip()
                    or type(frame_id) is not int or frame_id < 0
                    or status not in {'valid', 'unknown'}
                    or not isinstance(reason, str) or not reason.strip()):
                raise ValueError(f'invalid prediction identity or status at line {line_number}')

            estimate = None
            if status == 'valid':
                value = row['estimate']
                if not isinstance(value, dict) or set(value) != _ESTIMATE_FIELDS:
                    raise ValueError(f'valid estimate fields are incomplete at line {line_number}')
                pose_value = value['pose']
                if not isinstance(pose_value, dict) or set(pose_value) != _POSE_FIELDS:
                    raise ValueError(f'pose fields are incomplete at line {line_number}')
                try:
                    pose = PoseEstimate(**pose_value)
                    estimate = TargetEstimate(
                        session_id=session_id,
                        frame_id=frame_id,
                        corners_xy=value['corners_xy'],
                        visible=value['visible'],
                        corner_confidence=value['corner_confidence'],
                        presence_confidence=value['presence_confidence'],
                        pose=pose,
                        valid=value['valid'],
                        reason=value['reason'],
                    )
                except (TypeError, ValueError) as exc:
                    raise ValueError(f'invalid estimate at line {line_number}: {exc}') from None
            elif row['estimate'] is not None:
                raise ValueError(f'unknown prediction cannot contain an estimate at line {line_number}')

            entries.append(ReplayEntry(frame_id, session_id, status, reason, estimate))
    if not entries:
        raise ValueError('at least one prediction is required')
    return path, path.read_bytes(), tuple(entries)


def _score_replay(annotation_path, prediction_path):
    annotation_file = Path(annotation_path).resolve(strict=True)
    annotation_bytes = annotation_file.read_bytes()
    annotations = load_annotations(annotation_file)
    prediction_file, prediction_bytes, entries = _load_predictions(prediction_path)
    metrics = evaluate_replay(annotations, entries)

    parts = [annotation_bytes, prediction_bytes]
    for record in annotations:
        image = annotation_file.parent.joinpath(*PurePosixPath(record.image).parts)
        parts.append(image.read_bytes())
    return {
        'status': 'ok',
        'input_sha256': _hash_bytes(*parts),
        'annotation_manifest_sha256': hashlib.sha256(annotation_bytes).hexdigest(),
        'prediction_manifest_sha256': hashlib.sha256(prediction_bytes).hexdigest(),
        'annotation_count': len(annotations),
        'prediction_count': len(entries),
        'metrics': asdict(metrics),
        'hardware_io': False,
    }


def _preview(scenario):
    config = MotionConfig(
        channels=(0, 1, 2, 3, 4), gripper=5,
        limits={channel: (1000, 2000) for channel in range(5)},
    )
    gateway = PreviewGateway(config, 'synthetic-cli-session',
                             {channel: 1500 for channel in range(5)})
    gateway.enable(0.0)
    controller = BoundedAlignmentController(
        gateway, [[1.0 if row == column else 0.0 for column in range(5)]
                  for row in range(5)])
    previews = []
    status = 'adjusting'

    if scenario == 'manual-stop':
        gateway.stop('manual_takeover')
        status = gateway.reason
    elif scenario == 'duplicate':
        aligned = AlignmentEstimate((0.0,) * 5, True, 1.0)
        controller.observe(aligned, session=gateway.session, frame_id=1,
                           captured_at=0.0, now=0.0, stable=True, duration_ms=200)
        result = controller.observe(
            aligned, session=gateway.session, frame_id=1,
            captured_at=0.2, now=0.2, stable=True, duration_ms=200)
        status = result.status
    else:
        valid = scenario not in {'unknown', 'nan'}
        error = (float('nan'), 0.0, 0.0, 0.0, 0.0) if scenario == 'nan' else (
            0.0, 0.0, 0.0, 0.0, 0.0) if scenario == 'unknown' else (
                2.0, 0.0, 0.0, 0.0, 0.0)
        now = 0.301 if scenario == 'stale' else 0.0
        result = controller.observe(
            AlignmentEstimate(error, valid, 1.0),
            session=gateway.session,
            frame_id=1,
            captured_at=0.0,
            now=now,
            stable=True,
            duration_ms=200,
        )
        status = result.status
        if result.preview is not None:
            previews.append(result.preview.decode('ascii'))

    payload = json.dumps(
        {'scenario': scenario, 'error_example': [2.0, 0.0, 0.0, 0.0, 0.0]},
        sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')
    return {
        'status': status,
        'scenario': scenario,
        'preview_only': True,
        'previews': previews,
        'gripper_writes': 0,
        'hardware_io': False,
        'input_sha256': hashlib.sha256(payload).hexdigest(),
    }


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.command == 'audit-recording':
            report = _audit_recording(args.manifest)
        elif args.command == 'score-replay':
            report = _score_replay(args.annotations, args.predictions)
        elif args.command == 'preview':
            report = _preview(args.scenario)
        elif args.command == 'fault-injection':
            report = run_fault_injection_suite()
        elif args.command == 'console':
            from .web_console import serve
            serve(args.data_root, args.port)
            return 0
        else:
            from .profile import blank_profile, load_profile, strict_json, validate_profile
            from .offline_release import build_package, verify_package, inspect_firmware_archive
            external = (strict_json(Path(args.external_data_manifest).read_text(encoding='utf-8'))
                        if getattr(args, 'external_data_manifest', None) else None)
            if args.command == 'init-profile':
                with Path(args.output).open('x', encoding='utf-8') as stream:
                    json.dump(blank_profile(), stream, indent=2, allow_nan=False)
                report = {'status': 'created', 'hardware_io': False}
            elif args.command == 'check-profile':
                report = validate_profile(load_profile(args.profile))
            elif args.command == 'verify-package':
                report = verify_package(args.root)
            elif args.command == 'audit-firmware':
                report = inspect_firmware_archive(args.archive)
            elif args.command == 'build-package':
                report = build_package(args.output, profile_path=args.profile,
                                       model_path=args.model, model_sha256=args.sha256,
                                       external_data_sha256=external)
            elif args.command == 'infer-recording':
                from .offline_runtime import infer_recording
                report = infer_recording(args.manifest, args.model, args.sha256, args.profile,
                    backend=args.backend, output_dir=args.output, external_data_sha256=external)
        serialized = json.dumps(report, sort_keys=True, allow_nan=False)
        if args.command == 'fault-injection' and args.output:
            output_path = Path(args.output).resolve()
            with output_path.open('x', encoding='utf-8', newline='\n') as output:
                output.write(serialized + '\n')
        print(serialized)
        return 2 if (report.get('status') in ('blocked', 'failed')
                     or report.get('integrity_passed') is False) else 0
    except (OSError, TypeError, ValueError, cv2.error) as exc:
        print(json.dumps({
            'status': 'rejected',
            'reason': str(exc),
            'hardware_io': False,
        }, sort_keys=True, allow_nan=False))
        return 2


if __name__ == '__main__':
    sys.exit(main())
