"""Generate visibly synthetic RGB/annotation manifests for offline plumbing tests."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from .annotations import IMAGE_HEIGHT, IMAGE_WIDTH, KeypointAnnotation
from .train_keypoints import load_training_corpus


_COLORS_RGB = (
    (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0),
    (255, 0, 255), (0, 255, 255), (255, 128, 0), (128, 0, 255),
)
_CUBOID_PATTERN = (
    (0, 0), (64, 0), (64, 52), (0, 52),
    (20, -16), (84, -16), (84, 36), (20, 36),
)


def _write_json(path, value):
    content = json.dumps(value, sort_keys=True, separators=(',', ':'),
                         allow_nan=False) + '\n'
    with Path(path).open('x', encoding='utf-8') as output:
        output.write(content)


def _write_jsonl(path, rows):
    content = ''.join(json.dumps(row, sort_keys=True, separators=(',', ':'),
                                 allow_nan=False) + '\n' for row in rows)
    with Path(path).open('x', encoding='utf-8') as output:
        output.write(content)


def write_marker_fixture(output_dir, *, seed=20261009):
    """Write a small marker-pattern fixture; it is never physical target data."""
    if type(seed) is not int or seed < 0:
        raise ValueError('nonnegative integer fixture seed required')
    destination = Path(output_dir)
    try:
        destination.mkdir(parents=True, exist_ok=False)
        (destination / 'frames').mkdir()
    except FileExistsError:
        raise ValueError('synthetic fixture output directory must be unique') from None

    assignments = []
    for index in range(10):
        if index < 4:
            session = 'synthetic-train'
        elif index < 7:
            session = 'synthetic-validation'
        else:
            session = 'synthetic-test'
        assignments.append((session, 'present', index))
    assignments.extend((('synthetic-train', 'absent', 10),
                        ('synthetic-test', 'ambiguous', 11)))

    recording_rows = []
    annotation_rows = []
    annotated_records = []
    status_counts = {'present': 0, 'absent': 0, 'ambiguous': 0}
    next_frame = {}
    for session_id, status, sample_index in assignments:
        frame_id = next_frame.get(session_id, 0) + 1
        next_frame[session_id] = frame_id
        relative_image = f'frames/{session_id}-{frame_id:03d}.png'
        image = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH, 3), dtype=np.uint8)
        if status == 'present':
            x_shift = 86 + ((sample_index * 3 + seed % 7) % 6) * 14
            y_shift = 76 + ((sample_index + seed % 3) % 3) * 24
            points = []
            for (offset_x, offset_y), color in zip(_CUBOID_PATTERN, _COLORS_RGB):
                x, y = x_shift + offset_x, y_shift + offset_y
                points.append((float(x), float(y)))
                image[y - 4:y + 5, x - 4:x + 5] = color
            visible = (True,) * 8
        else:
            points = [None] * 8
            visible = (False,) * 8
        output_path = destination.joinpath(*relative_image.split('/'))
        if not cv2.imwrite(str(output_path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
            raise OSError('failed to write synthetic RGB fixture frame')
        captured_at = float(frame_id)
        record = KeypointAnnotation(
            session_id, frame_id, captured_at, relative_image, status,
            tuple(points), visible)
        annotated_records.append(record)
        status_counts[status] += 1
        recording_rows.append({
            'session_id': session_id,
            'frame_id': frame_id,
            'captured_at': captured_at,
            'image': relative_image,
        })
        annotation_rows.append({
            'session_id': session_id,
            'frame_id': frame_id,
            'captured_at': captured_at,
            'image': relative_image,
            'status': status,
            'keypoints_xy': [None if point is None else list(point) for point in points],
            'visible': list(visible),
        })

    recording_path = destination / 'recording.jsonl'
    annotation_path = destination / 'annotations.jsonl'
    split_path = destination / 'session-splits.json'
    provenance_path = destination / 'provenance.json'
    _write_jsonl(recording_path, recording_rows)
    _write_jsonl(annotation_path, annotation_rows)
    _write_json(split_path, {'session_splits': {
        'synthetic-test': 'test',
        'synthetic-train': 'train',
        'synthetic-validation': 'validation',
    }})
    _write_json(provenance_path, {
        'data_kind': 'synthetic_engineering_fixture',
        'record_count': len(annotated_records),
        'session_ids': ['synthetic-test', 'synthetic-train', 'synthetic-validation'],
        'generator': 'visual_alignment.synthetic_data.write_marker_fixture.v1',
        'seed': seed,
    })

    corpus = load_training_corpus(annotation_path, split_path, provenance_path)
    digest = hashlib.sha256
    report_path = destination / 'report.json'
    report = {
        'data_kind': 'synthetic_engineering_fixture',
        'fixture_style': 'eight color-coded 2D corner markers on black backgrounds',
        'real_capture_count': 0,
        'recording_frame_count': len(recording_rows),
        'annotation_count': len(annotated_records),
        'split_counts': {name: len(rows) for name, rows in corpus.splits.items()},
        'status_counts': status_counts,
        'session_split_map': corpus.session_splits,
        'recording_manifest': str(recording_path.resolve()),
        'annotation_manifest': str(annotation_path.resolve()),
        'session_splits': str(split_path.resolve()),
        'provenance': str(provenance_path.resolve()),
        'recording_manifest_sha256': digest(recording_path.read_bytes()).hexdigest(),
        'annotation_manifest_sha256': digest(annotation_path.read_bytes()).hexdigest(),
        'session_splits_sha256': corpus.split_sha256,
        'provenance_sha256': corpus.provenance_sha256,
        'source_sha256': corpus.source_sha256,
        'hardware_io': False,
        'claim_scope': 'synthetic marker plumbing only; not a rendered or photographed cuboid',
    }
    report['report_path'] = str(report_path.resolve())
    _write_json(report_path, report)
    return report
