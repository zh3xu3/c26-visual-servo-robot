"""Strict human keypoint annotations and session-isolated replay scoring."""
from dataclasses import dataclass
import json
import math
from pathlib import Path, PurePosixPath

import cv2

from .replay import ReplayEntry
from .observations import TargetEstimate


IMAGE_WIDTH = 320
IMAGE_HEIGHT = 240
_FIELDS = {
    'session_id', 'frame_id', 'captured_at', 'image', 'status',
    'keypoints_xy', 'visible',
}
_STATUSES = {'present', 'absent', 'ambiguous'}
_SPLITS = {'train', 'validation', 'test'}


def _finite_coordinate(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def _image_parts(image):
    if (not isinstance(image, str) or not image.strip() or '\\' in image
            or ':' in image):
        raise ValueError('image must be a recording-root-relative POSIX path')
    path = PurePosixPath(image)
    if path.is_absolute() or not path.parts or any(
            part in {'', '.', '..'} for part in path.parts):
        raise ValueError('image path escapes recording root')
    return path.parts


def _unique_json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'duplicate JSON field: {key}')
        result[key] = value
    return result


@dataclass(frozen=True)
class KeypointAnnotation:
    session_id: str
    frame_id: int
    captured_at: float
    image: str
    status: str
    keypoints_xy: tuple
    visible: tuple

    def __post_init__(self):
        if not isinstance(self.session_id, str) or not self.session_id.strip():
            raise ValueError('explicit annotation session id required')
        if type(self.frame_id) is not int or self.frame_id < 0:
            raise ValueError('nonnegative integer annotation frame id required')
        if not _finite_coordinate(self.captured_at) or self.captured_at < 0:
            raise ValueError('finite nonnegative annotation time required')
        _image_parts(self.image)
        if self.status not in _STATUSES:
            raise ValueError('annotation status must be present, absent, or ambiguous')

        try:
            points = tuple(self.keypoints_xy)
            visibility = tuple(self.visible)
        except TypeError:
            raise ValueError('eight keypoints and visibility labels required') from None
        if len(points) != 8 or len(visibility) != 8:
            raise ValueError('exactly eight keypoints and visibility labels required')
        if not all(type(value) is bool for value in visibility):
            raise ValueError('visibility labels must be booleans')

        normalized = []
        for point, is_visible in zip(points, visibility):
            if not is_visible:
                if point is not None:
                    raise ValueError('visibility label marks keypoint invisible but coordinates are present')
                normalized.append(None)
                continue
            try:
                x, y = point
            except (TypeError, ValueError):
                raise ValueError('visible keypoints require an x/y pair') from None
            if (not _finite_coordinate(x) or not _finite_coordinate(y)
                    or not 0 <= x < IMAGE_WIDTH or not 0 <= y < IMAGE_HEIGHT):
                raise ValueError('keypoint coordinates must be finite and inside 320x240 frame')
            normalized.append((float(x), float(y)))

        if self.status == 'present' and not any(visibility):
            raise ValueError('present target requires at least one visible keypoint')
        if self.status != 'present' and any(visibility):
            raise ValueError('absent or ambiguous targets cannot carry keypoint coordinates')
        object.__setattr__(self, 'captured_at', float(self.captured_at))
        object.__setattr__(self, 'keypoints_xy', tuple(normalized))
        object.__setattr__(self, 'visible', visibility)


def load_annotations(manifest_path):
    """Load strict annotation JSONL and verify every image remains in its root."""
    try:
        manifest = Path(manifest_path).resolve(strict=True)
    except (OSError, TypeError, ValueError):
        raise ValueError('existing annotation manifest required') from None
    if not manifest.is_file():
        raise ValueError('annotation manifest must be a file')
    root = manifest.parent.resolve(strict=True)
    records = []
    seen = set()

    with manifest.open('r', encoding='utf-8') as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line, object_pairs_hook=_unique_json_object)
            except json.JSONDecodeError:
                raise ValueError(f'invalid annotation JSON at line {line_number}') from None
            except ValueError as exc:
                raise ValueError(f'invalid annotation JSON at line {line_number}: {exc}') from None
            if not isinstance(row, dict) or set(row) != _FIELDS:
                raise ValueError(
                    f'annotation line {line_number} must contain exactly the annotation fields')
            try:
                record = KeypointAnnotation(**row)
            except (TypeError, ValueError) as exc:
                raise ValueError(f'invalid annotation at line {line_number}: {exc}') from None

            identity = (record.session_id, record.frame_id)
            if identity in seen:
                raise ValueError(f'duplicate annotation frame at line {line_number}')
            seen.add(identity)

            try:
                image_path = (root.joinpath(*_image_parts(record.image))).resolve(strict=True)
            except OSError:
                raise ValueError(f'image is missing at annotation line {line_number}') from None
            if (image_path == root or root not in image_path.parents
                    or not image_path.is_file()):
                raise ValueError(f'image path escapes recording root at line {line_number}')
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None or image.shape != (IMAGE_HEIGHT, IMAGE_WIDTH, 3):
                raise ValueError(f'image must decode as a 320x240 color image at line {line_number}')
            records.append(record)

    if not records:
        raise ValueError('at least one annotation is required')
    return tuple(records)


def split_by_session(annotations, session_splits):
    """Apply an explicit frozen split map; a session can never cross splits."""
    records = tuple(annotations)
    if not records or not all(isinstance(item, KeypointAnnotation) for item in records):
        raise ValueError('nonempty keypoint annotations required')
    identities = [(item.session_id, item.frame_id) for item in records]
    if len(set(identities)) != len(identities):
        raise ValueError('duplicate annotation frame')
    sessions = {item.session_id for item in records}
    if not isinstance(session_splits, dict) or set(session_splits) != sessions:
        raise ValueError('session split map must name every session exactly once')
    if not all(value in _SPLITS for value in session_splits.values()):
        raise ValueError('each session must map to train, validation, or test')
    if set(session_splits.values()) != _SPLITS:
        raise ValueError('train, validation, and test must each contain a session')
    return {
        split: tuple(item for item in records if session_splits[item.session_id] == split)
        for split in ('train', 'validation', 'test')
    }


@dataclass(frozen=True)
class ReplayEvaluation:
    sample_count: int
    present_frame_count: int
    accepted_present_count: int
    false_accept_count: int
    present_acceptance_rate: float | None
    visible_keypoint_count: int
    matched_visible_keypoint_count: int
    visible_keypoint_recall: float | None
    visible_keypoint_precision: float | None
    keypoint_pixel_mae: float | None
    keypoint_pixel_p95: float | None


def evaluate_replay(annotations, entries):
    """Score exact-frame replay outputs; ambiguous/absent frames are reject cases."""
    records = tuple(annotations)
    results = tuple(entries)
    if not records or not all(isinstance(item, KeypointAnnotation) for item in records):
        raise ValueError('nonempty keypoint annotations required')
    expected = {(item.session_id, item.frame_id) for item in records}
    if len(expected) != len(records):
        raise ValueError('duplicate annotation frame')
    by_frame = {}
    for entry in results:
        if not isinstance(entry, ReplayEntry):
            raise ValueError('ReplayEntry predictions required')
        if (not isinstance(entry.session_id, str) or type(entry.frame_id) is not int
                or entry.frame_id < 0):
            raise ValueError('valid replay frame identity required')
        identity = (entry.session_id, entry.frame_id)
        if identity in by_frame:
            raise ValueError('duplicate replay frame')
        if not isinstance(entry.status, str) or entry.status not in {'valid', 'unknown'}:
            raise ValueError('replay status must be valid or unknown')
        if entry.status == 'valid':
            estimate = entry.estimate
            if (not isinstance(estimate, TargetEstimate) or not estimate.valid
                    or (estimate.session_id, estimate.frame_id) != identity):
                raise ValueError('valid replay estimate must match its exact frame')
        by_frame[identity] = entry
    if set(by_frame) != expected:
        raise ValueError('annotations and replay entries must have the exact frame set')

    present_count = 0
    accepted_present = 0
    false_accepts = 0
    visible_count = 0
    matched_count = 0
    predicted_visible_count = 0
    errors = []
    for annotation in records:
        entry = by_frame[(annotation.session_id, annotation.frame_id)]
        is_present = annotation.status == 'present'
        estimate = entry.estimate if entry.status == 'valid' else None
        accepted = estimate is not None
        if is_present:
            present_count += 1
            visible_count += sum(annotation.visible)
            if accepted:
                accepted_present += 1
        elif accepted:
            false_accepts += 1

        if estimate is None:
            continue
        predicted_visible_count += sum(estimate.visible)
        for index, truth_visible in enumerate(annotation.visible):
            if estimate.visible[index] and truth_visible:
                matched_count += 1
                truth = annotation.keypoints_xy[index]
                predicted = estimate.corners_xy[index]
                errors.append(math.dist(truth, predicted))

    true_positive = matched_count
    return ReplayEvaluation(
        sample_count=len(records),
        present_frame_count=present_count,
        accepted_present_count=accepted_present,
        false_accept_count=false_accepts,
        present_acceptance_rate=(accepted_present / present_count if present_count else None),
        visible_keypoint_count=visible_count,
        matched_visible_keypoint_count=matched_count,
        visible_keypoint_recall=(matched_count / visible_count if visible_count else None),
        visible_keypoint_precision=(
            true_positive / predicted_visible_count if predicted_visible_count else None),
        keypoint_pixel_mae=(sum(errors) / len(errors) if errors else None),
        keypoint_pixel_p95=(
            sorted(errors)[math.ceil(0.95 * len(errors)) - 1] if errors else None),
    )
