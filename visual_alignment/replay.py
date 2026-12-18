"""No-action replay for recorded RGB observations and a pluggable predictor."""
from dataclasses import dataclass
import json
from pathlib import Path

import cv2

from .observations import FrameObservation, FrameWindow, TargetEstimate


@dataclass(frozen=True)
class ReplayEntry:
    frame_id: int
    session_id: str
    status: str
    reason: str
    estimate: TargetEstimate | None = None


def load_recording_frames(manifest_path):
    """Load RGB frames from JSONL without loading labels or command state.

    Each non-empty row must contain exactly ``session_id``, ``frame_id``,
    ``captured_at``, and a recording-root-relative ``image`` path. Images are
    decoded as RGB and validated by ``FrameObservation``. Absolute paths,
    parent traversal, symlink escapes, extra label/state fields, and unordered
    frames are rejected.
    """
    try:
        manifest = Path(manifest_path).resolve(strict=True)
    except (OSError, TypeError, ValueError):
        raise ValueError('existing recording manifest required') from None
    if not manifest.is_file():
        raise ValueError('recording manifest must be a file')
    root = manifest.parent.resolve()
    required_fields = {'session_id', 'frame_id', 'captured_at', 'image'}
    window = None

    with manifest.open('r', encoding='utf-8') as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                raise ValueError(f'invalid JSON at manifest line {line_number}') from None
            if not isinstance(row, dict) or set(row) != required_fields:
                raise ValueError(
                    f'manifest line {line_number} must contain exactly the replay fields')
            image_name = row['image']
            if not isinstance(image_name, str) or not image_name.strip():
                raise ValueError(f'image path required at manifest line {line_number}')
            relative_image = Path(image_name)
            if relative_image.is_absolute() or relative_image.drive or '..' in relative_image.parts:
                raise ValueError(f'image path escapes recording root at line {line_number}')
            try:
                image_path = (root / relative_image).resolve(strict=True)
            except OSError:
                raise ValueError(f'image is missing at manifest line {line_number}') from None
            if root not in image_path.parents or not image_path.is_file():
                raise ValueError(f'image path escapes recording root at line {line_number}')
            bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError(f'image cannot be decoded at manifest line {line_number}')
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            try:
                frame = FrameObservation(
                    rgb, row['frame_id'], row['captured_at'], row['session_id'])
            except ValueError as exc:
                raise ValueError(f'invalid frame at manifest line {line_number}: {exc}') from None

            if window is None:
                window = FrameWindow(frame.session_id)
            elif frame.session_id != window.session_id:
                window.reset(frame.session_id)
            try:
                window.append(frame)
            except ValueError as exc:
                raise ValueError(f'invalid frame order at manifest line {line_number}: {exc}') from None
            yield frame


def replay_frames(frames, predictor, *, history_size=8):
    """Run a predictor over recorded frames without exposing any control API.

    The predictor receives ``(current_frame, same_session_history)``. Returned
    estimates are accepted only when bound to the exact current frame and
    session. Bad or unavailable predictions become explicit unknown entries;
    malformed frame order is rejected before the predictor sees that frame.
    """
    if type(history_size) is not int or history_size < 1:
        raise ValueError('positive integer history size required')
    if not callable(predictor):
        raise ValueError('callable predictor required')

    recorded_frames = tuple(frames)
    validation_window = None
    for frame in recorded_frames:
        if not isinstance(frame, FrameObservation):
            raise ValueError('FrameObservation required')
        if validation_window is None:
            validation_window = FrameWindow(frame.session_id, max_frames=history_size)
        elif frame.session_id != validation_window.session_id:
            validation_window.reset(frame.session_id)
        validation_window.append(frame)

    entries = []
    window = None
    for frame in recorded_frames:
        if window is None:
            window = FrameWindow(frame.session_id, max_frames=history_size)
        elif frame.session_id != window.session_id:
            window.reset(frame.session_id)
        window.append(frame)

        try:
            prediction = predictor(frame, window.snapshot())
        except Exception:
            entries.append(ReplayEntry(
                frame.frame_id, frame.session_id, 'unknown', 'predictor_error'))
            continue

        if prediction is None:
            entries.append(ReplayEntry(
                frame.frame_id, frame.session_id, 'unknown', 'no_target'))
        elif not isinstance(prediction, TargetEstimate):
            entries.append(ReplayEntry(
                frame.frame_id, frame.session_id, 'unknown', 'invalid_prediction'))
        elif not prediction.matches(frame):
            entries.append(ReplayEntry(
                frame.frame_id, frame.session_id, 'unknown',
                'estimate_frame_mismatch', prediction))
        elif not prediction.valid:
            entries.append(ReplayEntry(
                frame.frame_id, frame.session_id, 'unknown', prediction.reason,
                prediction))
        else:
            entries.append(ReplayEntry(
                frame.frame_id, frame.session_id, 'valid', 'ok', prediction))

    return tuple(entries)
