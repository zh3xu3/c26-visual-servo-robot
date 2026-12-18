"""Dedicated RGB-only cuboid keypoints; this module has no arm transport."""
from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .annotations import IMAGE_HEIGHT, IMAGE_WIDTH, KeypointAnnotation
from .geometry import PoseEstimate
from .observations import FrameObservation, TargetEstimate


KEYPOINT_COUNT = 8
MIN_VISIBLE_KEYPOINTS = 6
_CHECKPOINT_FORMAT = 'visual-alignment-keypoints-v1'
_COORDINATE_EPSILON = 1e-6


class CuboidKeypointNet(nn.Module):
    """Small fixed-resolution network returning normalized 2D cuboid corners."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=5, stride=4, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 24, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(24, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((6, 8)),
            nn.Flatten(),
            nn.Linear(32 * 6 * 8, 96),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Linear(96, KEYPOINT_COUNT * 2 + KEYPOINT_COUNT + 1)

    def forward(self, rgb):
        if (not isinstance(rgb, torch.Tensor) or rgb.ndim != 4
                or rgb.shape[1:] != (3, IMAGE_HEIGHT, IMAGE_WIDTH)
                or rgb.shape[0] < 1 or rgb.dtype != torch.float32):
            raise ValueError('RGB input must be float32 Bx3x240x320 in [0, 1]')
        if not torch.isfinite(rgb).all() or torch.any(rgb < 0) or torch.any(rgb > 1):
            raise ValueError('RGB input must contain finite values in [0, 1]')
        return self.forward_graph(rgb)

    def forward_graph(self, rgb):
        """Run tensor-only inference after the caller validates RGB inputs."""
        raw = self.head(self.features(rgb))
        coordinates = raw[:, :KEYPOINT_COUNT * 2].reshape(-1, KEYPOINT_COUNT, 2)
        coordinates = torch.sigmoid(coordinates).clamp(
            min=_COORDINATE_EPSILON, max=1.0 - _COORDINATE_EPSILON)
        visibility = raw[:, KEYPOINT_COUNT * 2:KEYPOINT_COUNT * 3]
        presence = raw[:, -1]
        return {
            'keypoints_xy_norm': coordinates,
            'visibility_logits': visibility,
            'presence_logits': presence,
        }


@dataclass(frozen=True)
class KeypointPrediction:
    session_id: str
    frame_id: int
    status: str
    reason: str
    corners_xy: tuple
    visible: tuple
    corner_confidence: tuple
    presence_confidence: float

    def __post_init__(self):
        if not isinstance(self.session_id, str) or not self.session_id.strip():
            raise ValueError('explicit keypoint prediction session required')
        if type(self.frame_id) is not int or self.frame_id < 0:
            raise ValueError('nonnegative keypoint prediction frame required')
        if self.status not in {'valid', 'unknown'} or not isinstance(self.reason, str):
            raise ValueError('explicit keypoint prediction status required')
        corners = tuple(self.corners_xy)
        visible = tuple(self.visible)
        confidence = tuple(self.corner_confidence)
        if len(corners) != KEYPOINT_COUNT or len(visible) != KEYPOINT_COUNT:
            raise ValueError('exactly eight keypoint outputs required')
        if (not all(type(value) is bool for value in visible)
                or len(confidence) != KEYPOINT_COUNT
                or not all(math.isfinite(float(value)) and 0 <= value <= 1
                           for value in confidence)
                or not math.isfinite(float(self.presence_confidence))
                or not 0 <= float(self.presence_confidence) <= 1):
            raise ValueError('keypoint confidences and visibility must be finite')
        for point, is_visible in zip(corners, visible):
            if point is None:
                if self.status == 'valid' and is_visible:
                    raise ValueError('visible valid keypoint must expose its coordinates')
                continue
            try:
                x, y = point
            except (TypeError, ValueError):
                raise ValueError('keypoint coordinates must be x/y pairs') from None
            if (not math.isfinite(float(x)) or not math.isfinite(float(y))
                    or not 0 <= x < IMAGE_WIDTH or not 0 <= y < IMAGE_HEIGHT
                    or not is_visible):
                raise ValueError('exposed keypoint coordinates must be finite and visible')
        if self.status == 'unknown' and any(point is not None for point in corners):
            raise ValueError('unknown predictions cannot expose geometric coordinates')
        if self.status == 'unknown' and self.reason == 'ok':
            raise ValueError('unknown prediction cannot use the ok reason')
        if self.status == 'valid' and (
                self.reason != 'ok' or sum(visible) < MIN_VISIBLE_KEYPOINTS):
            raise ValueError('valid prediction requires six visible corners and reason ok')
        object.__setattr__(self, 'corners_xy', tuple(
            None if point is None else (float(point[0]), float(point[1]))
            for point in corners))
        object.__setattr__(self, 'visible', visible)
        object.__setattr__(self, 'corner_confidence', tuple(float(v) for v in confidence))
        object.__setattr__(self, 'presence_confidence', float(self.presence_confidence))


def build_targets(annotations):
    records = tuple(annotations)
    if not records or not all(isinstance(item, KeypointAnnotation) for item in records):
        raise ValueError('nonempty keypoint annotations required')
    coordinates = torch.zeros((len(records), KEYPOINT_COUNT, 2), dtype=torch.float32)
    coordinate_mask = torch.zeros((len(records), KEYPOINT_COUNT), dtype=torch.bool)
    visibility_target = torch.zeros((len(records), KEYPOINT_COUNT), dtype=torch.float32)
    visibility_mask = torch.zeros((len(records), KEYPOINT_COUNT), dtype=torch.bool)
    presence_target = torch.zeros((len(records),), dtype=torch.float32)
    for row, annotation in enumerate(records):
        if annotation.status != 'present':
            continue
        presence_target[row] = 1.0
        visibility_mask[row, :] = True
        visibility_target[row] = torch.tensor(annotation.visible, dtype=torch.float32)
        for index, (point, is_visible) in enumerate(
                zip(annotation.keypoints_xy, annotation.visible)):
            if is_visible:
                coordinates[row, index] = torch.tensor(
                    (point[0] / IMAGE_WIDTH, point[1] / IMAGE_HEIGHT),
                    dtype=torch.float32)
                coordinate_mask[row, index] = True
    return {
        'keypoints_xy_norm': coordinates,
        'coordinate_mask': coordinate_mask,
        'visibility_target': visibility_target,
        'visibility_mask': visibility_mask,
        'presence_target': presence_target,
    }


def keypoint_loss(outputs, targets):
    required_outputs = {'keypoints_xy_norm', 'visibility_logits', 'presence_logits'}
    required_targets = {
        'keypoints_xy_norm', 'coordinate_mask', 'visibility_target',
        'visibility_mask', 'presence_target',
    }
    if (not isinstance(outputs, dict) or set(outputs) != required_outputs
            or not isinstance(targets, dict) or set(targets) != required_targets):
        raise ValueError('keypoint model outputs and masked targets required')
    predicted = outputs['keypoints_xy_norm']
    visibility_logits = outputs['visibility_logits']
    presence_logits = outputs['presence_logits']
    target_xy = targets['keypoints_xy_norm'].to(predicted.device)
    coordinate_mask = targets['coordinate_mask'].to(predicted.device)
    target_visibility = targets['visibility_target'].to(visibility_logits.device)
    visibility_mask = targets['visibility_mask'].to(visibility_logits.device)
    target_presence = targets['presence_target'].to(presence_logits.device)
    batch_size = predicted.shape[0] if predicted.ndim else 0
    if (predicted.shape != (batch_size, KEYPOINT_COUNT, 2)
            or visibility_logits.shape != (batch_size, KEYPOINT_COUNT)
            or presence_logits.shape != (batch_size,)
            or target_xy.shape != predicted.shape
            or coordinate_mask.shape != (batch_size, KEYPOINT_COUNT)
            or visibility_mask.shape != (batch_size, KEYPOINT_COUNT)
            or target_visibility.shape != (batch_size, KEYPOINT_COUNT)
            or target_presence.shape != (batch_size,)
            or batch_size < 1):
        raise ValueError('keypoint output and target batch shapes disagree')
    if not (torch.isfinite(predicted).all() and torch.isfinite(visibility_logits).all()
            and torch.isfinite(presence_logits).all()
            and torch.isfinite(target_xy).all()
            and torch.isfinite(target_visibility).all()
            and torch.isfinite(target_presence).all()):
        raise ValueError('keypoint loss inputs must be finite')

    if coordinate_mask.any():
        coordinate_loss = F.smooth_l1_loss(
            predicted[coordinate_mask], target_xy[coordinate_mask], reduction='mean')
    else:
        coordinate_loss = predicted.sum() * 0.0
    if visibility_mask.any():
        visibility_loss = F.binary_cross_entropy_with_logits(
            visibility_logits[visibility_mask], target_visibility[visibility_mask])
    else:
        visibility_loss = visibility_logits.sum() * 0.0
    presence_loss = F.binary_cross_entropy_with_logits(presence_logits, target_presence)
    return coordinate_loss + visibility_loss + presence_loss


def decode_prediction(outputs, *, session_id, frame_id, presence_threshold=0.75,
                      visibility_threshold=0.5, min_visible=MIN_VISIBLE_KEYPOINTS):
    if (not isinstance(session_id, str) or not session_id.strip()
            or type(frame_id) is not int or frame_id < 0):
        raise ValueError('exact prediction frame and session identity required')
    if (not math.isfinite(float(presence_threshold))
            or not 0 < presence_threshold <= 1
            or not math.isfinite(float(visibility_threshold))
            or not 0 < visibility_threshold < 1
            or type(min_visible) is not int or not 6 <= min_visible <= 8):
        raise ValueError('valid confidence thresholds and visible-point minimum required')

    def unknown(reason, visible=(False,) * KEYPOINT_COUNT,
                confidence=(0.0,) * KEYPOINT_COUNT, presence=0.0):
        return KeypointPrediction(session_id, frame_id, 'unknown', reason,
                                  (None,) * KEYPOINT_COUNT, visible,
                                  confidence, presence)

    required = {'keypoints_xy_norm', 'visibility_logits', 'presence_logits'}
    if not isinstance(outputs, dict) or set(outputs) != required:
        return unknown('invalid_model_output')
    if not all(isinstance(outputs[name], torch.Tensor) for name in required):
        return unknown('invalid_model_output')
    xy, visible_logits, presence_logits = (outputs['keypoints_xy_norm'],
                                           outputs['visibility_logits'],
                                           outputs['presence_logits'])
    if (xy.shape != (1, KEYPOINT_COUNT, 2)
            or visible_logits.shape != (1, KEYPOINT_COUNT)
            or presence_logits.shape != (1,)):
        return unknown('invalid_model_output')
    if not (torch.isfinite(xy).all() and torch.isfinite(visible_logits).all()
            and torch.isfinite(presence_logits).all()):
        return unknown('nonfinite_model_output')
    xy_values = xy.detach().to(device='cpu', dtype=torch.float64).numpy()[0]
    if (xy_values < 0).any() or (xy_values >= 1).any():
        return unknown('out_of_range_model_output')
    corner_confidence = torch.sigmoid(visible_logits.detach()).to('cpu').tolist()[0]
    presence_confidence = float(torch.sigmoid(presence_logits.detach()).to('cpu').item())
    visible = tuple(float(value) >= visibility_threshold for value in corner_confidence)
    confidence = tuple(float(value) for value in corner_confidence)
    if presence_confidence < presence_threshold:
        return unknown('low_presence_confidence', visible, confidence, presence_confidence)
    if sum(visible) < min_visible:
        return unknown('insufficient_visible_points', visible, confidence,
                       presence_confidence)
    corners = tuple(
        (float(point[0] * IMAGE_WIDTH), float(point[1] * IMAGE_HEIGHT))
        if is_visible else None
        for point, is_visible in zip(xy_values, visible))
    return KeypointPrediction(session_id, frame_id, 'valid', 'ok', corners, visible,
                              confidence, presence_confidence)


def predict_rgb(model, rgb, *, session_id, frame_id, presence_threshold=0.75,
                visibility_threshold=0.5, min_visible=MIN_VISIBLE_KEYPOINTS):
    observation = FrameObservation(rgb, frame_id, 0.0, session_id)
    parameter = next(model.parameters(), None)
    device = parameter.device if parameter is not None else torch.device('cpu')
    tensor = torch.from_numpy(observation.rgb.copy()).permute(2, 0, 1)
    tensor = tensor.unsqueeze(0).to(device=device, dtype=torch.float32).div_(255.0)
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            output = model(tensor)
    finally:
        model.train(was_training)
    return decode_prediction(
        output, session_id=session_id, frame_id=frame_id,
        presence_threshold=presence_threshold,
        visibility_threshold=visibility_threshold, min_visible=min_visible)


def solve_pose(prediction, solver):
    """Run calibrated geometry using visible points only; preserve all rejects."""
    if not isinstance(prediction, KeypointPrediction):
        raise ValueError('keypoint prediction required')
    if not callable(getattr(solver, 'solve', None)):
        raise ValueError('explicit cuboid pose solver required')
    visible_count = sum(prediction.visible)
    if prediction.status != 'valid':
        return PoseEstimate(False, prediction.reason, visible_count=visible_count)
    points = np.zeros((KEYPOINT_COUNT, 2), dtype=np.float64)
    for index, (point, is_visible) in enumerate(zip(prediction.corners_xy,
                                                     prediction.visible)):
        if is_visible:
            if point is None:
                return PoseEstimate(False, 'invalid_keypoints', visible_count=visible_count)
            points[index] = point
    result = solver.solve(points, np.asarray(prediction.visible, dtype=bool))
    if not isinstance(result, PoseEstimate):
        raise ValueError('pose solver must return PoseEstimate')
    return result


def prediction_to_estimate(prediction, solver):
    """Bind keypoints and solved pose to the exact frame for offline replay.

    TargetEstimate stores eight finite coordinate pairs, so hidden coordinates
    use inert (0, 0) placeholders there. They remain marked invisible and are
    never passed to the geometry solver by ``solve_pose``.
    """
    if not isinstance(prediction, KeypointPrediction):
        raise ValueError('keypoint prediction required')
    pose = solve_pose(prediction, solver)
    corners = tuple(point if point is not None else (0.0, 0.0)
                    for point in prediction.corners_xy)
    valid = prediction.status == 'valid' and pose.valid
    reason = 'ok' if valid else (
        prediction.reason if prediction.status == 'unknown' else pose.reason)
    return TargetEstimate(
        session_id=prediction.session_id,
        frame_id=prediction.frame_id,
        corners_xy=corners,
        visible=prediction.visible,
        corner_confidence=prediction.corner_confidence,
        presence_confidence=prediction.presence_confidence,
        pose=pose,
        valid=valid,
        reason=reason,
    )


def _sha256_file(path):
    import hashlib

    digest = hashlib.sha256()
    with open(path, 'rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def save_checkpoint(model, path, *, metadata):
    import json
    from pathlib import Path

    try:
        clean_metadata = json.loads(json.dumps(metadata, allow_nan=False))
    except (TypeError, ValueError):
        raise ValueError('checkpoint metadata must be finite JSON data') from None
    destination = Path(path)
    if not destination.parent.is_dir():
        raise ValueError('checkpoint parent directory must already exist')
    payload = {
        'format': _CHECKPOINT_FORMAT,
        'state_dict': {key: value.detach().to('cpu')
                       for key, value in model.state_dict().items()},
        'metadata': clean_metadata,
    }
    try:
        with destination.open('xb') as output:
            torch.save(payload, output)
    except FileExistsError:
        raise
    return _sha256_file(destination)


def load_checkpoint(path, *, expected_sha256):
    from pathlib import Path

    checkpoint = Path(path)
    if not isinstance(expected_sha256, str) or len(expected_sha256) != 64:
        raise ValueError('expected checkpoint SHA256 required')
    actual_sha = _sha256_file(checkpoint)
    if actual_sha != expected_sha256:
        raise ValueError('checkpoint SHA256 mismatch')
    try:
        payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
    except (OSError, RuntimeError, ValueError, EOFError):
        raise ValueError('checkpoint cannot be loaded safely') from None
    if (not isinstance(payload, dict) or set(payload) != {'format', 'state_dict', 'metadata'}
            or payload['format'] != _CHECKPOINT_FORMAT
            or not isinstance(payload['state_dict'], dict)
            or not isinstance(payload['metadata'], dict)):
        raise ValueError('unsupported keypoint checkpoint format')
    model = CuboidKeypointNet()
    try:
        model.load_state_dict(payload['state_dict'], strict=True)
    except (KeyError, RuntimeError, TypeError):
        raise ValueError('checkpoint model weights are incompatible') from None
    if not all(torch.isfinite(value).all() for value in model.state_dict().values()):
        raise ValueError('checkpoint contains nonfinite model weights')
    return model, payload['metadata']
