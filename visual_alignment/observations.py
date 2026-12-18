"""Immutable RGB observations and explicitly session-scoped frame history."""
from collections import deque
from dataclasses import dataclass

import numpy as np

from .geometry import PoseEstimate
from .safety import finite_number


@dataclass(frozen=True)
class FrameObservation:
    rgb: np.ndarray
    frame_id: int
    captured_at: float
    session_id: str

    def __post_init__(self):
        try:
            image = np.asarray(self.rgb)
        except (TypeError, ValueError):
            raise ValueError('RGB frame must be a uint8 image') from None
        if image.shape != (240, 320, 3) or image.dtype != np.uint8:
            raise ValueError('RGB frame must have shape 240x320x3 and uint8 dtype')
        if type(self.frame_id) is not int or self.frame_id < 0:
            raise ValueError('nonnegative integer frame id required')
        if not finite_number(self.captured_at) or self.captured_at < 0:
            raise ValueError('finite nonnegative capture time required')
        if not isinstance(self.session_id, str) or not self.session_id.strip():
            raise ValueError('explicit session id required')
        immutable = np.frombuffer(image.tobytes(order='C'), dtype=np.uint8).reshape(240, 320, 3)
        object.__setattr__(self, 'rgb', immutable)


class FrameWindow:
    """Bounded history that refuses session changes until an explicit reset."""

    def __init__(self, session_id, *, max_frames=8):
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError('explicit session id required')
        if type(max_frames) is not int or max_frames < 1:
            raise ValueError('positive integer window size required')
        self.session_id = session_id
        self.max_frames = max_frames
        self._frames = deque(maxlen=max_frames)

    def append(self, observation):
        if not isinstance(observation, FrameObservation):
            raise ValueError('FrameObservation required')
        if observation.session_id != self.session_id:
            raise ValueError('frame belongs to another session')
        if self._frames:
            previous = self._frames[-1]
            if (observation.frame_id <= previous.frame_id
                    or observation.captured_at <= previous.captured_at):
                raise ValueError('frame id and capture time must increase')
        self._frames.append(observation)

    def reset(self, session_id):
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError('explicit session id required')
        self.session_id = session_id
        self._frames.clear()

    def snapshot(self):
        return tuple(self._frames)


@dataclass(frozen=True)
class TargetEstimate:
    """Keypoints and geometry tied to the exact frame/session they describe."""
    session_id: str
    frame_id: int
    corners_xy: tuple
    visible: tuple
    corner_confidence: tuple
    presence_confidence: float
    pose: PoseEstimate
    valid: bool
    reason: str

    def __post_init__(self):
        if not isinstance(self.session_id, str) or not self.session_id.strip():
            raise ValueError('explicit session id required')
        if type(self.frame_id) is not int or self.frame_id < 0:
            raise ValueError('nonnegative integer frame id required')
        try:
            corners = tuple(tuple(point) for point in self.corners_xy)
            visibility = tuple(self.visible)
            confidence = tuple(self.corner_confidence)
        except TypeError:
            raise ValueError('eight corner observations required') from None
        if (len(corners) != 8 or any(len(point) != 2 for point in corners)
                or not all(finite_number(value) for point in corners for value in point)):
            raise ValueError('finite image coordinates for eight corners required')
        if len(visibility) != 8 or not all(type(value) is bool for value in visibility):
            raise ValueError('eight boolean visibility values required')
        if (len(confidence) != 8
                or not all(finite_number(value) and 0 <= value <= 1 for value in confidence)
                or not finite_number(self.presence_confidence)
                or not 0 <= self.presence_confidence <= 1):
            raise ValueError('corner and presence confidence must be in [0, 1]')
        if not isinstance(self.pose, PoseEstimate) or type(self.valid) is not bool:
            raise ValueError('pose result and explicit validity required')
        if not isinstance(self.reason, str) or not self.reason:
            raise ValueError('explicit estimate reason required')
        visible_count = sum(visibility)
        if self.pose.visible_count != visible_count:
            raise ValueError('pose and keypoint visibility counts disagree')
        if self.valid and (not self.pose.valid or visible_count < 6 or self.reason != 'ok'):
            raise ValueError('valid estimate requires a usable pose and six visible corners')
        if not self.valid and self.reason == 'ok':
            raise ValueError('invalid estimate cannot use the ok reason')
        object.__setattr__(self, 'corners_xy', tuple(
            tuple(float(value) for value in point) for point in corners))
        object.__setattr__(self, 'visible', visibility)
        object.__setattr__(self, 'corner_confidence', tuple(float(v) for v in confidence))
        object.__setattr__(self, 'presence_confidence', float(self.presence_confidence))

    def matches(self, observation):
        return (isinstance(observation, FrameObservation)
                and observation.session_id == self.session_id
                and observation.frame_id == self.frame_id)
