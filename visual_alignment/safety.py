"""Five-channel software-only command previews. Never opens a hardware port."""
from dataclasses import dataclass
import math
from numbers import Real
from types import MappingProxyType

import numpy as np


def integer(value):
    return type(value) is int


def finite_number(value):
    return (isinstance(value, Real) and not isinstance(value, bool)
            and math.isfinite(value))


@dataclass(frozen=True)
class MotionConfig:
    channels: tuple
    gripper: int
    limits: dict

    def __post_init__(self):
        channels = tuple(self.channels)
        if (len(channels) != 5 or len(set(channels)) != 5
                or not all(integer(c) and 0 <= c < 255 for c in channels)
                or not integer(self.gripper) or not 0 <= self.gripper < 255
                or self.gripper in channels or set(self.limits) != set(channels)):
            raise ValueError('five explicit motion channels excluding gripper required')
        limits = {}
        for c in channels:
            lo, hi = self.limits[c]
            if not (integer(lo) and integer(hi) and 500 <= lo < hi <= 2500):
                raise ValueError('invalid PWM limits')
            limits[c] = (lo, hi)
        object.__setattr__(self, 'channels', channels)
        object.__setattr__(self, 'limits', MappingProxyType(limits))


class PreviewGateway:
    """Command history is commanded PWM, never measured position.

    Input PWM maps must come from the owning manual-control session. Simulation
    callers supply their own explicit maps; there is deliberately no 1500 default.
    The returned bytes are previews only, not evidence of physical movement.
    """

    def __init__(self, config, session, initial_commands):
        self.config = config
        self.session = session
        self._commands = dict(initial_commands)
        self.enabled = False
        self.reason = 'disabled'
        self._last_frame = -1
        self._last_capture = -math.inf
        self._ready_at = -math.inf
        self._next_at = -math.inf
        self._started = None
        self._steps = 0

    @property
    def commands(self):
        return dict(self._commands)

    def enable(self, now):
        if (not isinstance(self.session, str) or not self.session
                or not finite_number(now)
                or set(self._commands) != set(self.config.channels)
                or any(not integer(p) or not self.config.limits[c][0] <= p <= self.config.limits[c][1]
                       for c, p in self._commands.items())):
            self.stop('invalid_initial')
            raise ValueError('known initial commands and session required')
        if self.enabled:
            raise ValueError('already enabled')
        self.enabled = True
        self.reason = 'enabled_preview_only'
        self._started = now
        self._steps = 0

    def stop(self, reason='manual'):
        self.enabled = False
        self.reason = reason

    def _reject(self, reason):
        self.stop(reason)
        raise ValueError(reason)

    def preview(self, *, session, frame_id, captured_at, now, delta,
                stable, duration_ms):
        if not self.enabled:
            raise ValueError('disabled')
        if not finite_number(now) or not finite_number(captured_at):
            self._reject('invalid_timestamp')
        if session != self.session:
            self._reject('session_mismatch')
        if now < self._started or now - self._started >= 30 or self._steps >= 100:
            self._reject('budget')
        if captured_at < self._started:
            self._reject('frame_before_enable')
        if not integer(frame_id) or frame_id <= self._last_frame or captured_at <= self._last_capture:
            self._reject('frame_not_new')
        if captured_at > now or now - captured_at > 0.300:
            self._reject('stale_or_future_frame')
        if now < self._ready_at:
            self._reject('action_in_flight')
        if captured_at < self._ready_at or stable is not True:
            self._reject('frame_not_settled')
        if now < self._next_at:
            self._reject('update_rate')
        if not integer(duration_ms) or not 1 <= duration_ms <= 9999:
            self._reject('invalid_duration')
        if (not delta or any(not integer(c) or c not in self.config.channels
                             or not integer(d) or abs(d) > 5 for c, d in delta.items())):
            self._reject('invalid_delta')
        proposed = dict(self._commands)
        for c, d in delta.items():
            proposed[c] += d
            lo, hi = self.config.limits[c]
            if not lo <= proposed[c] <= hi:
                self._reject('PWM_limit')
        payload = b'{' + b''.join(
            f'#{c:03d}P{proposed[c]:04d}T{duration_ms:04d}!'.encode('ascii')
            for c in self.config.channels if c in delta) + b'}'
        self._commands = proposed
        self._last_frame = frame_id
        self._last_capture = captured_at
        self._ready_at = now + duration_ms / 1000
        self._next_at = now + 0.2
        self._steps += 1
        return payload


@dataclass(frozen=True)
class AlignmentEstimate:
    """Five normalized errors: lateral x/y, depth, yaw, pitch."""
    error: tuple
    valid: bool
    confidence: float


@dataclass(frozen=True)
class AlignmentStep:
    status: str
    pwm_delta: dict
    preview: bytes | None
    error_norm: float | None


def _solve(matrix, vector):
    """Small Gaussian solver with partial pivoting; matrices here are 5x5."""
    n = len(vector)
    aug = [list(matrix[r]) + [vector[r]] for r in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-14:
            raise ValueError('degenerate response matrix')
        aug[col], aug[pivot] = aug[pivot], aug[col]
        scale = aug[col][col]
        aug[col] = [v / scale for v in aug[col]]
        for row in range(n):
            if row == col:
                continue
            scale = aug[row][col]
            aug[row] = [a - scale * b for a, b in zip(aug[row], aug[col])]
    result = [aug[r][-1] for r in range(n)]
    if not all(math.isfinite(v) for v in result):
        raise ValueError('nonfinite damped solution')
    return result


def _is_full_rank(matrix):
    """Require a numerically stable normalized-error to PWM map.

    Rows use normalized task-error units and columns use commanded microseconds.
    The fixed 1e6 2-norm condition-number ceiling is a software solve threshold;
    it does not establish physical controllability or a safe hardware response.
    """
    try:
        singular_values = np.linalg.svd(
            np.asarray(matrix, dtype=np.float64), compute_uv=False)
    except (np.linalg.LinAlgError, TypeError, ValueError):
        return False
    if (singular_values.shape != (5,)
            or not np.all(np.isfinite(singular_values))
            or singular_values[0] <= 0):
        return False
    return singular_values[-1] / singular_values[0] >= 1e-6


class BoundedAlignmentController:
    """Local damped least-squares simulator over a frozen 5x5 response matrix.

    Matrix rows are normalized task-error units and columns are commanded
    microseconds. It must be estimated separately in simulation/field work.
    This controller can only ask PreviewGateway to format a dry-run preview.
    """

    def __init__(self, gateway, response_matrix, *, damping=0.05,
                 min_confidence=0.7, tolerance=1.0, growth_epsilon=0.01):
        matrix = tuple(tuple(float(v) for v in row) for row in response_matrix)
        if (len(matrix) != 5 or any(len(row) != 5 for row in matrix)
                or not all(math.isfinite(v) for row in matrix for v in row)):
            raise ValueError('response matrix must be finite 5x5')
        if not _is_full_rank(matrix):
            raise ValueError('degenerate response matrix')
        if (not finite_number(damping) or damping <= 0
                or not finite_number(min_confidence) or not 0 <= min_confidence <= 1
                or not finite_number(tolerance) or tolerance <= 0
                or not finite_number(growth_epsilon) or growth_epsilon < 0):
            raise ValueError('invalid controller thresholds')
        if not isinstance(gateway, PreviewGateway) or not gateway.enabled:
            raise ValueError('enabled preview gateway required')
        self.gateway = gateway
        self.matrix = matrix
        self.damping = damping
        self.min_confidence = min_confidence
        self.tolerance = tolerance
        self.growth_epsilon = growth_epsilon
        self._last_frame = -1
        self._last_capture = -math.inf
        self._last_error_norm = None
        self._increases = 0
        self._aligned_since = None
        self._aligned_count = 0
        self._steps = 0

    def _stop(self, reason, error_norm=None):
        self.gateway.stop(reason)
        return AlignmentStep(reason, {}, None, error_norm)

    def _damped_delta(self, error):
        # delta = -J.T (J J.T + lambda^2 I)^-1 error
        jjt = [[sum(self.matrix[r][k] * self.matrix[c][k] for k in range(5))
                + (self.damping * self.damping if r == c else 0.0)
                for c in range(5)] for r in range(5)]
        solved = _solve(jjt, list(error))
        delta = [-sum(self.matrix[r][c] * solved[r] for r in range(5))
                 for c in range(5)]
        return [max(-5.0, min(5.0, v)) for v in delta]

    def observe(self, estimate, *, session, frame_id, captured_at, now,
                stable, duration_ms):
        if not self.gateway.enabled:
            raise ValueError('gateway disabled')
        try:
            error_values = tuple(estimate.error)
        except (AttributeError, TypeError):
            error_values = ()
        if (not isinstance(estimate, AlignmentEstimate) or estimate.valid is not True
                or not finite_number(estimate.confidence)
                or not 0 <= estimate.confidence <= 1
                or estimate.confidence < self.min_confidence
                or len(error_values) != 5
                or not all(finite_number(v) for v in error_values)):
            return self._stop('unknown_observation')
        if session != self.gateway.session:
            return self._stop('session_mismatch')
        if (type(frame_id) is not int or frame_id <= self._last_frame
                or not finite_number(now) or not finite_number(captured_at)
                or captured_at <= self._last_capture or captured_at > now
                or now - captured_at > 0.300 or captured_at < self.gateway._started):
            return self._stop('invalid_observation_time')
        if now < self.gateway._ready_at:
            return self._stop('action_in_flight')
        if captured_at < self.gateway._ready_at or stable is not True:
            return self._stop('frame_not_settled')
        if now < self.gateway._next_at:
            return self._stop('update_rate')
        if now - self.gateway._started >= 30 or self._steps >= 100:
            return self._stop('budget')

        error = tuple(float(v) for v in error_values)
        norm = math.sqrt(sum(v * v for v in error))
        if self._last_error_norm is not None:
            if norm > self._last_error_norm + self.growth_epsilon:
                self._increases += 1
            else:
                self._increases = 0
        if self._increases >= 3:
            return self._stop('error_increasing', norm)
        self._last_error_norm = norm
        self._last_frame = frame_id
        self._last_capture = captured_at
        self._steps += 1

        if all(abs(v) <= self.tolerance for v in error):
            self._aligned_since = captured_at if self._aligned_since is None else self._aligned_since
            self._aligned_count += 1
            if self._aligned_count >= 5 and captured_at - self._aligned_since >= 1.0:
                return self._stop('aligned', norm)
            return AlignmentStep('verifying_alignment', {}, None, norm)

        self._aligned_since = None
        self._aligned_count = 0
        raw = self._damped_delta(error)
        rounded = [int(math.copysign(math.floor(abs(v) + 0.5), v)) for v in raw]
        # Sub-microsecond proposals settle without fabricating a PWM change.
        delta = {channel: step for channel, step in zip(self.gateway.config.channels, rounded)
                 if step != 0}
        if not delta:
            return self._stop('no_resolvable_motion', norm)
        try:
            preview = self.gateway.preview(session=session, frame_id=frame_id,
                captured_at=captured_at, now=now, delta=delta,
                stable=stable, duration_ms=duration_ms)
        except ValueError:
            raise
        return AlignmentStep('adjusting', delta, preview, norm)
