"""Still-stand proof from fresh wheel feedback.

Visual alignment says the block is framed, not that the chassis stopped. This
gate turns wheel-speed samples into an explicit "confirmed stopped" proof; until
it reports True, a mode switch or grasp handoff is refused.

Feedback is deliberately hostile-input-safe: malformed, non-finite, stale,
regressing or duplicated samples raise or are ignored rather than being read as
"not moving".
"""
import math

FOUR = 4
# The one clock domain the final-stop decision trusts without a mapping.
COMMON_CLOCK = 'monotonic'


class ClockMapping:
    """Explicit affine mapping from another clock onto the trusted clock.

    ``verified`` is a caller assertion that the mapping was established by an
    independent procedure with a bounded error. It is never inferred from the
    samples themselves: without it a foreign clock stays fail-closed.
    """

    def __init__(self, *, source_clock, trusted_clock, offset_s, error_s,
                 verified=False):
        for name, value in (('source_clock', source_clock),
                            ('trusted_clock', trusted_clock)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f'{name} must be a non-empty string')
        if source_clock == trusted_clock:
            raise ValueError('a clock mapping needs two different clock domains')
        if type(offset_s) not in (int, float) or not math.isfinite(offset_s):
            raise ValueError('offset_s must be a finite number')
        if type(error_s) not in (int, float) or not math.isfinite(error_s) or error_s < 0:
            raise ValueError('error_s must be a finite non-negative number')
        if type(verified) is not bool:
            raise ValueError('verified must be a boolean')
        self.source_clock = source_clock
        self.trusted_clock = trusted_clock
        self.offset_s = float(offset_s)
        self.error_s = float(error_s)
        self.verified = verified

    def to_trusted(self, captured_at):
        return float(captured_at) + self.offset_s


class StopConfirm:
    """Accumulates consecutive fresh near-zero wheel-speed samples."""

    def __init__(self, *, required_samples=3, max_speed=0.01,
                 max_age_s=0.25, feedback_timeout_s=0.3):
        if type(required_samples) is not int or required_samples < 1:
            raise ValueError('required_samples must be a positive integer')
        for name, value in (('max_speed', max_speed), ('max_age_s', max_age_s),
                            ('feedback_timeout_s', feedback_timeout_s)):
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be a positive finite number')
        self.required_samples = required_samples
        self.max_speed = float(max_speed)
        self.max_age_s = float(max_age_s)
        self.feedback_timeout_s = float(feedback_timeout_s)
        self.count = 0
        self.stopped = False
        self.last_seq = None
        self.last_sample_at = None

    def reset(self):
        self.count = 0
        self.stopped = False

    def update(self, sample):
        """Feed one feedback sample. Returns True only on a fresh still-stand."""
        if not isinstance(sample, dict):
            raise ValueError('feedback sample must be an object')
        speeds = sample.get('wheel_speeds')
        if not isinstance(speeds, (list, tuple)) or len(speeds) != FOUR:
            raise ValueError('feedback needs exactly four wheel speeds')
        values = []
        for value in speeds:
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError('wheel speeds must be finite numbers')
            values.append(float(value))

        age = sample.get('age_s', 0.0)
        if type(age) not in (int, float) or not math.isfinite(age) or age < 0:
            raise ValueError('feedback age must be a finite non-negative number')
        if age > self.max_age_s:
            raise ValueError('feedback sample is stale')

        now = sample.get('captured_at')
        if type(now) not in (int, float) or not math.isfinite(now):
            raise ValueError('feedback needs a finite capture timestamp')
        if self.last_sample_at is not None and now < self.last_sample_at:
            raise ValueError('feedback timestamp regressed')

        seq = sample.get('seq')
        if seq is not None:
            if type(seq) is not int:
                raise ValueError('feedback sequence must be an integer')
            if self.last_seq is not None and seq < self.last_seq:
                raise ValueError('feedback sequence regressed')
            if self.last_seq is not None and seq == self.last_seq:
                # A repeated sample is not new evidence of standing still.
                return self.stopped
            self.last_seq = seq

        self.last_sample_at = now

        if max(abs(v) for v in values) <= self.max_speed:
            self.count += 1
        else:
            self.count = 0

        if self.count >= self.required_samples:
            self.stopped = True
        return self.stopped

    def feedback_expired(self, now):
        """True when no acceptable sample has arrived for too long."""
        if type(now) not in (int, float) or not math.isfinite(now):
            raise ValueError('finite clock reading required')
        if self.last_sample_at is None:
            return True
        return now - self.last_sample_at > self.feedback_timeout_s


class PostZeroStopGate:
    """Standstill proof that only counts samples captured *after* a zero command.

    A braking phase may already have proven standstill once; that credit must not
    carry into a later, independent stop. This gate is opened by an explicit
    ``arm(now)`` at the moment the final zero twist is commanded and refuses any
    sample whose capture time predates that instant.

    The arming instant and every sample's capture time must belong to one
    explicitly trusted clock (``clock``, default ``monotonic``). A sample from a
    different clock is refused unless the caller supplies an independently
    verified :class:`ClockMapping` with a bounded error for that exact pair.
    Freshness is measured at control receipt (``received_at``) from the mapped
    capture instant; a source-supplied ``age_s`` can only veto a sample, never
    authorize it.
    """

    def __init__(self, *, required_samples=3, max_speed=0.01, max_age_s=0.25,
                 timeout_s=3.0, clock=COMMON_CLOCK, mappings=None):
        if type(required_samples) is not int or required_samples < 1:
            raise ValueError('required_samples must be a positive integer')
        for name, value in (('max_speed', max_speed), ('max_age_s', max_age_s),
                            ('timeout_s', timeout_s)):
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be a positive finite number')
        if not isinstance(clock, str) or not clock.strip():
            raise ValueError('clock must be a non-empty string')
        if mappings is None:
            mappings = ()
        try:
            mappings = tuple(mappings)
        except TypeError:
            raise ValueError('mappings must be a sequence of ClockMapping objects') from None
        for mapping in mappings:
            if not isinstance(mapping, ClockMapping):
                raise ValueError('mappings must contain ClockMapping objects')
            if mapping.trusted_clock != clock:
                raise ValueError('a clock mapping must target the gate clock')
        self.required_samples = required_samples
        self.max_speed = float(max_speed)
        self.max_age_s = float(max_age_s)
        self.timeout_s = float(timeout_s)
        self.clock = clock
        self._mappings = {m.source_clock: m for m in mappings}
        self.armed_at = None
        self.accepted = 0
        self.confirmed = False
        self.last_seq = None
        self.last_sample_at = None

    def arm(self, now):
        """Open the window at the instant the final zero twist is commanded."""
        if type(now) not in (int, float) or not math.isfinite(now):
            raise ValueError('finite arming timestamp required')
        self.armed_at = float(now)
        self.accepted = 0
        self.confirmed = False
        self.last_seq = None
        self.last_sample_at = None

    def accepts_clock(self, clock):
        """True when a sample on ``clock`` can be compared to this gate's clock."""
        if not isinstance(clock, str) or not clock.strip():
            return False
        if clock == self.clock:
            return True
        mapping = self._mappings.get(clock)
        return bool(mapping is not None and mapping.verified)

    def _mapped_capture(self, sample):
        """Return ``(capture_on_gate_clock, uncertainty_s)`` or raise ValueError."""
        if 'clock' not in sample:
            raise ValueError('feedback must declare its clock domain')
        clock = sample.get('clock')
        captured = sample.get('captured_at')
        if type(captured) not in (int, float) or not math.isfinite(captured):
            raise ValueError('feedback needs a finite capture timestamp')
        if not isinstance(clock, str) or not clock.strip():
            raise ValueError('feedback clock must be a non-empty string')
        if clock == self.clock:
            return float(captured), 0.0
        mapping = self._mappings.get(clock)
        if mapping is None:
            raise ValueError('feedback clock is not the trusted clock and has no mapping')
        if not mapping.verified:
            raise ValueError('feedback clock mapping is not verified')
        if mapping.error_s > self.max_age_s:
            raise ValueError('feedback clock mapping error exceeds the freshness bound')
        return mapping.to_trusted(captured), mapping.error_s

    def update(self, sample, *, received_at):
        """Feed one post-zero sample as observed at control receipt.

        Raises ``ValueError`` for unusable evidence (caller fails closed). Returns
        True only once the required contiguous samples have been seen.
        """
        if self.armed_at is None:
            raise ValueError('stop gate was never armed by a zero command')
        if (type(received_at) not in (int, float)
                or not math.isfinite(received_at)):
            raise ValueError('finite receipt clock reading required')
        if not isinstance(sample, dict):
            raise ValueError('feedback sample must be an object')
        speeds = sample.get('wheel_speeds')
        if not isinstance(speeds, (list, tuple)) or len(speeds) != FOUR:
            raise ValueError('feedback needs exactly four wheel speeds')
        values = []
        for value in speeds:
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError('wheel speeds must be finite numbers')
            values.append(float(value))

        age = sample.get('age_s', 0.0)
        if type(age) not in (int, float) or not math.isfinite(age) or age < 0:
            raise ValueError('feedback age must be a finite non-negative number')
        if age > self.max_age_s:
            raise ValueError('feedback sample is stale')

        now, uncertainty = self._mapped_capture(sample)
        if now - uncertainty <= self.armed_at:
            # Captured before (or not provably after) the final zero command.
            raise ValueError('feedback predates the final zero command')
        # Use the pessimistic end of the mapping error band on both checks: the
        # true capture may be as old as ``now - uncertainty`` and as late as
        # ``now + uncertainty``.
        oldest_age = received_at - now + uncertainty
        if oldest_age > self.max_age_s:
            raise ValueError('feedback sample is stale at receipt')
        if received_at - now + uncertainty < 0:
            raise ValueError('feedback capture is in the future of its receipt')
        if self.last_sample_at is not None:
            if now < self.last_sample_at:
                raise ValueError('feedback timestamp regressed')
            if now == self.last_sample_at:
                # Equal capture time is not new post-zero evidence.
                return self.confirmed
        seq = sample.get('seq')
        # Without a sequence number a repeated sample is indistinguishable from a
        # new one, so it may not add credit toward the stop.
        if type(seq) is not int:
            raise ValueError('feedback needs an integer sequence number')
        if self.last_seq is not None and seq < self.last_seq:
            raise ValueError('feedback sequence regressed')
        if self.last_seq is not None and seq == self.last_seq:
            return self.confirmed
        self.last_seq = seq

        self.last_sample_at = now

        if max(abs(v) for v in values) <= self.max_speed:
            self.accepted += 1
        else:
            self.accepted = 0

        if self.accepted >= self.required_samples:
            self.confirmed = True
        return self.confirmed

    def timed_out(self, now):
        if self.armed_at is None:
            return False
        if type(now) not in (int, float) or not math.isfinite(now):
            raise ValueError('finite clock reading required')
        return now - self.armed_at > self.timeout_s
