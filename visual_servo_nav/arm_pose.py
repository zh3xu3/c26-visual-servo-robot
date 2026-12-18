"""Arm cruise-pose verification from joint feedback.

``send_servos`` returning True means the bytes reached the transport, not that
the arm reached the commanded pose. This module turns trustworthy joint feedback
into an explicit confirmation so chassis motion never starts on an assumption.
"""
import math

CHANNELS = tuple(range(6))


class PoseVerifier:
    """Confirms the arm sits at ``arm_cruise_pwm`` within a PWM tolerance."""

    def __init__(self, config, *, tolerance_pwm=25, max_age_s=.25):
        if type(tolerance_pwm) not in (int, float) or not math.isfinite(tolerance_pwm) \
                or tolerance_pwm < 0:
            raise ValueError('tolerance_pwm must be a finite non-negative number')
        if type(max_age_s) not in (int, float) or not math.isfinite(max_age_s) \
                or max_age_s <= 0:
            raise ValueError('max_age_s must be a positive finite number')
        self.target = dict(config.arm_cruise_pwm)
        if sorted(self.target) != list(CHANNELS):
            raise ValueError('arm_cruise_pwm must cover channels 0..5')
        self.tolerance_pwm = float(tolerance_pwm)
        self.max_age_s = float(max_age_s)
        self.confirmed = False
        self.last_seq = None

    def check(self, feedback):
        """Feed one joint-feedback sample. Returns True when the pose is proven."""
        if not isinstance(feedback, dict):
            raise ValueError('pose feedback must be an object')
        age = feedback.get('age_s', 0.0)
        if type(age) not in (int, float) or not math.isfinite(age) or age < 0:
            raise ValueError('feedback age must be a finite non-negative number')
        if age > self.max_age_s:
            raise ValueError('pose feedback is stale')
        now = feedback.get('captured_at')
        if type(now) not in (int, float) or not math.isfinite(now):
            raise ValueError('pose feedback needs a finite capture timestamp')

        seq = feedback.get('seq')
        if seq is not None:
            if type(seq) is not int:
                raise ValueError('pose feedback sequence must be an integer')
            if self.last_seq is not None and seq < self.last_seq:
                raise ValueError('pose feedback sequence regressed')
            if self.last_seq is not None and seq == self.last_seq:
                return self.confirmed
            self.last_seq = seq

        positions = feedback.get('positions')
        if not isinstance(positions, dict):
            raise ValueError('pose feedback needs a positions mapping')
        for channel in CHANNELS:
            key = str(channel)
            if key not in positions:
                # A missing channel is not evidence the joint is in place.
                self.confirmed = False
                return False
            value = positions[key]
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f'joint {channel} position is not a finite number')
            if abs(float(value) - self.target[channel]) > self.tolerance_pwm:
                self.confirmed = False
                return False

        self.confirmed = True
        return True


def command_and_verify_cruise(link, config, verifier, *, motion_enabled=False,
                              duration_ms=1000, feedback_stream=None, clock=None,
                              timeout_s=3.0, poll_s=.05, sleep=None):
    """Command the cruise pose and wait for feedback to confirm it.

    Returns False in dry-run (nothing is sent). Raises ``ValueError`` if the pose
    cannot be confirmed before ``timeout_s`` — a fixed sleep is not proof.

    ``clock``/``sleep`` are injectable so tests never block on wall time.
    """
    if not motion_enabled or link is None:
        return False
    if not getattr(link, 'armed', False):
        raise ValueError('cannot move arm to cruise pose while link is disarmed')
    if type(duration_ms) is not int or not 100 <= duration_ms <= 5000:
        raise ValueError('duration_ms must be an integer in 100..5000')
    if feedback_stream is None or not callable(feedback_stream):
        raise ValueError('a feedback stream is required to verify the pose')
    clock = clock or _monotonic
    sleep = sleep or _sleep

    if not link.send_servos(dict(config.arm_cruise_pwm), duration_ms):
        raise ValueError('cruise pose command was not accepted by the transport')

    deadline = clock() + float(timeout_s)
    while True:
        sample = feedback_stream()
        if sample is not None:
            try:
                if verifier.check(sample):
                    return True
            except ValueError:
                # Stale or malformed feedback is not confirmation; keep waiting.
                pass
        if clock() >= deadline:
            raise ValueError('arm cruise pose was not confirmed before the timeout')
        sleep(min(poll_s, max(0., deadline - clock())))


def _monotonic():
    import time
    return time.monotonic()


def _sleep(seconds):
    import time
    time.sleep(seconds)
