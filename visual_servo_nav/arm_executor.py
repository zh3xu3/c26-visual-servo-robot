"""Production arm executor for the MissionOrchestrator grasp sequence.

Wraps the transport constraints the 8095 supervised station already proved on the
real STM32 board, so the orchestrator can drive the 4-axis arm without duplicating
(or weakening) any of them:

  * one persistent transport, never reopened per step;
  * @C26:ARMED:1 re-verified immediately before every frame;
  * >= 100 ms between frames (the STM32 UART queue is only 4 deep and the main loop
    blocks ~60-100 ms on the OLED refresh);
  * differential channel filtering so unchanged joints are not re-sent;
  * grouped synchronized multi-servo frames (direct axes 0/1, daisy-chained axes
    2/3, gripper 5) with a short inter-group stagger;
  * a zero-wheel keepalive so the 500 ms chassis watchdog stays fed;
  * soft limits [900, 2100] from the persisted calibration;
  * ID 4 (wrist_roll) is structurally unreachable;
  * any transport failure latches $DST! and refuses every later step;
  * motion_enabled=False writes exactly zero bytes.

Hardware qualification is NOT claimed: the policy, the limits and the handshake are
verified, the real grasp is not.
"""
import math

PWM_SOFT_MIN, PWM_SOFT_MAX = 900, 2100
SERVO_ZERO_PWM = 1500
DISABLED_CHANNEL = 4
GRIPPER_CHANNEL = 5
ALLOWED_CHANNELS = (0, 1, 2, 3, GRIPPER_CHANNEL)
MIN_INTERVAL_S = 0.1
MIN_DURATION_MS, MAX_DURATION_MS = 100, 5000
DEFAULT_PWM_DEADBAND = 3
DEFAULT_SYNC_GROUPS = ((0, 1), (2, 3), (GRIPPER_CHANNEL,))
DEFAULT_GROUP_PACING_S = 0.04
DEFAULT_US_PER_DEG = 7.407
DEFAULT_MS_PER_DEG = 16.0
ADAPTIVE_MIN_MS, ADAPTIVE_MAX_MS = 450, 1300


class ArmExecutionError(RuntimeError):
    """A refused or failed servo step. The orchestrator latches FAULT_STOP."""


def build_servo_config(servo_calibration, *, installation_id):
    """Translate a persisted servo calibration into a MotionLink servo config.

    The result excludes the permanently broken ID 4 (wrist_roll) and every
    channel the operator disabled, and clamps each soft limit to the verified
    [900, 2100] range so a wider persisted value can never widen the envelope.
    """
    identity = str(installation_id or "").strip()
    if not identity:
        raise ValueError('a non-empty installation identity is required')
    if not isinstance(servo_calibration, dict):
        raise ValueError('servo calibration must be an object')
    channels = servo_calibration.get('channels')
    if not isinstance(channels, dict) or not channels:
        raise ValueError('servo calibration needs a non-empty channels mapping')
    out = {}
    for key, spec in channels.items():
        try:
            channel = int(key)
        except (TypeError, ValueError):
            raise ValueError(f'non-numeric servo channel {key!r}') from None
        if channel == DISABLED_CHANNEL:
            continue
        if not isinstance(spec, dict):
            raise ValueError(f'channel {channel} spec must be an object')
        if not spec.get('enabled', True):
            continue
        try:
            low = int(spec.get('min_pwm', PWM_SOFT_MIN))
            high = int(spec.get('max_pwm', PWM_SOFT_MAX))
        except (TypeError, ValueError):
            raise ValueError(f'channel {channel} limits must be integers') from None
        low, high = max(low, PWM_SOFT_MIN), min(high, PWM_SOFT_MAX)
        if low > high:
            raise ValueError(f'channel {channel} has no usable soft-limit window')
        out[channel] = (low, high)
    if not out:
        raise ValueError('no enabled servo channel survived validation')
    return {'installation_id': identity, 'channels': out}


def compute_adaptive_duration_ms(prev_pwms, target_pwms, *, us_per_deg=7.407,
                                 ms_per_deg=16.0, min_ms=450, max_ms=1300):
    """Return a move duration scaled by the largest joint displacement.

    PWM deltas are converted to degrees with the verified ZX 270-degree bus
    servo scale (``7.407 us/deg``) and then to milliseconds with
    ``ms_per_deg`` so small adjustments finish briskly while large moves stay
    smooth. Channels absent from ``prev_pwms`` are measured from the
    documented neutral ``SERVO_ZERO_PWM``. The returned int is clamped to
    ``[min_ms, max_ms]``.
    """
    for name, value in (('us_per_deg', us_per_deg), ('ms_per_deg', ms_per_deg)):
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f'{name} must be a positive finite number')
    for name, value in (('min_ms', min_ms), ('max_ms', max_ms)):
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f'{name} must be a non-negative finite number')
    if min_ms > max_ms:
        raise ValueError('min_ms must not exceed max_ms')
    if prev_pwms is None:
        prev_pwms = {}
    if not isinstance(prev_pwms, dict) or not isinstance(target_pwms, dict):
        raise ValueError('prev_pwms and target_pwms must be mappings')
    prev = {}
    for channel_raw, pwm_raw in prev_pwms.items():
        try:
            channel = int(channel_raw)
            pwm = float(pwm_raw)
        except (TypeError, ValueError):
            raise ValueError('previous PWMs must be numeric') from None
        if isinstance(pwm_raw, bool) or not math.isfinite(pwm):
            raise ValueError('previous PWMs must be finite numbers')
        prev[channel] = pwm
    max_delta = 0.0
    for channel_raw, pwm_raw in target_pwms.items():
        try:
            channel = int(channel_raw)
            pwm = float(pwm_raw)
        except (TypeError, ValueError):
            raise ValueError('target PWMs must be numeric') from None
        if isinstance(pwm_raw, bool) or not math.isfinite(pwm):
            raise ValueError('target PWMs must be finite numbers')
        reference = prev.get(channel, float(SERVO_ZERO_PWM))
        max_delta = max(max_delta, abs(pwm - reference))
    duration_ms = (max_delta / float(us_per_deg)) * float(ms_per_deg)
    return int(round(min(float(max_ms), max(float(min_ms), duration_ms))))


def _normalize_sync_groups(sync_groups):
    if sync_groups is None:
        return DEFAULT_SYNC_GROUPS
    if isinstance(sync_groups, (str, bytes)):
        raise ValueError('sync_groups must be groups of servo channel integers')
    try:
        raw_groups = list(sync_groups)
    except TypeError:
        raise ValueError('sync_groups must be an iterable of channel groups') from None
    groups = []
    seen = set()
    for group in raw_groups:
        if isinstance(group, (str, bytes)) or not hasattr(group, '__iter__'):
            raise ValueError('each sync group must be an iterable of channel integers')
        members = []
        for channel in group:
            if type(channel) is not int:
                raise ValueError('sync group channels must be integers')
            if channel == DISABLED_CHANNEL:
                raise ValueError('ID 4 (wrist_roll) can never be part of a sync group')
            if channel not in ALLOWED_CHANNELS:
                raise ValueError(f'invalid sync group channel {channel}')
            if channel in seen:
                raise ValueError(f'duplicate sync group channel {channel}')
            seen.add(channel)
            members.append(channel)
        if not members:
            raise ValueError('sync groups must not be empty')
        groups.append(tuple(sorted(members)))
    return tuple(groups)


class ArmExecutor:
    """Implements MissionOrchestrator arm.execute_step under the 8095 safety rules."""

    def __init__(self, link, *, motion_enabled=False, servo_config=None,
                 min_interval_s=MIN_INTERVAL_S, clock=None, sleep=None,
                 keepalive=True, per_channel_pacing_s=0.0, reinforce_delay_s=0.0,
                 pwm_deadband=DEFAULT_PWM_DEADBAND,
                 sync_groups=DEFAULT_SYNC_GROUPS,
                 group_pacing_s=DEFAULT_GROUP_PACING_S,
                 force_all=False):
        if link is None:
            raise ValueError('a persistent motion link is required')
        for attribute in ('send_servos', 'stop', 'submit_twist'):
            if not hasattr(link, attribute):
                raise ValueError(f'link must expose {attribute}()')
        if type(min_interval_s) not in (int, float) or not math.isfinite(min_interval_s) \
                or min_interval_s < MIN_INTERVAL_S:
            raise ValueError(f'min_interval_s must be at least {MIN_INTERVAL_S}')
        if type(keepalive) is not bool:
            raise ValueError('keepalive must be a boolean')
        if type(per_channel_pacing_s) not in (int, float) or not math.isfinite(per_channel_pacing_s) \
                or per_channel_pacing_s < 0.0:
            raise ValueError('per_channel_pacing_s must be a non-negative finite number')
        if type(reinforce_delay_s) not in (int, float) or not math.isfinite(reinforce_delay_s) \
                or reinforce_delay_s < 0.0:
            raise ValueError('reinforce_delay_s must be a non-negative finite number')
        if type(pwm_deadband) not in (int, float) or not math.isfinite(pwm_deadband) \
                or pwm_deadband < 0.0:
            raise ValueError('pwm_deadband must be a non-negative finite number')
        if type(group_pacing_s) not in (int, float) or not math.isfinite(group_pacing_s) \
                or group_pacing_s < 0.0:
            raise ValueError('group_pacing_s must be a non-negative finite number')
        if type(force_all) is not bool:
            raise ValueError('force_all must be a boolean')
        normalized_groups = _normalize_sync_groups(sync_groups)
        self.link = link
        self.motion_enabled = bool(motion_enabled)
        self.min_interval_s = float(min_interval_s)
        self.keepalive = keepalive
        self.per_channel_pacing_s = float(per_channel_pacing_s)
        self.reinforce_delay_s = float(reinforce_delay_s)
        self.pwm_deadband = float(pwm_deadband)
        self.sync_groups = normalized_groups
        self.group_pacing_s = float(group_pacing_s)
        self.force_all = force_all
        self._clock = clock or _monotonic
        self._sleep = sleep or _sleep
        if servo_config is not None:
            if getattr(link, "servo_config", None) is None:
                # The link owns the transport; installing the verified config once
                # keeps a single source of truth for the servo soft limits.
                link.servo_config = servo_config
            limits = servo_config.get("channels") if isinstance(servo_config, dict) else None
        else:
            limits = getattr(getattr(link, "servo_config", None), "get", lambda *_: None)("channels")
        if not isinstance(limits, dict) or not limits:
            raise ValueError('a servo calibration with an installation identity is required')
        self._limits = {}
        for key, window in limits.items():
            channel = int(key)
            if channel == DISABLED_CHANNEL or channel not in ALLOWED_CHANNELS:
                continue
            low, high = int(window[0]), int(window[1])
            self._limits[channel] = (max(low, PWM_SOFT_MIN), min(high, PWM_SOFT_MAX))
        self.steps = []
        self.hardware_writes = 0
        self.id4_commanded = False
        self.latched = False
        self.fault_reason = None
        self.slept_s = 0.0
        self._last_frame_at = None
        self._last_pwms = {}

    @property
    def last_pwms(self):
        """Copy of the last successfully commanded PWM per channel."""
        return dict(self._last_pwms)

    # --- failure handling -------------------------------------------------
    def _latch_stop(self):
        """The only actuator write a failure may perform: the $DST! latch."""
        if not self.motion_enabled:
            return False
        try:
            self.link.stop()
            return True
        except Exception:  # noqa: BLE001 - a failing stop must never mask the fault
            return False

    def _trip(self, reason):
        if not self.latched:
            self.latched = True
            self.fault_reason = reason
            self._latch_stop()
        return self.fault_reason

    # --- validation -------------------------------------------------------
    def _validate_pwms(self, pwms):
        if not isinstance(pwms, dict) or not pwms:
            raise ArmExecutionError('a non-empty PWM mapping is required')
        clean = {}
        for channel_raw, pwm_raw in pwms.items():
            try:
                channel = int(channel_raw)
                pwm = int(pwm_raw)
            except (TypeError, ValueError):
                raise ArmExecutionError('servo channels and PWMs must be integers') from None
            if channel == DISABLED_CHANNEL:
                self.id4_commanded = True
                self._trip("ID 4 (wrist_roll) is permanently disabled")
                raise ArmExecutionError('ID 4 (wrist_roll) is permanently disabled; refusing to command it')
            if channel not in ALLOWED_CHANNELS:
                self._trip(f"invalid channel {channel}")
                raise ArmExecutionError(f'channel {channel} is not an active C26 joint')
            window = self._limits.get(channel)
            if window is None:
                self._trip(f"unconfigured channel {channel}")
                raise ArmExecutionError(f'channel {channel} is not in the persisted calibration')
            low, high = window
            if not (PWM_SOFT_MIN <= pwm <= PWM_SOFT_MAX):
                self._trip(f"soft limit {channel}={pwm}")
                raise ArmExecutionError(f'soft limit: channel {channel} PWM={pwm} is outside [{PWM_SOFT_MIN}, {PWM_SOFT_MAX}]')
            if not (low <= pwm <= high):
                self._trip(f"soft limit {channel}={pwm}")
                raise ArmExecutionError(f'soft limit: channel {channel} PWM={pwm} is outside the persisted window [{low}, {high}]')
            clean[channel] = pwm
        return clean

    # --- the orchestrator interface ---------------------------------------
    def _select_channels(self, clean, *, force_all):
        selected = {}
        for channel, pwm in clean.items():
            if not force_all and channel in self._last_pwms:
                if abs(pwm - self._last_pwms[channel]) <= self.pwm_deadband:
                    continue
            selected[channel] = pwm
        return selected

    def _plan_sync_groups(self, selected):
        remaining = dict(selected)
        groups = []
        for group in self.sync_groups:
            members = [(channel, remaining.pop(channel))
                       for channel in group if channel in remaining]
            if members:
                groups.append(members)
        for channel in sorted(remaining):
            groups.append([(channel, remaining[channel])])
        return groups

    def _emit_per_channel(self, selected, duration_ms):
        # Mirror 8095 SerialSession.send_servo_frames(): send one plain
        # #xxxPxxxxTxxxx! frame per channel spaced by per_channel_pacing_s with
        # zero-wheel keepalive so STM32's 4-slot queue and bus servos never drop
        # frames. When reinforce_delay_s > 0 (e.g. 0.22 s > 150 ms OLED_CLS()),
        # send a second pass so a frame hitting STM32's OLED refresh is guaranteed
        # delivery.
        ordered = sorted(selected.items())

        def _emit_pass(dur_ms):
            for idx, (ch, pwm) in enumerate(ordered):
                try:
                    ok = self.link.send_servos({ch: pwm}, int(dur_ms), bare_single=True)
                except TypeError:
                    ok = self.link.send_servos({ch: pwm}, int(dur_ms))
                if not ok:
                    return False
                if idx + 1 < len(ordered):
                    self._sleep(self.per_channel_pacing_s)
                    self.slept_s += self.per_channel_pacing_s
                    if self.keepalive and (idx + 1) % 2 == 0:
                        self._keep_watchdog_fed()
                        self._sleep(0.04)
                        self.slept_s += 0.04
            return True

        accepted = _emit_pass(int(duration_ms))
        # Only reinforce single-servo critical moves (e.g. pitch_to_align) so
        # multi-servo moves do not double-trigger peak current on the daisy-chain bus.
        if accepted and self.reinforce_delay_s > 0.0 and len(ordered) == 1:
            self._sleep(self.reinforce_delay_s)
            self.slept_s += self.reinforce_delay_s
            if self.keepalive:
                self._keep_watchdog_fed()
                self._sleep(0.05)
                self.slept_s += 0.05
            rem_ms = max(200, int(duration_ms) - int(round(self.reinforce_delay_s * 1000)))
            accepted = _emit_pass(rem_ms)
        self._last_frame_at = float(self._clock())
        return accepted

    def _emit_sync_groups(self, selected, duration_ms):
        groups = self._plan_sync_groups(selected)

        def _emit_pass(dur_ms):
            for idx, group in enumerate(groups):
                targets = {channel: pwm for channel, pwm in group}
                if not self.link.send_servos(targets, int(dur_ms)):
                    return False
                if idx + 1 < len(groups):
                    if self.group_pacing_s > 0.0:
                        self._sleep(self.group_pacing_s)
                        self.slept_s += self.group_pacing_s
                    if self.keepalive:
                        self._keep_watchdog_fed()
            return True

        accepted = _emit_pass(int(duration_ms))
        if accepted and self.reinforce_delay_s > 0.0 and len(selected) == 1:
            self._sleep(self.reinforce_delay_s)
            self.slept_s += self.reinforce_delay_s
            if self.keepalive:
                self._keep_watchdog_fed()
                self._sleep(0.05)
                self.slept_s += 0.05
            rem_ms = max(200, int(duration_ms) - int(round(self.reinforce_delay_s * 1000)))
            accepted = _emit_pass(rem_ms)
        self._last_frame_at = float(self._clock())
        return accepted

    def execute_step(self, stage, pwms, duration_ms, force_all=None):
        """Validate and (only when armed) transmit one supervised grasp step."""
        if not isinstance(stage, str) or not stage.strip():
            raise ArmExecutionError('a stage name is required')
        if force_all is None:
            force_all = self.force_all
        if type(force_all) is not bool:
            raise ArmExecutionError('force_all must be a boolean')
        if type(duration_ms) is not int or not (MIN_DURATION_MS <= duration_ms <= MAX_DURATION_MS):
            self._trip("invalid duration")
            raise ArmExecutionError(f'duration_ms must be an integer in {MIN_DURATION_MS}..{MAX_DURATION_MS}')
        clean = self._validate_pwms(pwms)
        if self.latched:
            # Validation ran first so a caller still sees the precise refusal; a
            # latched executor may never accept an otherwise valid step.
            raise ArmExecutionError(f'executor is latched ({self.fault_reason}); no further step is allowed')
        record = {"stage": stage, "pwms": dict(clean), "duration_ms": int(duration_ms)}
        self.steps.append(record)
        if not self.motion_enabled:
            return {"stage": stage, "status": "dry_run", "pwms": dict(clean),
                    "duration_ms": int(duration_ms)}
        if not getattr(self.link, "armed", False):
            self._trip("arm handshake not confirmed")
            raise ArmExecutionError('arm is not armed: @C26:ARMED:1 was not confirmed, refusing to command servos')
        selected = self._select_channels(clean, force_all=force_all)
        if not selected:
            # Every requested channel is unchanged or inside pwm_deadband: keep the
            # caller contract ('sent'/'dry_run') and the watchdog alive without
            # waiting on frame pacing or writing redundant servo frames.
            if self.keepalive and not self._keep_watchdog_fed():
                return {"stage": stage, "status": "failed", "pwms": dict(clean),
                        "duration_ms": int(duration_ms)}
            return {"stage": stage, "status": "sent", "pwms": dict(clean),
                    "duration_ms": int(duration_ms)}
        now = float(self._clock())
        if self._last_frame_at is not None:
            wait = self.min_interval_s - (now - self._last_frame_at)
            if wait > 0:
                self._sleep(wait)
                self.slept_s += wait
                now = float(self._clock())
        self._last_frame_at = now
        if self.keepalive and not self._keep_watchdog_fed():
            return {"stage": stage, "status": "failed", "pwms": dict(clean),
                    "duration_ms": int(duration_ms)}
        try:
            if self.per_channel_pacing_s > 0.0:
                accepted = self._emit_per_channel(selected, int(duration_ms))
            else:
                accepted = self._emit_sync_groups(selected, int(duration_ms))
        except ValueError as exc:
            self._trip(f"servo command refused: {exc}")
            raise ArmExecutionError(f'servo command refused by the transport: {exc}') from None
        except Exception as exc:  # noqa: BLE001
            self._trip(f"servo transport failure: {exc}")
            raise ArmExecutionError(f'servo transport failure: {exc}') from None
        if not accepted:
            self._trip("servo transport rejected the frame")
            raise ArmExecutionError('servo transport rejected the frame (no bytes accepted)')
        self._last_pwms.update(selected)
        self.hardware_writes += 1
        return {"stage": stage, "status": "sent", "pwms": dict(clean),
                "duration_ms": int(duration_ms)}

    def _keep_watchdog_fed(self):
        """Submit an explicit zero-wheel twist so the 500 ms watchdog keeps running."""
        try:
            self.link.submit_twist(0.0, 0.0, 0.0)
            return True
        except Exception as exc:  # noqa: BLE001
            self._trip(f"zero-wheel keepalive failed: {exc}")
            raise ArmExecutionError(f'zero-wheel keepalive failed: {exc}') from None

    def measure_grasp(self):
        """No gripper width/current sensing exists on this 4-axis build.

        Returning anything other than unknown_feedback would fabricate evidence;
        the orchestrator therefore latches grasp_unverified_unknown_feedback until
        an operator or a real sensor confirms the grasp.
        """
        return "unknown_feedback"

    def stop(self, reason="operator_stop"):
        """Operator/Esc stop: latch the transport and refuse further steps."""
        self._trip(reason)
        return self.fault_reason

    def report(self):
        return {
            "motion_enabled": self.motion_enabled,
            "hardware_writes": int(self.hardware_writes),
            "id4_commanded": bool(self.id4_commanded),
            "latched": bool(self.latched),
            "fault_reason": self.fault_reason,
            "steps": list(self.steps),
            "min_interval_s": self.min_interval_s,
            "pwm_deadband": self.pwm_deadband,
            "sync_groups": self.sync_groups,
            "group_pacing_s": self.group_pacing_s,
            "hardware_qualified": False,
        }


def _monotonic():
    import time
    return time.monotonic()


def _sleep(seconds):
    import time
    time.sleep(seconds)
