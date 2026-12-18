"""Dual-mode coordinator: high-res search -> brake & mode switch -> high-FPS grasp.

Phase sequence:
  1. SEARCH_HIGH_RES (mode 'H', 640x480, low FPS):
     - Optional bounded slow rotation search (disabled by default).
     - Requires ``search_confirm_frames`` consecutive detections before approaching.
     - Approaches until canonical ``y_bottom >= y_switch_thresh``.
  2. BRAKE_SWITCH:
     - Commands zero twist and waits ``brake_settle_s`` before switching OpenMV to 'L'.
     - Discards ``warmup_discard_frames`` incoming 'L' frames so AE/AWB settles.
     - Any switch error or timeout latches FAULT_STOP and stops the link.
  3. GRASP_HIGH_FPS (mode 'L', 320x240, high FPS):
     - Delegates to ``ServoSession`` for FINE_ALIGN -> ARRIVED latch.
"""
from dataclasses import dataclass
import math
import time

from .control import ControlLaw
from .runner import ServoSession, ZERO
from .targeting import select_target

MAX_SEARCH_OMEGA = 0.20


def command_arm_cruise_pose(link, config, *, motion_enabled=False, duration_ms=1000):
    """Send fixed ``arm_cruise_pwm`` before chassis motion. No-op in dry-run."""
    if not motion_enabled or link is None:
        return False
    if not getattr(link, 'armed', False):
        raise ValueError('cannot move arm to cruise pose while link is disarmed')
    if type(duration_ms) is not int or not 100 <= duration_ms <= 5000:
        raise ValueError('duration_ms must be an integer in 100..5000')
    return bool(link.send_servos(dict(config.arm_cruise_pwm), duration_ms))


@dataclass(frozen=True)
class DualModeConfig:
    enable_search_spin: bool = False
    search_omega: float = 0.15
    search_timeout_s: float = 35.0
    search_confirm_frames: int = 2
    y_switch_thresh: float = 145.0
    brake_settle_s: float = 0.3
    warmup_discard_frames: int = 3
    switch_timeout_s: float = 2.0

    def __post_init__(self):
        if type(self.enable_search_spin) is not bool:
            raise ValueError('enable_search_spin must be a boolean')
        for name, val, lo, hi in (
            ('search_omega', self.search_omega, 0.0, MAX_SEARCH_OMEGA),
            ('search_timeout_s', self.search_timeout_s, 1.0, 45.0),
            ('y_switch_thresh', self.y_switch_thresh, 1.0, 200.0),
            ('brake_settle_s', self.brake_settle_s, 0.05, 2.0),
            ('switch_timeout_s', self.switch_timeout_s, 0.5, 5.0),
        ):
            if type(val) not in (int, float) or not math.isfinite(val) or not (lo < val <= hi):
                raise ValueError(f'{name} must be finite in ({lo}, {hi}]')
        for name, val, lo, hi in (
            ('search_confirm_frames', self.search_confirm_frames, 1, 10),
            ('warmup_discard_frames', self.warmup_discard_frames, 1, 10),
        ):
            if type(val) is not int or not (lo <= val <= hi):
                raise ValueError(f'{name} must be an integer in {lo}..{hi}')


class DualModeCoordinator:
    """Orchestrates safe resolution switching between 640x480 search and 320x240 grasp."""

    def __init__(self, servo_config, dual_config, link, *, motion_enabled=False,
                 switch_mode=None, emit=None, guard=None, stop_confirm=None,
                 require_stop_confirmation=False, final_stop_gate=None, clock=None,
                 fixed_source=False):
        if motion_enabled and not servo_config.calibrated:
            raise ValueError('refusing to drive an uncalibrated configuration')
        if motion_enabled and link is None:
            raise ValueError('motion requires a motion link')
        if fixed_source and switch_mode is not None:
            raise ValueError('a fixed-source coordinator must not own a mode switch')
        if dual_config.y_switch_thresh >= servo_config.y_bottom_target:
            raise ValueError('y_switch_thresh must be strictly below y_bottom_target')
        self.config = servo_config
        self.dual = dual_config
        self.link = link
        self.motion_enabled = bool(motion_enabled)
        self.switch_mode = switch_mode
        self.emit = emit
        self.guard = guard
        self.stop_confirm = stop_confirm
        self.require_stop_confirmation = bool(require_stop_confirmation)
        self.fixed_source = bool(fixed_source)
        self._final_stop_gate = final_stop_gate
        # The trusted control clock. Production passes ``time.monotonic``; a
        # replay fixture may inject its own so capture and zero share one
        # timeline. Without one, the caller's frame receipt timestamp is used.
        self._clock = clock

        self.phase = 'SEARCH_HIGH_RES'
        self.latched = False
        self.stop_reason = None
        self._halted = False
        self.grasp_handoff_ready = False

        self._settle_gate = None
        self._settle_done = False
        self._settle_armed_at = None
        self._settle_grace_pending = False

        self._first_ts = None
        self._last_ts = None
        self._search_law = ControlLaw(servo_config)
        # The coordinator owns the terminal decision: with a final standstill gate
        # the inner session must not stop the link when the block is merely framed.
        self._grasp_session = ServoSession(
            servo_config, link, motion_enabled=motion_enabled,
            defer_terminal=final_stop_gate is not None and bool(motion_enabled))

        self._confirm_streak = 0
        self._locked = False
        self._previous_box = None
        self._last_visible_at = None
        self._last_frame_id = None
        self._mode_generation = 0

        self._brake_started_at = None
        self._switch_requested = False
        self._warmup_discarded = 0
        self.blocked_reason = None

    def _halt(self):
        if not self._halted and self.motion_enabled and self.link is not None:
            self._halted = True
            self.link.stop()

    def _latch(self, reason):
        self.latched = True
        self.stop_reason = reason
        self._halt()

    def _publish(self, vx, vy, omega, scan=None):
        """Publish a twist only when the obstacle guard and arming both allow it."""
        if not self.motion_enabled or self.link is None:
            return False
        if not getattr(self.link, 'armed', True):
            return False
        if self.guard is not None and any((vx, vy, omega)):
            allowed, action, reason = self.guard.gate(vx, vy, omega, scan or {})
            if not allowed:
                self.blocked_reason = {'action': action, 'reason': reason}
                self.link.submit_twist(0., 0., 0.)
                return False
        self.blocked_reason = None
        self.link.submit_twist(vx, vy, omega)
        return True

    def _emit_row(self, state, reason, now, *, cx=None, y_bottom=None,
                  err_x=None, err_y=None, vx=0.0, vy=0.0, omega=0.0, visible=False):
        elapsed = 0.0 if self._first_ts is None else now - self._first_ts
        row = {
            'phase': self.phase,
            'state': state,
            'reason': reason,
            'cx': cx,
            'y_bottom': y_bottom,
            'err_x': err_x,
            'err_y': err_y,
            'vx': vx,
            'vy': vy,
            'omega': omega,
            'target_visible': bool(visible),
            'elapsed_s': elapsed,
            'latched': self.latched,
            'motion_enabled': self.motion_enabled,
        }
        if self.emit is not None:
            self.emit(row)
        return row

    def update(self, frame, lidar_front_m=None, *, scan=None, feedback=None,
               received_at=None):
        now = float(frame['captured_at'])
        # The instant this control step received the sample. Freshness is judged
        # here, not at camera capture, so transport/queue delay cannot be hidden.
        if received_at is None:
            receipt = now
        elif type(received_at) not in (int, float) or not math.isfinite(received_at):
            # An unusable receipt stamp must fail closed, not fall back to now.
            receipt = float('nan')
        else:
            receipt = float(received_at)
        age = float(frame.get('age_s', 0.0))
        mode = frame.get('mode', 'H')
        frame_id = frame.get('frame_id')

        if self._first_ts is None:
            self._first_ts = now

        if self.latched:
            state = 'ARRIVED' if self.stop_reason == 'arrived' else 'FAULT_STOP'
            return self._emit_row(state, self.stop_reason, now)

        if self._last_ts is not None and now < self._last_ts:
            self._latch('timestamp_regression')
            return self._emit_row('FAULT_STOP', 'timestamp_regression', now)
        if age >= self.config.frame_max_age_s:
            self._latch('stale_frame')
            return self._emit_row('FAULT_STOP', 'stale_frame', now)
        if (lidar_front_m is not None and self.config.min_lidar_m > 0
                and lidar_front_m < self.config.min_lidar_m):
            self._latch('lidar_blocked')
            return self._emit_row('FAULT_STOP', 'lidar_blocked', now)

        # A replayed or rewound source frame is not new evidence: it may not
        # confirm a target, refresh its age, or advance an arrival count.
        if frame_id is not None:
            if self._last_frame_id is not None and frame_id < self._last_frame_id:
                self._latch('frame_regression')
                return self._emit_row('FAULT_STOP', 'frame_regression', now)
            if self._last_frame_id is not None and frame_id == self._last_frame_id:
                self._publish(*ZERO)
                return self._emit_row('WAIT_TARGET', 'duplicate_frame', now)
            self._last_frame_id = frame_id

        self._last_ts = now

        if feedback is not None and self.stop_confirm is not None:
            try:
                self.stop_confirm.update(feedback)
            except ValueError:
                pass

        if self.phase == 'SEARCH_HIGH_RES':
            return self._step_search(frame, now, scan)
        if self.phase == 'BRAKE_SWITCH':
            return self._step_brake_switch(now, mode, feedback)
        return self._step_grasp(frame, now, lidar_front_m, feedback,
                                received_at=receipt)

    def _step_search(self, frame, now, scan=None):
        accepted = frame['detections']['accepted']
        box = select_target(accepted, self.config.color,
                            self._previous_box if self._locked else None,
                            self.config.max_jump_px)
        if box is None:
            self._confirm_streak = 0
            if self._locked:
                if (self._last_visible_at is not None
                        and now - self._last_visible_at >= self.config.target_loss_timeout_s):
                    self._latch('target_lost')
                    return self._emit_row('FAULT_STOP', 'target_lost', now)
                self._publish(*ZERO)
                return self._emit_row('WAIT_TARGET', 'target_missing', now)

            if now - self._first_ts >= self.dual.search_timeout_s:
                self._latch('search_timeout')
                return self._emit_row('FAULT_STOP', 'search_timeout', now)
            if self.dual.enable_search_spin:
                omega = self.config.omega_sign * self.dual.search_omega
                moved = self._publish(0.0, 0.0, omega, scan)
                if not moved and self.blocked_reason is not None:
                    blocked = self.blocked_reason
                    row = self._emit_row('OBSTACLE_BLOCKED', blocked['reason'], now)
                    row['blocked_action'] = blocked['action']
                    if self.emit is not None:
                        self.emit(row)
                    return row
                return self._emit_row('SEARCH_SPIN', 'searching', now, omega=omega)
            self._publish(*ZERO)
            return self._emit_row('WAIT_TARGET', 'searching_wait', now)

        self._last_visible_at = now
        if not self._locked:
            # Confirmation is only valid while the candidate stays one target:
            # a jump outside the association radius restarts the count.
            if self._previous_box is not None:
                px, py, pw, ph = self._previous_box['box_xywh']
                bx, by, bw, bh = box['box_xywh']
                moved = math.hypot((bx + bw / 2.) - (px + pw / 2.),
                                   (by + bh) - (py + ph))
                if moved > self.config.max_jump_px:
                    self._confirm_streak = 0
            self._previous_box = box
            self._confirm_streak += 1
            if self._confirm_streak < self.dual.search_confirm_frames:
                self._publish(*ZERO)
                return self._emit_row('SEARCH_CONFIRM', 'confirming_target', now, visible=True)
            self._locked = True

        self._previous_box = box
        x, y, w, h = box['box_xywh']
        cx, y_bottom = x + w / 2.0, y + h

        if y_bottom >= self.dual.y_switch_thresh:
            self.phase = 'BRAKE_SWITCH'
            self._brake_started_at = now
            self._switch_requested = False
            self._warmup_discarded = 0
            self._publish(*ZERO)
            return self._emit_row('BRAKE_SWITCH', 'brake_before_mode_switch', now,
                                  cx=cx, y_bottom=y_bottom, visible=True)

        out = self._search_law.compute(cx=cx, y_bottom=y_bottom)
        moved = self._publish(out['vx'], out['vy'], out['omega'], scan)
        if not moved and self.blocked_reason is not None:
            blocked = self.blocked_reason
            row = self._emit_row(
                'OBSTACLE_BLOCKED', blocked['reason'], now,
                cx=cx, y_bottom=y_bottom, err_x=out['err_x'], err_y=out['err_y'],
                visible=True,
            )
            row['blocked_action'] = blocked['action']
            if self.emit is not None:
                self.emit(row)
            return row
        return self._emit_row(
            out['state'], 'tracking_high_res', now,
            cx=cx, y_bottom=y_bottom, err_x=out['err_x'], err_y=out['err_y'],
            vx=out['vx'], vy=out['vy'], omega=out['omega'], visible=True,
        )

    def _step_brake_switch(self, now, mode, feedback=None):
        self._publish(*ZERO)
        if self.fixed_source:
            return self._step_fixed_brake(now, feedback)
        elapsed_switch = now - self._brake_started_at
        if elapsed_switch >= self.dual.switch_timeout_s:
            self._latch('mode_switch_failed')
            return self._emit_row('FAULT_STOP', 'mode_switch_failed', now)

        if not self._switch_requested:
            if elapsed_switch < self.dual.brake_settle_s:
                return self._emit_row('BRAKE_SWITCH', 'settling_brake', now)
            # A fixed delay is a minimum wait, never proof of standstill.
            if self.require_stop_confirmation:
                proven = self._feed_stop_feedback(feedback)
                if proven is None:
                    self._latch('stop_unconfirmed')
                    return self._emit_row('FAULT_STOP', 'stop_unconfirmed', now)
                if proven is not True:
                    return self._emit_row('BRAKE_SWITCH', 'awaiting_stillstand', now)
            try:
                if self.switch_mode is not None:
                    ok = self.switch_mode('L')
                    if ok is False:
                        raise ValueError('switch_mode returned False')
            except Exception:
                self._latch('mode_switch_failed')
                return self._emit_row('FAULT_STOP', 'mode_switch_failed', now)
            self._switch_requested = True
            return self._emit_row('BRAKE_SWITCH', 'mode_switch_sent', now)

        if mode != 'L':
            return self._emit_row('BRAKE_SWITCH', 'awaiting_low_res_mode', now)

        self._warmup_discarded += 1
        if self._warmup_discarded <= self.dual.warmup_discard_frames:
            row = self._emit_row('BRAKE_SWITCH', 'warmup_discard', now)
            if self._warmup_discarded == self.dual.warmup_discard_frames:
                self.phase = 'GRASP_HIGH_FPS'
            return row

        self.phase = 'GRASP_HIGH_FPS'
        return self._emit_row('BRAKE_SWITCH', 'mode_switch_complete', now)

    def _step_fixed_brake(self, now, feedback=None):
        """Brake to zero, prove standstill, then hand off — without a switch.

        The producer already serves VGA, so there is no mode change, no warmup
        discard and no dependency on a post-switch frame. Only the brake minimum
        and (when required) verified real standstill gate the handoff.
        """
        elapsed = now - self._brake_started_at
        if elapsed < self.dual.brake_settle_s:
            return self._emit_row('BRAKE_SWITCH', 'settling_brake', now)
        if self.require_stop_confirmation:
            proven = self._feed_stop_feedback(feedback)
            if proven is None:
                self._latch('stop_unconfirmed')
                return self._emit_row('FAULT_STOP', 'stop_unconfirmed', now)
            if proven is not True:
                return self._emit_row('BRAKE_SWITCH', 'awaiting_stillstand', now)
        self._switch_requested = True
        self.phase = 'GRASP_HIGH_FPS'
        return self._emit_row('BRAKE_SWITCH', 'fixed_vga_grasp', now)

    def _feed_stop_feedback(self, feedback):
        """Returns True (stopped), False (still moving) or None (no proof available)."""
        if self.stop_confirm is None:
            return None
        if feedback is None:
            return None
        try:
            return self.stop_confirm.update(feedback)
        except ValueError:
            return None

    def _step_grasp(self, frame, now, lidar_front_m, feedback=None,
                    received_at=None):
        """Grasp phase: visual alignment is not terminal until standstill is proven.

        ``ServoSession`` decides when the block is framed. Reaching that point
        commands zero and opens an independent post-zero standstill window; only
        when that window closes does ARRIVED become terminal with ``$DST!``.
        Every other outcome fails closed and never resumes motion.
        """
        session = self._grasp_session

        # Already waiting for standstill: hold zero and evaluate fresh feedback.
        if self._settle_gate is not None:
            return self._step_settle(now, feedback, received_at=received_at)

        row = session.update(frame, lidar_front_m=lidar_front_m)
        receipt = now if received_at is None else received_at

        if row['state'] == 'ARRIVED' and not self._settle_done:
            # Visual arrival: command zero and arm the independent settle window.
            self._publish(*ZERO)
            if not self.motion_enabled or self._final_stop_gate is None:
                # Dry run (or no gate configured): no motion was ever commanded,
                # so there is nothing to prove standing still about.
                self._grasp_session.latched = True
                self._grasp_session.stop_reason = 'arrived'
                return self._finish_arrival(row, now)
            # The zero command has been submitted. Only now is a wheel sample
            # taken on the same clock comparable to "after zero": the camera
            # capture timestamp predates the command and would admit motion
            # issued between capture and submission.
            arm_at = self._trusted_now(receipt)
            self._settle_gate = self._final_stop_gate
            self._settle_gate.arm(arm_at)
            self._settle_armed_at = arm_at
            self._settle_grace_pending = True
            return self._settle_row(now, 'settling_after_zero')

        if session.latched:
            return self._finish_arrival(row, now)

        enriched = dict(row, phase='GRASP_HIGH_FPS')
        if self.emit is not None:
            self.emit(enriched)
        return enriched

    def _trusted_now(self, fallback):
        """Read the coordinator's trusted clock, injectable for replay fixtures.

        ``fallback`` is the receipt instant of the current control step, used by
        callers that drive the coordinator directly on synthetic timestamps.
        """
        if self._clock is None:
            return float(fallback)
        return float(self._clock())

    def _require_trusted_feedback_clock(self, feedback):
        """Reject a feedback sample from an untrusted clock domain.

        The final zero instant is stamped on the coordinator's clock. A wheel
        sample is only comparable when it declares that same clock, or when the
        gate holds an independently verified mapping for the sample's clock. No
        offset is ever inferred from arrival order: rebasing by the first packet
        let queued pre-zero samples look post-zero.
        """
        if not isinstance(feedback, dict):
            return feedback
        gate = self._settle_gate
        if gate is None:
            return feedback
        clock = feedback.get('clock')
        if not isinstance(clock, str) or not clock.strip():
            raise ValueError('feedback must declare its clock domain')
        if not gate.accepts_clock(clock):
            raise ValueError('feedback clock is not the trusted clock and has no mapping')
        return feedback

    def _step_settle(self, now, feedback, received_at=None):
        """Wait for fresh post-zero wheel feedback; never allow motion to resume."""
        gate = self._settle_gate
        self._publish(*ZERO)
        receipt = now if received_at is None else received_at
        # Judge the deadline at control receipt when the caller reports it and
        # otherwise on the trusted clock; never on the camera capture time.
        observed_at = (receipt if received_at is not None
                       else self._trusted_now(receipt))

        if feedback is None:
            # Absent proof is not neutral evidence: fail closed immediately.
            self._latch('settle_unconfirmed')
            return self._emit_row('FAULT_STOP', 'settle_unconfirmed', now)

        # The deadline is judged on the trusted clock, before any sample can
        # grant ARRIVED: a late packet must never close the window it missed.
        if (type(observed_at) in (int, float) and math.isfinite(observed_at)
                and gate.timed_out(observed_at)):
            self._latch('settle_timeout')
            return self._emit_row('FAULT_STOP', 'settle_timeout', now)

        # Wheel capture and the zero instant must share the explicitly trusted
        # clock (or a verified mapping). Freshness is observed here, at control
        # receipt; a source-declared age is only allowed to veto a sample.
        try:
            sample = self._require_trusted_feedback_clock(feedback)
        except ValueError as exc:
            self._latch('settle_unconfirmed')
            row = self._emit_row('FAULT_STOP', 'settle_unconfirmed', now)
            row['settle_detail'] = str(exc)
            return row

        try:
            confirmed = gate.update(sample, received_at=observed_at)
        except ValueError as exc:
            # Unusable proof (stale, pre-zero, malformed, regressed) fails closed.
            self._latch('settle_unconfirmed')
            row = self._emit_row('FAULT_STOP', 'settle_unconfirmed', now)
            row['settle_detail'] = str(exc)
            if self.emit is not None:
                self.emit(row)
            return row

        if confirmed:
            self._settle_done = True
            self._settle_gate = None
            self._grasp_session.latched = True
            self._grasp_session.stop_reason = 'arrived'
            return self._finish_arrival(
                {'state': 'ARRIVED', 'reason': 'arrived'}, now)

        if gate.timed_out(observed_at):
            # Feedback keeps arriving but never proves standstill.
            self._latch('settle_timeout')
            return self._emit_row('FAULT_STOP', 'settle_timeout', now)
        return self._settle_row(now, 'settling_after_zero')

    def _settle_row(self, now, reason):
        row = self._emit_row('SETTLING', reason, now, vx=0.0, vy=0.0, omega=0.0)
        row['settle_samples'] = self._settle_gate.accepted if self._settle_gate else 0
        return row

    def _finish_arrival(self, row, now):
        """Terminal ARRIVED: stop once, publish the handoff, and never resume."""
        self.latched = True
        self.stop_reason = 'arrived'
        # Only the inner session's own latch may have stopped the link already.
        # With ``defer_terminal`` it reports arrival without stopping, so the
        # coordinator must issue the terminal $DST! itself.
        already_stopped = (self._grasp_session.latched
                           and not self._grasp_session.defer_terminal
                           and self._grasp_session.motion_enabled)
        if already_stopped:
            self._halted = True
        else:
            self._halt()
        self.grasp_handoff_ready = True
        enriched = dict(row, phase='GRASP_HIGH_FPS', state='ARRIVED',
                        reason='arrived', vx=0.0, vy=0.0, omega=0.0,
                        latched=True, grasp_handoff=True)
        if self.emit is not None:
            self.emit(enriched)
        return enriched
