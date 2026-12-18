"""Session driver: per-frame state machine, safety latches, trace logging.

The runner never talks to hardware directly. It receives a link object exposing
``submit_twist``/``stop`` (the deployed ``MotionLink``), and in dry-run it never
touches it at all.
"""
from .control import ControlLaw
from .targeting import select_target

ZERO = (0., 0., 0.)


class ServoSession:
    """One chase attempt. Latches are permanent for the life of the instance."""

    def __init__(self, config, link, motion_enabled=False, law=None, emit=None,
                 defer_terminal=False):
        if motion_enabled and not config.calibrated:
            raise ValueError('refusing to drive an uncalibrated configuration')
        if motion_enabled and link is None:
            raise ValueError('motion requires a motion link')
        self.config = config
        self.link = link
        self.motion_enabled = bool(motion_enabled)
        self.law = law or ControlLaw(config)
        self.emit = emit
        # When a caller owns the terminal decision (dual mode with an independent
        # standstill gate), the session reports visual arrival but must not stop
        # the link or latch on its own.
        self.defer_terminal = bool(defer_terminal)
        self.latched = False
        self.stop_reason = None
        self.previous_box = None
        self.last_visible_at = None
        self.first_timestamp = None
        self.last_timestamp = None
        self.last_frame_id = None
        self._halted = False

    def arrival_law_reset(self):
        """Drop any partially accumulated arrival confirmation.

        Called whenever the target leaves the frame or its identity becomes
        uncertain, so a dropout can never count toward arrival.
        """
        law = self.law
        count = getattr(law, 'arrived_count', None)
        arrived = getattr(law, 'arrived', None)
        if arrived:
            return
        if count:
            law.arrived_count = 0

    # --- lifecycle -------------------------------------------------------
    def request_stop(self, reason='operator'):
        if not self.latched:
            self._latch(reason)

    def record_fault(self, reason='fault', now=None):
        """Latch a fault stop, halt the link, and emit a terminal trace row."""
        if not self.latched:
            self._latch(reason)
        if now is None:
            now = self.last_timestamp if self.last_timestamp is not None else 0.
        if self.first_timestamp is None:
            self.first_timestamp = now
        state = 'ARRIVED' if self.stop_reason == 'arrived' else 'FAULT_STOP'
        return self._row(state, None, None, None, None, False, now, self.stop_reason)

    def _latch(self, reason):
        self.latched = True
        self.stop_reason = reason
        self._halt()

    def _halt(self):
        """Issue at most one ``stop`` per session; never repeats every frame."""
        if not self._halted and self.motion_enabled and self.link is not None:
            self._halted = True
            self.link.stop()

    def _publish(self, vx, vy, omega):
        if not self.motion_enabled or self.link is None:
            return
        if not getattr(self.link, 'armed', True):
            return
        self.link.submit_twist(vx, vy, omega)

    # --- per frame -------------------------------------------------------
    def update(self, frame, lidar_front_m=None):
        config = self.config
        now = frame['captured_at']
        age = float(frame.get('age_s', 0.))
        accepted = frame['detections']['accepted']
        frame_id = frame.get('frame_id')

        if self.first_timestamp is None:
            self.first_timestamp = now

        if self.latched:
            state = 'ARRIVED' if self.stop_reason == 'arrived' else 'FAULT_STOP'
            return self._row(state, None, None, None, None, self._visible(accepted),
                             now, self.stop_reason)

        # --- safety gates ------------------------------------------------
        if self.last_timestamp is not None and now < self.last_timestamp:
            self._latch('timestamp_regression')
            return self._row('FAULT_STOP', None, None, None, None, True, now,
                             'timestamp_regression')
        if now - self.first_timestamp > config.task_timeout_s:
            self._latch('task_timeout')
            return self._row('FAULT_STOP', None, None, None, None, True, now,
                             'task_timeout')
        if age >= config.frame_max_age_s:
            self._latch('stale_frame')
            return self._row('FAULT_STOP', None, None, None, None, True, now, 'stale_frame')
        if (lidar_front_m is not None and config.min_lidar_m > 0
                and lidar_front_m < config.min_lidar_m):
            self._latch('lidar_blocked')
            return self._row('FAULT_STOP', None, None, None, None, True, now,
                             'lidar_blocked')

        # --- frame identity ----------------------------------------------
        # A replayed or rewound frame is not new evidence: no new velocity, no
        # refreshed target age, no arrival confirmation.
        if frame_id is not None:
            if self.last_frame_id is not None and frame_id < self.last_frame_id:
                self._latch('frame_regression')
                return self._row('FAULT_STOP', None, None, None, None, True, now,
                                 'frame_regression')
            if self.last_frame_id is not None and frame_id == self.last_frame_id:
                self._publish(*ZERO)
                return self._row('WAIT_TARGET', None, None, None, None,
                                 self._visible(accepted), now, 'duplicate_frame')
            self.last_frame_id = frame_id

        self.last_timestamp = now

        # --- target selection --------------------------------------------
        box = select_target(accepted, config.color, self.previous_box,
                            config.max_jump_px)
        if box is None:
            # Losing sight of the target invalidates any partial arrival count.
            self.arrival_law_reset()
            elapsed = 0. if self.last_visible_at is None else now - self.last_visible_at
            if (self.last_visible_at is not None
                    and elapsed >= config.target_loss_timeout_s):
                self._latch('target_lost')
                return self._row('FAULT_STOP', None, None, None, None, False, now,
                                 'target_lost')
            # Any dropout, however short, commands an immediate zero twist.
            self._publish(*ZERO)
            return self._row('WAIT_TARGET', None, None, None, None, False, now,
                             'target_missing')

        self.last_visible_at = now
        self.previous_box = box
        x, y, w, h = box['box_xywh']
        cx, y_bottom = x + w / 2., y + h
        out = self.law.compute(cx=cx, y_bottom=y_bottom)

        if out['state'] == 'ARRIVED':
            if self.defer_terminal:
                # Report the visual arrival; the owner decides whether it is final.
                self._publish(*ZERO)
                return self._row('ARRIVED', cx, y_bottom, out['err_x'], out['err_y'],
                                 True, now, 'visual_arrived')
            if not self.latched:
                self._latch('arrived')
            return self._row('ARRIVED', cx, y_bottom, out['err_x'], out['err_y'],
                             True, now, 'arrived')

        self._publish(out['vx'], out['vy'], out['omega'])
        return self._row(out['state'], cx, y_bottom, out['err_x'], out['err_y'],
                         True, now, 'tracking', vx=out['vx'], vy=out['vy'],
                         omega=out['omega'])

    def _visible(self, accepted):
        return any(item.get('color') == self.config.color for item in accepted)

    def _row(self, state, cx, y_bottom, err_x, err_y, visible, now, reason,
             vx=0., vy=0., omega=0.):
        elapsed = 0. if self.first_timestamp is None else now - self.first_timestamp
        row = {'state': state, 'reason': reason, 'cx': cx, 'y_bottom': y_bottom,
               'err_x': err_x, 'err_y': err_y, 'vx': vx, 'vy': vy, 'omega': omega,
               'target_visible': bool(visible), 'elapsed_s': elapsed,
               'latched': self.latched, 'motion_enabled': self.motion_enabled}
        if self.emit is not None:
            self.emit(row)
        return row
