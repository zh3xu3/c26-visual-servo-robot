"""Two-stage mecanum image-based visual servoing.

Features are ``cx`` (box centre) and ``y_bottom`` (box bottom edge). The bottom
edge is used instead of area because a block clipped by the lower image border
shrinks in area while still getting closer, whereas its bottom edge stays
monotone with range on flat ground.
"""
import math


def clamp(value, low, high):
    return max(low, min(high, value))


class ControlLaw:
    """Stateless feature-to-twist law with a latched ARRIVED state."""

    def __init__(self, config):
        self.config = config
        self.state = 'IDLE'
        self.arrived_count = 0
        self.arrived = False

    def _signed(self, value, sign):
        return 0. if value == 0. else sign * value

    def _cap_vx(self, value):
        config = self.config
        return self._signed(clamp(value, 0., config.max_vx), config.vx_sign)

    def _cap_slow_vx(self, value):
        config = self.config
        return self._signed(clamp(value, -.04, config.max_vx_slow), config.vx_sign)

    def compute(self, cx, y_bottom):
        config = self.config
        if not (math.isfinite(cx) and math.isfinite(y_bottom)):
            raise ValueError('finite image features required')

        err_x = cx - config.cx_target
        err_y = config.y_bottom_target - y_bottom

        if self.arrived:
            self.state = 'ARRIVED'
            return self._emit('ARRIVED', cx, y_bottom, err_x, err_y, 0., 0., 0., latched=True)

        if (abs(err_x) <= config.tol_x and abs(err_y) <= config.tol_y):
            self.arrived_count += 1
        else:
            self.arrived_count = 0

        if self.arrived_count >= config.arrived_confirm_frames:
            self.arrived = True
            self.state = 'ARRIVED'
            return self._emit('ARRIVED', cx, y_bottom, err_x, err_y, 0., 0., 0., latched=True)

        # Hysteresis: once aligned closely, stay in FINE_ALIGN a little longer.
        enter = y_bottom >= config.y_near_thresh
        stay = (self.state == 'FINE_ALIGN'
                and y_bottom >= config.y_near_thresh - config.hysteresis_px)
        if enter or stay:
            self.state = 'FINE_ALIGN'
            lateral = 0. if abs(err_x) < config.tol_x else -config.kp_y * err_x
            forward = 0. if abs(err_y) < config.tol_y else config.kp_x_slow * err_y
            vy = self._signed(clamp(lateral, -config.max_vy, config.max_vy), config.vy_sign)
            return self._emit('FINE_ALIGN', cx, y_bottom, err_x, err_y,
                              self._cap_slow_vx(forward), vy, 0.)

        self.state = 'APPROACH'
        omega = 0. if abs(err_x) < config.tol_x else -config.kp_w * err_x
        forward = 0. if abs(err_y) < config.tol_y else config.kp_x * err_y
        return self._emit('APPROACH', cx, y_bottom, err_x, err_y,
                          self._cap_vx(forward), 0.,
                          self._signed(clamp(omega, -config.max_omega, config.max_omega),
                                       config.omega_sign))

    def _emit(self, state, cx, y_bottom, err_x, err_y, vx, vy, omega, latched=False):
        return {'state': state, 'cx': cx, 'y_bottom': y_bottom,
                'err_x': err_x, 'err_y': err_y,
                'vx': vx, 'vy': vy, 'omega': omega,
                'arrived_frames': self.arrived_count, 'latched': latched}
