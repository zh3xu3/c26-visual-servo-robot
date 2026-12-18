"""Live sensor producers for visual servoing safety gates (fail-closed).

Bridges:
  - ``DiagWheelFeedbackProducer``: polls read-only ``$C26DIAG!`` over a shared
    ``c26_isaac.control_link.MotionLink`` and emits ``PostZeroStopGate`` samples
    on the trusted ``monotonic`` clock.
  - ``N10LidarScanProducer``: converts raw 360-degree N10 LiDAR range arrays
    into ``ObstacleGuard`` scan payloads with explicit monotonic freshness.

Both adapters are pure software bridges; hardware qualification and calibration
must still be verified on-site before ``dual_mode_cli --armed`` is enabled.
"""
import math
import time


class DiagWheelFeedbackProducer:
    """Read-only wheel-speed feedback adapter backed by ``MotionLink``."""

    def __init__(self, link, *, min_poll_interval_s=0.04, clock=time.monotonic):
        if link is None or not hasattr(link, 'request_diag') or not hasattr(link, 'wheel_feedback'):
            raise ValueError('MotionLink with request_diag/wheel_feedback required')
        if type(min_poll_interval_s) not in (int, float) or not math.isfinite(min_poll_interval_s) or min_poll_interval_s <= 0:
            raise ValueError('min_poll_interval_s must be positive finite')
        self.link = link
        self.min_poll_interval_s = float(min_poll_interval_s)
        self.clock = clock
        self._last_poll = None

    def poll(self):
        """Request a fresh ``$C26DIAG!`` frame at bounded rate without arming."""
        now = float(self.clock())
        if self._last_poll is None or (now - self._last_poll) >= self.min_poll_interval_s:
            self._last_poll = now
            self.link.request_diag()
        return self.link.wheel_feedback()

    def next(self):
        """Return latest wheel feedback sample dict or None if unavailable."""
        return self.poll()


class N10LidarScanProducer:
    """360-degree LiDAR scan adapter for ``ObstacleGuard``."""

    def __init__(self, fetch_ranges, *, angle_min=-math.pi, mount_yaw=0.0,
                 max_age_s=0.5, clock=time.monotonic):
        if not callable(fetch_ranges):
            raise ValueError('callable fetch_ranges required')
        for name, val in (('angle_min', angle_min), ('mount_yaw', mount_yaw), ('max_age_s', max_age_s)):
            if type(val) not in (int, float) or not math.isfinite(val):
                raise ValueError(f'{name} must be finite')
        if max_age_s <= 0:
            raise ValueError('max_age_s must be positive')
        self.fetch_ranges = fetch_ranges
        self.angle_min = float(angle_min)
        self.mount_yaw = float(mount_yaw)
        self.max_age_s = float(max_age_s)
        self.clock = clock

    def next(self):
        """Fetch latest scan and return an ObstacleGuard-compatible dict, or None."""
        raw = self.fetch_ranges()
        if raw is None:
            return None
        ranges, captured_at = raw
        ranges = list(ranges)
        if len(ranges) < 60:
            raise ValueError('scan must contain at least 60 rays')
        now = float(self.clock())
        ts = float(captured_at)
        if not math.isfinite(ts) or ts > now:
            raise ValueError('invalid or future scan timestamp')
        age_s = now - ts
        if age_s > self.max_age_s:
            return None
        return {
            'ranges': [float(r) for r in ranges],
            'angle_min': self.angle_min,
            'angle_increment': (2.0 * math.pi) / len(ranges),
            'mount_yaw': self.mount_yaw,
            'captured_at': ts,
            'age_s': age_s,
        }

_AUTO = object()


class Ros2ScanProducer:
    """360-degree scan adapter for a ROS 2 /scan subscription or an injected source.

    Graceful degradation is explicit: without rclpy (or before the first message)
    the producer reports unavailable and returns None, so every safety gate stays
    fail-closed instead of treating a missing scan as clear floor.

    The tested interface is the injected scan_source; the rclpy subscription path is
    software-only and NOT hardware-qualified.
    """

    def __init__(self, scan_source=None, *, topic='/scan', max_age_s=0.5,
                 timeout_s=1.0, clock=None, rclpy_module=_AUTO):
        if scan_source is not None and not callable(scan_source):
            raise ValueError('scan_source must be callable when provided')
        if not isinstance(topic, str) or not topic.startswith('/'):
            raise ValueError('topic must be an absolute ROS 2 topic name')
        for name, value in (('max_age_s', max_age_s), ('timeout_s', timeout_s)):
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be a positive finite number')
        self.topic = topic
        self.max_age_s = float(max_age_s)
        self.timeout_s = float(timeout_s)
        self.clock = clock or time.monotonic
        self.last_error = None
        self._node = None
        self._spin = None
        self._reason = None
        self._latest = None
        self._started_at = None
        self._last_sample_at = None
        self._source = scan_source
        if self._source is None:
            self._source = self._subscribe(topic, rclpy_module)

    def _subscribe(self, topic, rclpy_module):
        """Best-effort read-only subscription; never raises on a missing runtime."""
        try:
            if rclpy_module is _AUTO:
                import rclpy as module
            else:
                module = rclpy_module
            if module is None:
                raise ImportError('rclpy is not available on this host')
            from sensor_msgs.msg import LaserScan
        except Exception as exc:  # noqa: BLE001 - absence is a normal state
            self._reason = f'ROS 2 /scan producer unavailable: {exc}'
            return None
        try:
            if not module.ok():
                module.init(args=None)
            node = module.create_node('c26_scan_producer')
            received = {}

            def _on_scan(message):
                received['ranges'] = list(message.ranges)
                received['at'] = float(self.clock())

            node.create_subscription(LaserScan, topic, _on_scan, 10)
            self._node = node
            self._spin = module.spin_once
            self._reason = f'subscribed to ROS 2 {topic}'
            return lambda: (received['ranges'], received['at']) if 'ranges' in received else None
        except Exception as exc:  # noqa: BLE001
            self._reason = f'ROS 2 /scan subscription failed: {exc}'
            return None

    @property
    def availability(self):
        if self._source is None:
            return {'available': False,
                    'reason': self._reason or 'no ROS 2 scan source is wired',
                    'source': None}
        source = 'ros2_scan' if self._node is not None else 'injected'
        return {'available': True,
                    'reason': self._reason or f'live scan source ({source})',
                    'source': source}

    def next(self):
        """Return the newest fresh scan payload, or None when evidence is missing."""
        now = float(self.clock())
        if self._started_at is None:
            self._started_at = now
        if self._source is None:
            return None
        if self._spin is not None:
            try:
                self._spin(self._node, timeout_sec=0)
            except Exception as exc:  # noqa: BLE001
                self.last_error = f'ros2 spin failed: {exc}'
                return None
        try:
            raw = self._source()
        except Exception as exc:  # noqa: BLE001 - a dead subscription is not a clear floor
            self.last_error = f'scan source failed: {exc}'
            return None
        if raw is None:
            base = self._last_sample_at if self._last_sample_at is not None else self._started_at
            if base is not None and now - base > self.timeout_s:
                self.last_error = f'scan sample timeout after {self.timeout_s}s'
            return None
        try:
            if isinstance(raw, dict):
                ranges = list(raw['ranges'])
                ts = float(raw['captured_at'])
            else:
                ranges, captured_at = raw
                ranges = list(ranges)
                ts = float(captured_at)
        except (TypeError, ValueError, KeyError):
            raise ValueError('scan source must return {ranges, captured_at} or a tuple') from None
        if len(ranges) < 60:
            raise ValueError('scan must contain at least 60 rays')
        if not math.isfinite(ts) or ts > now:
            raise ValueError('invalid or future scan timestamp')
        age_s = now - ts
        if age_s > self.max_age_s:
            self.last_error = f'stale scan dropped (age {age_s:.3f}s)'
            return None
        self._last_sample_at = now
        self.last_error = None
        return {
            'ranges': [float(r) for r in ranges],
            'angle_min': -math.pi,
            'angle_increment': (2.0 * math.pi) / len(ranges),
            'mount_yaw': 0.0,
            'captured_at': ts,
            'age_s': age_s,
        }
