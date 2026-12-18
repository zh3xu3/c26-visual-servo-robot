"""Chassis panel: a thin wrapper around the already-accepted chassis power web.

The controller, the fake wire and the operator page are reused unchanged from
``chassis_power_web`` / ``designs/c26-chassis-power``. This module only adds the
loopback server factory the hub needs and refuses any hardware path.
"""
import threading

from chassis_power_web import controller as controller_module
from chassis_power_web.demo_wire import fake_link_factory
from chassis_power_web.server import make_server

GEOMETRY = dict(wheel_base=.225, track_width=.205, max_speed=.3)
LIMITS = dict(linear_limit=.05, yaw_limit=.10)
CAPS = dict(max_jog_s=.5, lease_timeout_s=.15, arm_timeout_s=.3)

#: Endpoints the operator page calls. They are mounted under the module prefix.
ENDPOINTS = ('session', 'unlock', 'jog', 'stop', 'state')


def adapt_page(text):
    """Rewrite the accepted chassis page's absolute API targets.

    Delegates to the shared allow-list rewrite so the chassis and capture pages
    use one rule set. Kept as a named wrapper because the chassis page is the
    one whose session/lease semantics are part of the safety contract.
    """
    from .page_adapt import rewrite_paths
    return rewrite_paths(text, 'chassis')


class ChassisPanel:
    """Fake-serial-only jog panel on its own loopback port."""

    def __init__(self, *, port=8099, journal=None, host='127.0.0.1',
                 hardware=False, clock=None, page_path=None, fake_wire=None):
        if host != '127.0.0.1':
            raise ValueError('the chassis panel must bind loopback only')
        if hardware:
            raise ValueError('real chassis motion is out of scope for this round')
        self.port = int(port)
        self.host = host
        self.journal = journal
        self.hardware = False
        self.clock = clock
        self._page_path = page_path
        self.wire_factory = fake_wire or fake_link_factory()
        wire = self.wire_factory
        kwargs = dict(journal=journal, hardware=False, **GEOMETRY, **LIMITS, **CAPS)
        if clock is not None:
            kwargs['clock'] = clock
        self.controller = controller_module.JogController(wire, **kwargs)
        self._server = None
        self._timer = None
        self._thread = None

    def server(self):
        if self._server is None:
            self._server = make_server(self.port, self.controller, host=self.host,
                                       page_path=self._page_path)
            self.port = self._server.server_port
        return self._server

    def start(self):
        server = self.server()
        from chassis_power_web.server import BackendTimer
        self._timer = BackendTimer(self.controller).start()
        self._thread = threading.Thread(target=server.serve_forever,
                                        kwargs={'poll_interval': .05}, daemon=True,
                                        name='c26-test-chassis')
        self._thread.start()
        return self

    def stop(self):
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._timer is not None:
            self._timer.stop()
        self.controller.close()
        if self._thread is not None:
            self._thread.join(timeout=2)
        return self

    def state(self):
        return self.controller.snapshot()

    def status(self):
        return {'module': 'chassis', 'state': 'running' if self._thread else 'stopped',
                'fake_serial': True, 'hardware_mode': False,
                'motion_enabled': False, 'port': self.port}
