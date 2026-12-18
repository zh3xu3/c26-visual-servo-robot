"""Entry point: the front controller on 127.0.0.1:8100.

The hub process serves pages, owns the module catalogue and starts/stops the
pinned units. It does not import the detector or the arm bundle: those live in
their own services so the hub stays up when a model is missing.
"""
import argparse
import json
import socket
from pathlib import Path

from . import catalog
from .diagnostics import Diagnostics
from .panels import default_panels
from .server import Hub
from .services import ServiceManager

ROOT = Path(__file__).resolve().parents[1]


def probe_port(module):
    """TCP connect to the address the module actually publishes."""
    host = getattr(module, 'host', '127.0.0.1') or '127.0.0.1'
    port = getattr(module, 'port', module)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(.4)
        return sock.connect_ex((host, int(port))) == 0


def health_probe(module):
    """GET the module's own health path.

    The first call to a model service can include loading and hashing the ONNX
    bundle (seconds on the Pi), so the timeout is generous but still bounded.
    """
    from urllib.request import ProxyHandler, build_opener
    if not module.health:
        return True
    host = getattr(module, 'host', '127.0.0.1') or '127.0.0.1'
    opener = build_opener(ProxyHandler({}))
    try:
        with opener.open(f'http://{host}:{module.port}{module.health}',
                         timeout=10) as response:
            return response.status < 500
    except Exception:                                      # noqa: BLE001
        return False


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default=catalog.HUB_BIND)
    parser.add_argument('--port', type=int, default=catalog.HUB_PORT)
    parser.add_argument('--reports', default='/home/zh3/c26_deploy/test-hub/reports')
    # Accepted for unit-file compatibility; the front controller starts modules
    # through their pinned units, not by importing their bundles.
    parser.add_argument('--arm-python', default=None, help=argparse.SUPPRESS)
    parser.add_argument('--chassis-journal', default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.host != catalog.HUB_BIND:
        raise SystemExit('the hub must bind 127.0.0.1 only')
    hub = Hub(services=ServiceManager(port_probe=probe_port, health_probe=health_probe),
              panels=default_panels(), reports=args.reports,
              diagnostics=Diagnostics(), host=args.host, port=args.port)
    server = hub.server()
    print(json.dumps({'url': f'http://{args.host}:{server.server_port}/',
                      'motion_enabled': False, 'hardware_io': False}), flush=True)
    try:
        server.serve_forever(poll_interval=.05)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
