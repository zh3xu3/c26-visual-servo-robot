"""Remote module panels: the hub's only view of a managed module.

The hub is a front controller. Starting a module is a service action; talking to
it afterwards is a bounded HTTP call to that module's *own* loopback port. No
panel here can name a host, a port, a path or a command: each class is pinned to
one catalogue module and a fixed route table.
"""
import json
from urllib.request import ProxyHandler, Request, build_opener

_OPENER = build_opener(ProxyHandler({}))


def _url_host(module):
    return getattr(module, 'host', '127.0.0.1') or '127.0.0.1'


def _call(module, path, *, method='GET', body=None, timeout=30):
    url = f'http://{_url_host(module)}:{module.port}{path}'
    data = None
    headers = {}
    if body is not None:
        data = json.dumps(body).encode('utf-8')
        headers['Content-Type'] = 'application/json'
    request = Request(url, data=data, headers=headers, method=method)
    try:
        with _OPENER.open(request, timeout=timeout) as response:
            payload = response.read()
    except Exception as exc:                              # noqa: BLE001
        raise RuntimeError(f'{module.id} service unavailable: {exc}') from None
    try:
        return json.loads(payload.decode('utf-8'))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise RuntimeError(f'{module.id} service returned a non-JSON body') from None


class _Panel:
    module_id = ''
    status_path = '/status'

    def __init__(self, module_id=None):
        from . import catalog
        self.module = catalog.module(module_id or self.module_id)

    def status(self):
        return _call(self.module, self.status_path)


class DetectorPanel(_Panel):
    module_id = 'detector'

    def detect(self):
        return _call(self.module, '/detect', method='POST', body={})


class ArmPanel(_Panel):
    module_id = 'arm'

    def run(self, *, ticks=300, threads=2):
        if type(ticks) is not int or not 30 <= ticks <= 3000:
            raise ValueError('ticks must be an integer 30..3000')
        if type(threads) is not int or not 1 <= threads <= 64:
            raise ValueError('threads must be an integer 1..64')
        return _call(self.module, '/run', method='POST',
                     body={'ticks': ticks, 'threads': threads}, timeout=300)


class StressPanel(_Panel):
    module_id = 'stress'

    def start(self, model_id, duration_s):
        return _call(self.module, '/start', method='POST',
                     body={'model': model_id, 'duration_s': duration_s}, timeout=15)

    def cancel(self):
        return _call(self.module, '/cancel', method='POST', body={}, timeout=15)


class CameraPanel(_Panel):
    module_id = 'camera'


class CapturePanel(_Panel):
    module_id = 'capture'


PANELS = {
    'detector': DetectorPanel,
    'arm': ArmPanel,
    'stress': StressPanel,
    'camera': CameraPanel,
    'capture': CapturePanel,
}


def default_panels():
    return {name: factory() for name, factory in PANELS.items()}
