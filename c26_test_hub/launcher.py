"""Pure helpers shared by the launcher and the Pi entry point.

Nothing here reads credentials: the launcher reuses the machine's existing SSH
authentication (agent / key / password prompt) and pins the host key. These
functions exist so the argument construction can be tested without a network.
"""
import re

HUB_PORT = 8100
HUB_HOST = '127.0.0.1'
DEFAULT_PI = 'zh3@100.97.4.90'
SAFE_USER = re.compile(r'^[a-z_][a-z0-9_-]{0,31}$')
SAFE_HOST = re.compile(r'^[A-Za-z0-9][A-Za-z0-9.-]{0,252}$')


def parse_ssh_target(target):
    """Split ``user@host`` and reject anything that is not exactly that."""
    if not isinstance(target, str):
        raise ValueError('ssh target must be a string')
    if target.count('@') != 1:
        raise ValueError('ssh target must be user@host')
    user, host = target.split('@')
    if not SAFE_USER.match(user):
        raise ValueError('invalid ssh user')
    if not SAFE_HOST.match(host):
        raise ValueError('invalid ssh host')
    return user, host


def _target_pair(target):
    if isinstance(target, tuple):
        if len(target) != 2:
            raise ValueError('ssh target must be (user, host)')
        user, host = target
        if not SAFE_USER.match(str(user)) or not SAFE_HOST.match(str(host)):
            raise ValueError('invalid ssh user or host')
        return str(user), str(host)
    return parse_ssh_target(target)


def forward_args(target, *, ssh_port=22, hub_port=HUB_PORT, known_hosts=None):
    """Build the ``ssh -N -L`` argument list for the single forwarded port."""
    user, host = _target_pair(target)
    if type(ssh_port) is not int or not 1 <= ssh_port <= 65535:
        raise ValueError('invalid ssh port')
    if type(hub_port) is not int or hub_port != HUB_PORT:
        raise ValueError(f'only the hub port {HUB_PORT} may be forwarded')
    args = [
        'ssh', '-N',
        '-o', 'BatchMode=yes',
        '-o', 'StrictHostKeyChecking=yes',
        '-o', 'ExitOnForwardFailure=yes',
        '-o', 'ServerAliveInterval=15',
        '-o', 'ServerAliveCountMax=3',
        '-L', f'{hub_port}:{HUB_HOST}:{hub_port}',
        '-p', str(ssh_port),
    ]
    if known_hosts:
        args += ['-o', f'UserKnownHostsFile={known_hosts}']
    args.append(f'{user}@{host}')
    return args


def start_args(target, *, ssh_port=22):
    """The single remote command: start the pinned user unit and print state."""
    user, host = _target_pair(target)
    remote = ('systemctl --user start c26-test-hub.service && '
              'systemctl --user is-active c26-test-hub.service')
    return ['ssh', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes',
            '-p', str(ssh_port), f'{user}@{host}', remote]


def health_url(port=HUB_PORT, host=HUB_HOST):
    return f'http://{host}:{port}/healthz'


def home_url(port=HUB_PORT, host=HUB_HOST):
    return f'http://{host}:{port}/'
