#!/usr/bin/env python3
"""C26 Raspberry Pi deployment orchestrator (pure stdlib, DRY-RUN by default).

Why this exists
---------------
The 8095 arm station and the 8099 auto-grasp console are deployed by hand today,
which means the uploaded bytes, the backup location, the restart order and the
verification asserts all live in someone's scrollback.  This script makes the
deployment reproducible and reviewable *before* anything touches the Pi:

    python -B deploy/pi/sync_to_pi.py              # print the plan, upload nothing
    python -B deploy/pi/sync_to_pi.py --dry-run    # explicit form of the default
    python -B deploy/pi/sync_to_pi.py --json       # same plan, machine readable
    python -B deploy/pi/sync_to_pi.py --execute    # actually deploy (needs auth)

The default is a strict DRY-RUN: the script only reads local files, hashes them and
prints the exact SSH commands it *would* run.  Nothing is uploaded, no service is
restarted and no motion command exists anywhere in the plan.  Real execution
requires an explicit ``--execute``.  ``--dry-run`` is accepted as the explicit name
of the default mode so a wrapper can pin it in a command line; it conflicts with
``--execute`` (argparse refuses the combination before any file is read).

Credentials (never hardcoded, never part of the plan)
-----------------------------------------------------
* Key auth (default): ``--identity`` points at a private key, ssh runs with
  ``BatchMode=yes`` so a stuck prompt fails instead of hanging.
* Password auth: export ``C26_PI_PASSWORD`` and the script feeds it to ``sshpass
  -e``, which reads the secret from the environment.  The secret never appears in
  argv, in the printed plan, in the ``--json`` payload, or in this source file.
  ``--execute`` refuses to run when sshpass is missing rather than silently
  falling back to key auth.

Safety contract of the emitted plan
-----------------------------------
* loopback-only endpoints: every healthz assert targets ``127.0.0.1``;
* read-only preflight: 8095 must be ``unlocked=false`` and 8099 ``running=false``
  before a restart, so a deploy cannot interrupt a live operator session;
* both new units boot locked/idle, so ``try-restart`` (never ``start``) is used and
  a restart can only drop to LOCKED, never to a motion state;
* 8099 ownership guard: the legacy ``c26-test-chassis.service`` must stay disabled,
  otherwise 8099 has two owners and the healthz gate is ambiguous;
* final gate: ``deploy/pi/verify-cold-boot.sh`` runs on the Pi and fails closed.

Exit codes: 0 = plan printed / execution succeeded, 1 = execution failed,
2 = usage or credential problem (nothing was uploaded).
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import io
import json
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

SCHEMA = 'c26-pi-sync-plan-v1'

DEFAULT_HOST = 'c26-pi.local'
DEFAULT_USER = 'zh3'
DEFAULT_PORT = 22
DEFAULT_REMOTE_ROOT = '/home/zh3/c26_test_bench'
DEFAULT_REMOTE_BACKUP_ROOT = '/home/zh3/c26_deploy/backups'
REMOTE_UNIT_DIR = '/home/zh3/.config/systemd/user'

SECRET_ENV = 'C26_PI_PASSWORD'

#: Units this track ships (installed into the user unit dir).
INSTALLED_UNITS = ('c26-arm-hand-eye.service', 'c26-auto-grasp.service')
#: Units whose running process must be restarted to pick up the synced code.
RESTART_UNITS = ('c26-arm-hand-eye.service', 'c26-auto-grasp.service', 'c26-test-hub.service')
#: The legacy 8099 owner.  It must never be enabled next to c26-auto-grasp.service.
LEGACY_CHASSIS_UNIT = 'c26-test-chassis.service'

#: Files/roots copied to the Pi.  Repo-relative path == remote-relative path.
SYNC_ENTRIES = (
    ('deploy/pi/c26-arm-hand-eye.service', 'user unit: 8095 arm + eye-in-hand station'),
    ('deploy/pi/c26-auto-grasp.service', 'user unit: 8099 auto-grasp console'),
    ('deploy/pi/verify-cold-boot.sh', 'read-only cold-boot gate executed on the Pi'),
    ('deploy/pi/install-c26-test-hub.sh', 'full-install helper (separate checkout)'),
    ('deploy/pi/sync_to_pi.py', 'this orchestrator, so the Pi copy stays reproducible'),
    ('c26_test_hub', '8100 observation hub package'),
    ('visual_servo_nav', '8099 console + Plan-3 vision + execution glue'),
    ('calibration', '8095 arm station + eye-in-hand runtime truths'),
    ('c26_isaac/control_link.py', 'stdlib serial/wheel transport used by the grasp console'),
    ('visual_servo_config.json', 'uncalibrated board-config template (stays protected)'),
)

#: Remote paths backed up (cp -a) into the per-deployment backup directory.
BACKUP_PATHS = (
    'deploy/pi',
    'c26_test_hub',
    'visual_servo_nav',
    'calibration',
    'c26_isaac/control_link.py',
    'visual_servo_config.json',
)

#: Accepted read-only field truths.  They are uploaded byte-identically (so the Pi
#: cannot drift) but the plan flags them so a reviewer diffs before executing.
PROTECTED_TRUTH_FILES = frozenset({
    'calibration/charuco_intrinsics_640x480.json',
    'calibration/eye_in_hand_c26_20261208.json',
})

EXCLUDED_DIR_NAMES = frozenset({
    '__pycache__', '.pytest_cache', '.mypy_cache', '.git', '.idea', '.vscode',
})
EXCLUDED_SUFFIXES = ('.pyc', '.pyo', '.orig', '.rej', '.swp')

REPO_ROOT = Path(__file__).resolve().parents[2]


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def sha256_file(path) -> str:
    """SHA256 of one file, streamed so large artifacts do not blow up RAM."""
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def utc_stamp(now=None) -> str:
    """Compact UTC timestamp used in the remote backup directory name."""
    moment = now or datetime.datetime.now(datetime.timezone.utc)
    return moment.strftime('%Y%m%dT%H%M%SZ')


def remote_backup_path(utc_ts=None, *, backup_root: str = DEFAULT_REMOTE_BACKUP_ROOT) -> str:
    """``/home/zh3/c26_deploy/backups/<UTC-ts>-pre-sync`` (no local files involved)."""
    stamp = (utc_ts or utc_stamp()).strip().replace('-', '').replace(':', '')
    if not stamp:
        raise ValueError('empty backup timestamp')
    return f'{backup_root.rstrip("/")}/{stamp}-pre-sync'


def resolve_secret(env=None):
    """Return ``(secret, source)``; the secret comes from the environment only.

    ``source`` is ``env:C26_PI_PASSWORD`` when present and ``absent`` otherwise so a
    caller can report the auth mode without ever holding/printing the secret.
    """
    environment = os.environ if env is None else env
    value = environment.get(SECRET_ENV) or None
    return (value, f'env:{SECRET_ENV}' if value else 'absent')


def remote_path_for(remote_root: str, relative: str) -> str:
    return f'{remote_root.rstrip("/")}/{relative.lstrip("/")}'


# --------------------------------------------------------------------------- #
# sync inventory
# --------------------------------------------------------------------------- #
def sync_files(repo_root=None):
    """Expand SYNC_ENTRIES into a sorted, de-duplicated list of local files.

    Returns ``[{'local_path', 'path', 'description'}, ...]`` with POSIX-style
    repo-relative ``local_path`` values so the same inventory works on Windows and
    on the Pi.
    """
    root = Path(repo_root).resolve() if repo_root is not None else REPO_ROOT
    inventory = {}
    for relative, description in SYNC_ENTRIES:
        local = root / relative
        if not local.exists():
            raise FileNotFoundError(f'sync source is missing: {relative!r} under {root}')
        if local.is_file():
            candidates = [local]
        else:
            candidates = [path for path in local.rglob('*') if path.is_file()]
        for candidate in candidates:
            try:
                relative_path = candidate.resolve().relative_to(root)
            except ValueError as exc:  # pragma: no cover - symlink escape guard
                raise ValueError(f'sync source escapes the repo root: {candidate}') from exc
            parts = relative_path.parts
            if any(part in EXCLUDED_DIR_NAMES for part in parts):
                continue
            if candidate.name.endswith(EXCLUDED_SUFFIXES):
                continue
            key = '/'.join(parts)
            if key in inventory:
                continue
            inventory[key] = {
                'local_path': key,
                'path': candidate,
                'description': description,
            }
    return [inventory[key] for key in sorted(inventory)]


# --------------------------------------------------------------------------- #
# remote command shapers
# --------------------------------------------------------------------------- #
def ssh_base_argv(*, host: str, user: str, port: int, identity, secret_present: bool):
    """SSH argv prefix.  The password (if any) is supplied via ``sshpass -e``/SSHPASS."""
    argv = []
    if secret_present:
        argv += ['sshpass', '-e']
    argv += [
        'ssh',
        '-o', 'StrictHostKeyChecking=accept-new',
        '-o', 'ConnectTimeout=10',
        '-p', str(int(port)),
    ]
    if identity:
        argv += ['-i', str(identity), '-o', 'IdentitiesOnly=yes']
    if secret_present:
        argv += [
            '-o', 'PubkeyAuthentication=no',
            '-o', 'PreferredAuthentications=password',
            '-o', 'NumberOfPasswordPrompts=1',
        ]
    else:
        argv += ['-o', 'BatchMode=yes']
    argv += [f'{user}@{host}']
    return argv


def _remote_step(name, command, *, stage, required=True, note='', stdin=None):
    return {
        'name': name,
        'stage': stage,
        'command': command,
        'argv': None,          # filled in by plan() once the target/auth is known
        'shell': None,
        'required': bool(required),
        'note': note,
        'stdin': stdin,
    }


def restart_commands(units=RESTART_UNITS) -> list:
    """Restart-phase shell commands (order matters: daemon-reload first)."""
    commands = ['systemctl --user daemon-reload']
    for unit in units:
        commands.append(f'systemctl --user enable {unit}')
        # try-restart restarts only what is already running; a stopped unit is left
        # alone, so syncing never starts a hardware-facing service by accident.
        commands.append(f'systemctl --user try-restart {unit}')
    return commands


def install_script(remote_root: str, unit_dir: str = REMOTE_UNIT_DIR) -> str:
    """chmod the shell gate + install both user units (no enable/restart here)."""
    return '\n'.join([
        'set -euo pipefail',
        f'cd {shlex.quote(remote_root)}',
        'chmod 0755 deploy/pi/verify-cold-boot.sh deploy/pi/install-c26-test-hub.sh',
        'chmod 0644 deploy/pi/*.service',
        f'mkdir -p {shlex.quote(unit_dir)}',
        f'install -m 0644 deploy/pi/c26-arm-hand-eye.service {shlex.quote(unit_dir)}/',
        f'install -m 0644 deploy/pi/c26-auto-grasp.service {shlex.quote(unit_dir)}/',
        'echo "[PASS] units installed into the user unit dir (daemon-reload happens in the restart phase)"',
    ])


def backup_script(remote_root: str, backup_dir: str) -> str:
    """cp -a every remote sync root into the timestamped backup directory."""
    lines = [
        'set -euo pipefail',
        f'root={shlex.quote(remote_root)}',
        f'backup={shlex.quote(backup_dir)}',
        'mkdir -p "$backup"',
        'for relative in ' + ' '.join(shlex.quote(path) for path in BACKUP_PATHS) + '; do',
        '  if [ ! -e "$root/$relative" ]; then',
        '    echo "[INFO] no remote $relative yet (first install)"',
        '    continue',
        '  fi',
        '  mkdir -p "$backup/$(dirname "$relative")"',
        '  cp -a "$root/$relative" "$backup/$relative"',
        '  echo "[BACKUP] $relative"',
        'done',
        'echo "[PASS] pre-sync backup written to $backup"',
    ]
    return '\n'.join(lines)


def remote_tooling_script() -> str:
    return '\n'.join([
        'set -uo pipefail',
        'missing=""',
        'for tool in curl python3 tar; do',
        '  command -v "$tool" >/dev/null 2>&1 || missing="$missing $tool"',
        'done',
        'if [ -n "$missing" ]; then',
        '  echo "[FAIL] remote tools missing:$missing" >&2',
        '  exit 1',
        'fi',
        'echo "[PASS] remote tooling: curl python3 tar"',
    ])


def _python_assert_code(checks) -> str:
    """One-liner that validates a healthz payload (``sys.argv[1]``) fail-closed."""
    terms = []
    for key, expected in checks.items():
        if isinstance(expected, bool):
            terms.append(f'd.get("{key}") is {expected!r}')
        else:
            terms.append(f'd.get("{key}") == {expected!r}')
    return 'import json,sys; d=json.loads(sys.argv[1]); assert ' + ' and '.join(terms) + ', d'


def healthz_script(url: str, checks, *, allow_offline: bool) -> str:
    """curl a loopback /healthz and assert the lock invariants.

    ``allow_offline=True`` mirrors deploy/pi/verify-cold-boot.sh: an unreachable
    station is [INFO] (fail-closed: nothing is running), but an ONLINE station that
    reports ``unlocked=true`` / ``motion_enabled=true`` fails the gate.
    """
    lines = [
        'set -uo pipefail',
        f'url={shlex.quote(url)}',
        'if ! payload=$(curl -fsS --max-time 3 "$url" 2>/dev/null); then',
    ]
    if allow_offline:
        lines += [
            '  echo "[INFO] $url offline - locked invariants not asserted (nothing is running)"',
            '  exit 0',
        ]
    else:
        lines += [
            '  echo "[FAIL] $url unreachable" >&2',
            '  exit 1',
        ]
    lines += [
        'fi',
        'python3 -c ' + shlex.quote(_python_assert_code(checks)) + ' "$payload"',
        f'echo "[PASS] locked invariants hold: {url}"',
    ]
    return '\n'.join(lines)


def chassis_ownership_script(legacy_unit: str = LEGACY_CHASSIS_UNIT) -> str:
    """8099 has exactly one owner: the legacy chassis panel must stay disabled."""
    return '\n'.join([
        'set -uo pipefail',
        f'enabled=$(systemctl --user is-enabled {shlex.quote(legacy_unit)} 2>/dev/null || true)',
        f'active=$(systemctl --user is-active {shlex.quote(legacy_unit)} 2>/dev/null || true)',
        'if [ "$enabled" = "enabled" ] || [ "$active" = "active" ]; then',
        f'  echo "[FAIL] {legacy_unit} is $enabled/$active but 8099 belongs to c26-auto-grasp.service" >&2',
        f'  echo "       remediation: systemctl --user disable --now {legacy_unit}" >&2',
        '  exit 1',
        'fi',
        'echo "[PASS] 8099 has a single owner (legacy chassis panel disabled/inactive)"',
    ])


#: Endpoint + assert contract for every supervised console this track deploys.
HEALTHZ_CONTRACT = (
    {
        'name': '8095 arm station locked (ok, hardware_mode=true, unlocked=false)',
        'url': 'http://127.0.0.1:8095/healthz',
        'checks': {'ok': True, 'hardware_mode': True, 'unlocked': False},
        'allow_offline': False,
    },
    {
        'name': '8099 auto-grasp idle & locked (ok, port=8099, motion_enabled=false, unlocked=false)',
        'url': 'http://127.0.0.1:8099/healthz',
        'checks': {'ok': True, 'port': 8099, 'motion_enabled': False, 'unlocked': False},
        'allow_offline': True,
    },
    {
        'name': '8100 hub stays motion-free (ok, motion_enabled=false)',
        'url': 'http://127.0.0.1:8100/healthz',
        'checks': {'ok': True, 'motion_enabled': False},
        'allow_offline': False,
    },
)


#: Idle invariants checked BEFORE the restart phase.  A deploy must never interrupt
#: a live operator session, so the preflight refuses to continue unless both stations
#: report the exact boot state (8095 locked, 8099 not running).
PREFLIGHT_IDLE_CONTRACT = (
    {
        'name': '8095 arm station idle (unlocked=false)',
        'url': 'http://127.0.0.1:8095/healthz',
        'checks': {'unlocked': False},
        'allow_offline': True,
    },
    {
        'name': '8099 auto-grasp idle (running=false, motion_enabled=false)',
        'url': 'http://127.0.0.1:8099/healthz',
        'checks': {'running': False, 'motion_enabled': False},
        'allow_offline': True,
    },
)


def verify_commands(*, remote_root: str = DEFAULT_REMOTE_ROOT,
                    legacy_unit: str = LEGACY_CHASSIS_UNIT) -> list:
    """Read-only acceptance steps run after the restart (all loopback only)."""
    steps = []
    for contract in HEALTHZ_CONTRACT:
        steps.append({
            'name': contract['name'],
            'url': contract['url'],
            'checks': dict(contract['checks']),
            'allow_offline': contract['allow_offline'],
            'required': True,
            'command': healthz_script(contract['url'], contract['checks'],
                                      allow_offline=contract['allow_offline']),
        })
    steps.append({
        'name': '8099 single-owner guard (legacy chassis panel stays disabled)',
        'url': None,
        'checks': {},
        'allow_offline': False,
        'required': True,
        'command': chassis_ownership_script(legacy_unit),
    })
    steps.append({
        'name': 'cold-boot gate (deploy/pi/verify-cold-boot.sh, read-only)',
        'url': None,
        'checks': {},
        'allow_offline': False,
        'required': True,
        'command': 'set -euo pipefail\n'
                   f'bash {shlex.quote(remote_path_for(remote_root, "deploy/pi/verify-cold-boot.sh"))}',
    })
    return steps


def preflight_commands() -> list:
    """Read-only checks proving the Pi is idle before anything is replaced."""
    steps = [{
        'name': 'remote tooling present (curl, python3, tar)',
        'command': remote_tooling_script(),
        'required': True,
        'allow_offline': False,
        'note': 'read-only: the restart/verify phases depend on these binaries',
    }]
    for contract in PREFLIGHT_IDLE_CONTRACT:
        steps.append({
            'name': f"idle before deploy: {contract['name']}",
            'command': healthz_script(contract['url'], contract['checks'],
                                      allow_offline=True),
            'required': True,
            'allow_offline': True,
            'note': 'read-only: refuses to restart a station that is unlocked/running',
        })
    return steps


# --------------------------------------------------------------------------- #
# plan
# --------------------------------------------------------------------------- #
def plan(*, repo_root=None, host: str = DEFAULT_HOST, user: str = DEFAULT_USER,
         port: int = DEFAULT_PORT, identity=None,
         remote_root: str = DEFAULT_REMOTE_ROOT,
         backup_root: str = DEFAULT_REMOTE_BACKUP_ROOT, execute: bool = False,
         env=None, utc_ts=None) -> dict:
    """Build the full deployment plan.  Side-effect free: reads files, runs nothing."""
    root = Path(repo_root).resolve() if repo_root is not None else REPO_ROOT
    environment = os.environ if env is None else env
    secret, secret_source = resolve_secret(environment)
    auth = {
        'method': 'sshpass-env' if secret else 'ssh-key',
        'secret_env': SECRET_ENV,
        'secret_source': secret_source,
        'secret_present': bool(secret),
        'identity': str(identity) if identity else None,
        'sshpass_available': shutil.which('sshpass') is not None,
    }
    target = {
        'host': host,
        'user': user,
        'port': int(port),
        'remote_root': remote_root,
        'unit_dir': REMOTE_UNIT_DIR,
        'backup_root': backup_root,
    }

    files = []
    for entry in sync_files(root):
        path = entry['path']
        files.append({
            'local_path': entry['local_path'],
            'remote_path': remote_path_for(remote_root, entry['local_path']),
            'size': path.stat().st_size,
            'sha256': sha256_file(path),
            'description': entry['description'],
            'protected': entry['local_path'] in PROTECTED_TRUTH_FILES,
        })
    totals = {
        'file_count': len(files),
        'bytes': sum(item['size'] for item in files),
        'protected_count': sum(1 for item in files if item['protected']),
    }
    backup_dir = remote_backup_path(utc_ts, backup_root=backup_root)

    phases = {
        'preflight': [_remote_step(step['name'], step['command'], stage='preflight',
                                   note=step['note'])
                      for step in preflight_commands()],
        'backup': [_remote_step('pre-sync backup of the remote sync roots',
                                backup_script(remote_root, backup_dir),
                                stage='backup',
                                note=f'copies to {backup_dir}')],
        'upload': [_remote_step(
            'stream the SHA256-pinned archive into the remote runtime tree',
            'bash -c ' + shlex.quote(
                f'mkdir -p {shlex.quote(remote_root)} && '
                f'tar -xz -C {shlex.quote(remote_root)}'),
            stage='upload',
            stdin='sync-archive',
            note=f'{totals["file_count"]} files, {totals["bytes"]} bytes, gzip tar over one ssh session',
        )],
        'install': [_remote_step('install the two user units + chmod the shell gates',
                                 install_script(remote_root),
                                 stage='install',
                                 note=f'writes {REMOTE_UNIT_DIR}/c26-*.service (no start, no enable)')],
        'restart': [_remote_step(command, command, stage='restart',
                                 note='enable = boot persistence, try-restart = reload code if already running')
                    for command in restart_commands()],
        'verify': [_remote_step(step['name'], step['command'], stage='verify',
                                note=step.get('url') or 'read-only acceptance gate')
                   for step in verify_commands(remote_root=remote_root)],
    }
    for steps in phases.values():
        for step in steps:
            step['argv'] = ssh_base_argv(host=host, user=user, port=int(port),
                                         identity=identity,
                                         secret_present=bool(secret)) + [step['command']]
            step['shell'] = shlex.join(step['argv'])

    warnings = [
        '--execute uploads into a RUNNING runtime tree: take the backup phase first, '
        'and only deploy while 8095 is unlocked=false and 8099 is running=false '
        '(the preflight phase enforces this).',
        'restarting c26-arm-hand-eye.service drops a live operator session back to '
        'LOCKED; that is fail-closed, but it will abort a calibration session in progress.',
        '8099 is owned by c26-auto-grasp.service. Never enable c26-test-chassis.service '
        'next to it: both bind 8099 and the healthz gate becomes ambiguous.',
        'ssh uses StrictHostKeyChecking=accept-new: pre-seed known_hosts (ssh-keyscan) '
        'if you want strict host-key verification on the first deploy.',
    ]
    if files:
        protected = [item['local_path'] for item in files if item['protected']]
        if protected:
            warnings.append(
                'uploading accepted read-only calibration truths byte-identically: '
                + ', '.join(protected)
                + ' - confirm the Pi copy is not newer before --execute.')
    if secret:
        warnings.append('password auth: SSHPASS is passed through sshpass -e and never '
                        'appears in argv, in this plan or in --json output.')
    else:
        warnings.append(f'no {SECRET_ENV} in the environment: --execute will use '
                        'key/agent auth (BatchMode=yes, no prompt fallback).')

    notes = [
        'DRY-RUN by default: no upload, no restart, no motion command exists in this plan.',
        'both new units boot locked/idle and open no serial port, so the restart phase '
        'cannot produce motion; start them explicitly after review if they are new.',
        'deploy/pi/install-c26-test-hub.sh is the full-rebuild path for a separate '
        'checkout; sync_to_pi.py is the incremental path into the runtime tree.',
        'the cold-boot gate stays read-only and is the final acceptance step.',
    ]

    return {
        'schema': SCHEMA,
        'generated_at_utc': datetime.datetime.now(datetime.timezone.utc)
        .strftime('%Y-%m-%dT%H:%M:%SZ'),
        'dry_run': not execute,
        'execute_requested': bool(execute),
        'target': target,
        'auth': auth,
        'remote_backup_dir': backup_dir,
        'units': {
            'install': list(INSTALLED_UNITS),
            'restart': list(RESTART_UNITS),
            'legacy_8099_owner_must_stay_disabled': LEGACY_CHASSIS_UNIT,
        },
        'files': files,
        'totals': totals,
        'phases': phases,
        'warnings': warnings,
        'notes': notes,
    }


# --------------------------------------------------------------------------- #
# human-readable rendering
# --------------------------------------------------------------------------- #
def format_plan_text(plan_payload: dict) -> str:
    target = plan_payload['target']
    auth = plan_payload['auth']
    totals = plan_payload['totals']
    lines = [
        f'== C26 Pi deployment plan ({plan_payload["schema"]}) ==',
        f'target        : {target["user"]}@{target["host"]}:{target["port"]} '
        f'-> {target["remote_root"]}',
        f'auth          : {auth["method"]} ({auth["secret_source"]}, '
        f'identity={auth["identity"] or "-"})',
        f'mode          : {"EXECUTE" if plan_payload["execute_requested"] else "DRY-RUN (default)"}',
        f'backup dir    : {plan_payload["remote_backup_dir"]}',
        f'units         : install={", ".join(plan_payload["units"]["install"])}',
        f'                restart={", ".join(plan_payload["units"]["restart"])}',
        f'files         : {totals["file_count"]} files, {totals["bytes"]} bytes '
        f'({totals["protected_count"]} protected truth files)',
        '',
        '-- files (sha256 pinned) --',
    ]
    for item in plan_payload['files']:
        marker = ' [protected]' if item['protected'] else ''
        lines.append(f'  {item["sha256"]}  {item["size"]:>8}  {item["local_path"]}{marker}')
    lines.append('')
    for stage, steps in plan_payload['phases'].items():
        lines.append(f'-- {stage} --')
        for step in steps:
            lines.append(f'  * {step["name"]}')
            for command_line in step['command'].splitlines():
                lines.append(f'    | {command_line}')
        lines.append('')
    lines.append('-- warnings --')
    lines.extend(f'  ! {warning}' for warning in plan_payload['warnings'])
    lines.append('-- notes --')
    lines.extend(f'  - {note}' for note in plan_payload['notes'])
    if not plan_payload['execute_requested']:
        lines.append('')
        lines.append('nothing was uploaded or restarted (add --execute to deploy).')
    return '\n'.join(lines)


# --------------------------------------------------------------------------- #
# execution
# --------------------------------------------------------------------------- #
def build_sync_archive(repo_root, files) -> bytes:
    """gzip tar of every planned file (in memory; no external tar on the host)."""
    root = Path(repo_root).resolve() if repo_root is not None else REPO_ROOT
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode='w:gz') as archive:
        for item in files:
            archive.add(root / item['local_path'], arcname=item['local_path'])
    return buffer.getvalue()


def _decode(raw) -> str:
    if raw is None:
        return ''
    if isinstance(raw, bytes):
        return raw.decode('utf-8', 'replace')
    return str(raw)


def _tail(text: str, limit: int = 1200) -> str:
    text = text.strip()
    return text if len(text) <= limit else '...' + text[-limit:]


def execute_plan(plan_payload: dict, *, secret, run, repo_root=None) -> dict:
    """Run the plan phases in order, aborting on the first required failure."""
    environment = dict(os.environ)
    if secret:
        environment['SSHPASS'] = secret
    result = {'ok': True, 'failed_phase': None, 'phases': []}
    for stage, steps in plan_payload['phases'].items():
        stage_result = {'stage': stage, 'ok': True, 'steps': []}
        for step in steps:
            kwargs = {'capture_output': True, 'env': environment}
            if step.get('stdin') == 'sync-archive':
                kwargs['input'] = build_sync_archive(repo_root, plan_payload['files'])
            else:
                kwargs['input'] = b''
            outcome = run(step['argv'], **kwargs)
            returncode = int(getattr(outcome, 'returncode', 0))
            step_result = {
                'name': step['name'],
                'argv': step['argv'],
                'returncode': returncode,
                'ok': returncode == 0,
                'stdout': _tail(_decode(getattr(outcome, 'stdout', b''))),
                'stderr': _tail(_decode(getattr(outcome, 'stderr', b''))),
                'required': bool(step['required']),
            }
            stage_result['steps'].append(step_result)
            if returncode != 0:
                stage_result['ok'] = False
                result['ok'] = False
                result['failed_phase'] = stage
                stage_result['failed_step'] = step['name']
                result['phases'].append(stage_result)
                return result
        result['phases'].append(stage_result)
    return result


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='sync_to_pi.py',
        description='C26 Pi deployment orchestrator (DRY-RUN unless --execute).',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=('Auth: --identity <key> for key auth, or export C26_PI_PASSWORD for '
                'sshpass -e password auth. The secret is read from the environment '
                'only and never appears in the plan.'),
    )
    parser.add_argument('--host', default=DEFAULT_HOST, help='Pi host or IP')
    parser.add_argument('--user', default=DEFAULT_USER, help='Pi service user')
    parser.add_argument('--port', type=int, default=DEFAULT_PORT, help='SSH port')
    parser.add_argument('--identity', default=None,
                        help='private key for key auth (implies ssh -i)')
    parser.add_argument('--remote-root', default=DEFAULT_REMOTE_ROOT,
                        help='remote runtime tree (default %(default)s)')
    parser.add_argument('--backup-root', default=DEFAULT_REMOTE_BACKUP_ROOT,
                        help='remote backup parent (default %(default)s)')
    parser.add_argument('--repo-root', default=None,
                        help='local repository root (default: the checkout holding this file)')
    parser.add_argument('--utc-ts', default=None,
                        help='override the UTC stamp of the backup dir (testing aid)')
    parser.add_argument('--json', action='store_true',
                        help='emit the machine-readable plan on stdout')
    # --dry-run is the explicit spelling of the default mode; the two modes are
    # mutually exclusive so a typo cannot turn a review run into a real deploy.
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dry-run', dest='dry_run', action='store_true',
                      help='read-only plan (the default): never uploads, never restarts')
    mode.add_argument('--execute', action='store_true',
                      help='actually run the plan (default: dry-run, uploads nothing)')
    return parser


def main(argv=None, env=None, run=None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    environment = dict(os.environ) if env is None else env
    runner = run or subprocess.run
    secret, secret_source = resolve_secret(environment)

    if args.execute:
        if not secret and not args.identity:
            print(f'refusing --execute: pass --identity <key> or export {SECRET_ENV}',
                  file=sys.stderr)
            return 2
        if secret and shutil.which('sshpass') is None:
            print('refusing --execute: sshpass is not installed, and the secret is only '
                  f'ever handed to sshpass -e (environment {SECRET_ENV})', file=sys.stderr)
            return 2
        if args.identity:
            identity_path = Path(args.identity).expanduser()
            if not identity_path.is_file():
                print(f'refusing --execute: identity file not found: {identity_path}',
                      file=sys.stderr)
                return 2
            args.identity = str(identity_path)

    plan_payload = plan(
        repo_root=args.repo_root,
        host=args.host,
        user=args.user,
        port=args.port,
        identity=args.identity,
        remote_root=args.remote_root,
        backup_root=args.backup_root,
        execute=args.execute,
        env=environment,
        utc_ts=args.utc_ts,
    )

    exit_code = 0
    if args.execute:
        outcome = execute_plan(plan_payload, secret=secret, run=runner,
                               repo_root=args.repo_root)
        plan_payload['execution'] = outcome
        exit_code = 0 if outcome['ok'] else 1

    if args.json:
        print(json.dumps(plan_payload, indent=2, sort_keys=True))
    else:
        print(format_plan_text(plan_payload))
        if args.execute:
            execution = plan_payload['execution']
            print()
            print('== execution ==')
            for phase in execution['phases']:
                print(f'  [{phase["stage"]}] {"ok" if phase["ok"] else "FAILED"}')
                for step in phase['steps']:
                    print(f'    {"ok" if step["ok"] else "FAIL"} (rc={step["returncode"]}) '
                          f'{step["name"]}')
                    if step['stdout']:
                        print(f'      stdout: {step["stdout"]}')
                    if step['stderr']:
                        print(f'      stderr: {step["stderr"]}')
            print(f'  result: {"OK" if execution["ok"] else "FAILED at " + str(execution["failed_phase"])}')
    return exit_code


if __name__ == '__main__':
    raise SystemExit(main())
