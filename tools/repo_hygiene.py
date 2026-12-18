"""Read-only / dry-run-only repository hygiene planner for the C26 workspace.

Track 6 preparation only: this tool *audits* the repository and *prints a plan*.
It never mutates anything -- no ``git bundle``, no ``git filter-repo``, no ``git gc``,
no ``git commit/push``, no file deletion and no SSH connection.  Every planned command
is emitted as an argument vector (never a shell string) tagged
``executed=False`` / ``requires_operator_approval=True`` so an operator can review it
before running anything by hand.

What it audits (all read-only):

  * tracked large files (blob sizes straight out of ``git ls-tree -r -l``),
  * ``.git`` object/pack/garbage size from ``git count-objects -v``,
  * configured remotes and whether one exists at all,
  * branch / HEAD / dirty state,
  * the ``.gitignore`` training-log / cache hygiene rules.

What it plans (never runs):

  * a reproducible ``git bundle`` backup of every ref,
  * a ``git filter-repo`` slimming run that must happen in a throw-away clone of that
    bundle (the source worktree must never be rewritten),
  * a Raspberry Pi SSH-key migration (generate -> ssh-copy-id -> BatchMode verify).

Usage::

    python -B tools/repo_hygiene.py --json hygiene-report.json
    python -B tools/repo_hygiene.py --large-threshold-mb 20 --top 25 --pi-host zh3@pi-c26.local

``--execute`` is deliberately refused: this planner has no execution path at all.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

SCHEMA = 'c26-repo-hygiene-v1'
DEFAULT_LARGE_THRESHOLD_MB = 50.0
DEFAULT_PI_HOST = 'zh3@pi-c26.local'
DEFAULT_CLONE_NAME = 'c26-repo-slim'
#: Patterns the repository ``.gitignore`` must ship: raw training stdout and the
#: bytecode/test caches are never committed again.
REQUIRED_GITIGNORE_PATTERNS = (
    'train_log*.txt',
    'train_phase*.log',
    '*.log',
    '__pycache__/',
    '.pytest_cache/',
)
#: The only git subcommands this planner is allowed to shell out to.  Everything
#: mutating (filter-repo, gc, commit, push, reset, clean, checkout, rm, ...) is refused
#: by ``run_git`` before a process is ever spawned.
READ_ONLY_GIT_SUBCOMMANDS = frozenset({
    'rev-parse', 'ls-tree', 'ls-files', 'count-objects', 'remote', 'status',
    'rev-list', 'config', 'for-each-ref', 'cat-file', 'log', 'show',
})


class RepoHygieneError(RuntimeError):
    """Raised when the planner is asked to do anything but read and describe."""


# ---------------------------------------------------------------------------
# Read-only primitives
# ---------------------------------------------------------------------------
def run_git(repo, argv, *, timeout_s=180.0):
    """Run one **read-only** git command and return its stdout.

    ``argv`` is an argument vector, never a shell string.  Any subcommand outside
    :data:`READ_ONLY_GIT_SUBCOMMANDS` raises :class:`RepoHygieneError` *before* a
    process is spawned, so this function structurally cannot slim, commit or push.
    """
    args = [str(part) for part in argv]
    if not args:
        raise RepoHygieneError('refusing to run an empty git command')
    if args[0] not in READ_ONLY_GIT_SUBCOMMANDS:
        raise RepoHygieneError(
            f'refusing non read-only git subcommand {args[0]!r}: this planner is '
            f'read-only (dry-run only); allowed: {sorted(READ_ONLY_GIT_SUBCOMMANDS)}')
    proc = subprocess.run(['git', *args], cwd=str(repo), capture_output=True,
                          timeout=timeout_s, check=False)
    # Decode explicitly: the locale codec (e.g. GBK on Chinese Windows) cannot decode
    # the real repository's UTF-8 paths, and ``text=True`` would raise inside the
    # subprocess reader thread instead of reporting a clean git error.
    stdout = (proc.stdout or b'').decode('utf-8', 'surrogateescape')
    stderr = (proc.stderr or b'').decode('utf-8', 'surrogateescape')
    if proc.returncode != 0:
        raise RepoHygieneError(
            f'git {args[0]} failed with exit {proc.returncode}: '
            f'{(stderr or stdout).strip()}')
    return stdout


def read_gitignore_patterns(path):
    """Return the active (non-comment, non-blank) patterns of one .gitignore file."""
    p = Path(path)
    if not p.is_file():
        return []
    patterns = []
    for raw in p.read_text(encoding='utf-8', errors='replace').splitlines():
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        patterns.append(line)
    return patterns


def check_gitignore(path):
    """Report which required ignore patterns are missing (never raises)."""
    p = Path(path)
    patterns = read_gitignore_patterns(p)
    missing = [want for want in REQUIRED_GITIGNORE_PATTERNS if want not in patterns]
    return {
        'path': str(p),
        'exists': p.is_file(),
        'required': list(REQUIRED_GITIGNORE_PATTERNS),
        'patterns': patterns,
        'missing': missing,
        'ok': p.is_file() and not missing,
    }


def _tracked_blobs(repo):
    """``[(path, bytes)]`` for every blob in HEAD, from ``git ls-tree -r -l``."""
    out = run_git(repo, ['ls-tree', '-r', '-l', '-z', '--full-tree', 'HEAD'])
    rows = []
    for record in out.split('\0'):
        if not record:
            continue
        meta, _, path = record.partition('\t')
        parts = meta.split()
        if len(parts) < 4 or parts[1] != 'blob':
            continue
        try:
            size = int(parts[3])
        except ValueError:  # pragma: no cover - ls-tree prints '-' for non-blobs
            continue
        rows.append((path, size))
    return rows


def _count_objects(repo):
    """Parse ``git count-objects -v`` (all sizes are reported in bytes here)."""
    info = {}
    for line in run_git(repo, ['count-objects', '-v']).splitlines():
        key, _, value = line.partition(':')
        key = key.strip()
        value = value.strip()
        if not key or not value:
            continue
        try:
            info[key] = int(value)
        except ValueError:  # pragma: no cover - defensive, git prints ints
            info[key] = value
    kib = 1024
    return {
        'objects_count': int(info.get('count', 0)),
        'loose_size_bytes': int(info.get('size', 0)) * kib,
        'in_pack': int(info.get('in-pack', 0)),
        'packs': int(info.get('packs', 0)),
        'pack_size_bytes': int(info.get('size-pack', 0)) * kib,
        'garbage_files': int(info.get('garbage', 0)),
        'garbage_size_bytes': int(info.get('size-garbage', 0)) * kib,
        'prune_packable': int(info.get('prune-packable', 0)),
    }


def _git_paths(repo):
    git_dir = Path(run_git(repo, ['rev-parse', '--absolute-git-dir']).strip())
    common_raw = run_git(repo, ['rev-parse', '--git-common-dir']).strip()
    common_dir = Path(common_raw)
    if not common_dir.is_absolute():
        common_dir = (Path(repo) / common_dir).resolve()
    toplevel = Path(run_git(repo, ['rev-parse', '--show-toplevel']).strip()).resolve()
    return toplevel, git_dir, common_dir


def _remotes(repo):
    rows = []
    for line in run_git(repo, ['remote', '-v']).splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[-1] == '(fetch)':
            rows.append({'name': parts[0], 'url': parts[1]})
    return rows


# ---------------------------------------------------------------------------
# Audit
# ---------------------------------------------------------------------------
def audit(repo='.', *, large_threshold_mb=DEFAULT_LARGE_THRESHOLD_MB, top=10,
          gitignore_path=None):
    """Return the read-only repository audit report (nothing is written)."""
    root = Path(repo).resolve()
    toplevel, git_dir, common_dir = _git_paths(root)
    blobs = _tracked_blobs(root)
    objects = _count_objects(root)
    remotes = _remotes(root)
    branch = run_git(root, ['rev-parse', '--abbrev-ref', 'HEAD']).strip()
    head = run_git(root, ['rev-parse', 'HEAD']).strip()
    dirty_lines = [line for line in
                   run_git(root, ['status', '--porcelain']).splitlines() if line.strip()]

    threshold_bytes = int(float(large_threshold_mb) * 1024 * 1024)
    large = [{'path': path, 'bytes': size, 'mb': round(size / (1024 * 1024), 3)}
             for path, size in blobs if size >= threshold_bytes]
    large.sort(key=lambda row: (-row['bytes'], row['path']))
    total_bytes = sum(size for _, size in blobs)
    gitignore = check_gitignore(
        Path(gitignore_path) if gitignore_path is not None else toplevel / '.gitignore')

    return {
        'schema': SCHEMA,
        'mode': 'dry_run',
        'repo': str(toplevel),
        'head': {
            'commit': head,
            'branch': branch,
            'detached': branch == 'HEAD',
            'dirty': bool(dirty_lines),
            'dirty_paths': len(dirty_lines),
        },
        'git': {
            'git_dir': str(git_dir),
            'common_dir': str(common_dir),
            'is_linked_worktree': str(git_dir) != str(common_dir),
            **objects,
            'objects_size_bytes': objects['loose_size_bytes'] + objects['pack_size_bytes'],
        },
        'tracked': {
            'count': len(blobs),
            'total_bytes': total_bytes,
            'total_mb': round(total_bytes / (1024 * 1024), 3),
        },
        'large_threshold_mb': float(large_threshold_mb),
        'large_files': large[:max(0, int(top))],
        'large_files_count': len(large),
        'large_files_bytes': sum(row['bytes'] for row in large),
        'remotes': remotes,
        'remote_status': ('no_remote_configured' if not remotes else 'configured'),
        'gitignore': gitignore,
        'destructive_actions_executed': 0,
    }


# ---------------------------------------------------------------------------
# Plan (never executed)
# ---------------------------------------------------------------------------
def _step(kind, argv, *, cwd, destructive, notes, platform=None):
    return {
        'kind': kind,
        'argv': [str(part) for part in argv],
        'cwd': str(cwd),
        'destructive': bool(destructive),
        'requires_operator_approval': True,
        'executed': False,
        'notes': notes,
        **({'platform': platform} if platform else {}),
    }


def default_bundle_path(repo, head=None):
    """Deterministic backup bundle path derived from the repository HEAD."""
    root = Path(repo).resolve()
    commit = head or run_git(root, ['rev-parse', 'HEAD']).strip()
    return root.parent / f'c26-repo-backup-{commit[:12]}.bundle'


def build_plan(repo='.', *, large_files=None, bundle_path=None,
               clone_path=None, pi_host=DEFAULT_PI_HOST, head=None,
               remote_url='<NEW_REMOTE_URL>'):
    """Return the reproducible dry-run migration plan (a pure data structure).

    The same inputs always produce a byte-identical plan: no timestamps, no random
    suffixes, no hashes of the machine.  Every step is an argument vector that is
    explicitly *not* executed.
    """
    root = Path(repo).resolve()
    commit = head or run_git(root, ['rev-parse', 'HEAD']).strip()
    rows = list(large_files or [])
    paths = [str(row['path']) for row in rows]
    total_mb = round(sum(int(row.get('bytes', 0)) for row in rows) / (1024 * 1024), 3)
    bundle = Path(bundle_path) if bundle_path is not None else default_bundle_path(root, commit)
    clone = (Path(clone_path) if clone_path is not None
             else bundle.parent / DEFAULT_CLONE_NAME)
    home = Path.home()

    steps = [
        _step(
            'bundle_backup',
            ['git', 'bundle', 'create', bundle, '--all'],
            cwd=root, destructive=False,
            notes=('Creates a self-contained bundle with every ref before any history '
                   'work starts. Writes exactly one new file and touches no git object.'),
        ),
        _step(
            'verify_bundle',
            ['git', 'bundle', 'verify', bundle],
            cwd=root, destructive=False,
            notes='Read-only integrity proof that the backup bundle is restorable.',
        ),
        _step(
            'clone_from_bundle',
            ['git', 'clone', bundle, clone],
            cwd=bundle.parent, destructive=False,
            notes=('The slimming run happens in this throw-away clone only; the source '
                   'worktree and its git history are never rewritten.'),
        ),
        _step(
            'filter_repo_slimming',
            ['git', 'filter-repo', '--force', '--invert-paths']
            + [part for path in paths for part in ('--path', path)],
            cwd=clone, destructive=True,
            notes=(f'Drops {len(paths)} large tracked file(s) (~{total_mb} MB of blobs) '
                   'from the history of the clone. NEVER run this inside the C26 '
                   'worktrees; rewrite only the clone created in the previous step.'),
        ),
        _step(
            'verify_slimming',
            ['git', 'count-objects', '-v'],
            cwd=clone, destructive=False,
            notes=('Compare loose/pack bytes with the audit numbers above; also run '
                   '`git ls-files` in the clone and confirm none of the removed paths '
                   'is listed any more.'),
        ),
        _step(
            'reattach_remote',
            ['git', 'remote', 'add', 'origin', remote_url],
            cwd=clone, destructive=False,
            notes=('No remote is configured in this repository, so the slimmed clone '
                   'needs a fresh operator-chosen origin before it can be pushed.'),
        ),
        _step(
            'pi_ssh_key_generate',
            ['ssh-keygen', '-t', 'ed25519', '-C', 'c26-deploy', '-f',
             home / '.ssh' / 'id_ed25519_c26'],
            cwd=home, destructive=False,
            notes=('Dedicated deploy key for the Raspberry Pi. Run on the operator '
                   'workstation, keep the private key off the Pi and out of git.'),
        ),
        _step(
            'pi_ssh_key_migration',
            ['ssh-copy-id', '-i', home / '.ssh' / 'id_ed25519_c26.pub', pi_host],
            cwd=home, destructive=False, platform='linux/macos (ssh-copy-id)',
            notes=('Installs the public key only; no password is stored anywhere. On '
                   'Windows append the .pub content to ~/.ssh/authorized_keys on the '
                   'Pi by hand instead. Never executed by this planner.'),
        ),
        _step(
            'pi_ssh_verify',
            ['ssh', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=accept-new',
             pi_host, 'true'],
            cwd=home, destructive=False,
            notes=('Password-less key auth proof. BatchMode guarantees the command '
                   'fails instead of prompting for a password.'),
        ),
    ]
    return {
        'mode': 'dry_run',
        'repo': str(root),
        'head': commit,
        'bundle_path': str(bundle),
        'clone_path': str(clone),
        'pi_host': pi_host,
        'large_files': paths,
        'large_files_bytes': sum(int(row.get('bytes', 0)) for row in rows),
        'preconditions': [
            'operator approval before any step is executed by hand',
            'the source worktrees (D:/c26_isaac and .worktrees/*) are never rewritten',
            'the bundle backup must verify before the slimming clone is created',
            'no step may run while an unattended agent session is active',
        ],
        'steps': steps,
        'destructive_actions_executed': 0,
    }


def execute_plan(plan):
    """Always refuse: this planner is dry-run only and has no execution path."""
    raise RepoHygieneError(
        'refusing to execute the hygiene plan: tools/repo_hygiene.py is dry-run only '
        '(no git filter-repo, no git gc, no file deletion, no SSH). Review the plan '
        'and run the approved steps by hand.')


# ---------------------------------------------------------------------------
# Reporting / CLI
# ---------------------------------------------------------------------------
def render_text(report):
    """Human-readable DRY-RUN report (no side effects)."""
    git = report['git']
    lines = [
        f"C26 repo hygiene - DRY-RUN (read-only audit, {report['schema']})",
        f"repo            : {report['repo']}",
        f"HEAD / branch   : {report['head']['commit'][:12]} / {report['head']['branch']}"
        f"{' (dirty: %d)' % report['head']['dirty_paths'] if report['head']['dirty'] else ''}",
        f"linked worktree : {git['is_linked_worktree']} "
        f"(git_dir={git['git_dir']})",
        f".git objects    : loose {git['loose_size_bytes'] / 1024 ** 2:.2f} MB / "
        f"pack {git['pack_size_bytes'] / 1024 ** 2:.2f} MB / "
        f"garbage {git['garbage_size_bytes'] / 1024 ** 2:.2f} MB "
        f"({git['objects_count']} loose, {git['in_pack']} in {git['packs']} pack)",
        f"tracked files   : {report['tracked']['count']} "
        f"({report['tracked']['total_mb']} MB)",
        f"large files ≥{report['large_threshold_mb']} MB: {report['large_files_count']} "
        f"({report['large_files_bytes'] / 1024 ** 2:.2f} MB)",
    ]
    for row in report['large_files']:
        lines.append(f"  - {row['mb']:>10.2f} MB  {row['path']}")
    lines.append(f"remotes         : {report['remote_status']} "
                 + (json.dumps(report['remotes']) if report['remotes'] else ''))
    ignore = report['gitignore']
    lines.append(f".gitignore      : {'ok' if ignore['ok'] else 'MISSING ' + str(ignore['missing'])}")
    plan = report.get('plan')
    if plan:
        lines.append('')
        lines.append(f"Planned steps (NOT executed, approval required): "
                     f"{len(plan['steps'])}")
        lines.append(f"  bundle backup -> {plan['bundle_path']}")
        lines.append(f"  slimming clone -> {plan['clone_path']}")
        for index, step in enumerate(plan['steps'], 1):
            flag = 'DESTRUCTIVE' if step['destructive'] else 'read-only'
            lines.append(f"  {index}. [{flag}] {step['kind']}: "
                         f"{' '.join(step['argv'])}")
    lines.append('')
    lines.append('destructive actions executed: 0 (this planner never executes anything)')
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Read-only / dry-run-only C26 repository hygiene audit and plan.')
    parser.add_argument('--repo', default='.', help='repository (or linked worktree) path')
    parser.add_argument('--large-threshold-mb', type=float,
                        default=DEFAULT_LARGE_THRESHOLD_MB,
                        help='report tracked files at least this large (MB)')
    parser.add_argument('--top', type=int, default=10,
                        help='maximum number of large files to list')
    parser.add_argument('--bundle-out', type=Path, default=None,
                        help='planned backup bundle path (default: derived from HEAD)')
    parser.add_argument('--clone-out', type=Path, default=None,
                        help='planned throw-away slimming clone path')
    parser.add_argument('--pi-host', default=DEFAULT_PI_HOST,
                        help='Raspberry Pi ssh target for the planned key migration')
    parser.add_argument('--json', type=Path, default=None,
                        help='write the JSON report here (planned, not executed)')
    parser.add_argument('--execute', action='store_true',
                        help='REFUSED: kept only so the refusal is explicit and testable')
    args = parser.parse_args(argv)
    # Non-UTF-8 consoles (Chinese Windows/GBK) must degrade to '?' instead of aborting
    # the report when a tracked path is not representable in the terminal codec.
    try:
        sys.stdout.reconfigure(errors='replace')
    except (AttributeError, ValueError):  # pragma: no cover - exotic stdout objects
        pass
    if args.execute:
        parser.error(
            '--execute is refused: tools/repo_hygiene.py is a dry-run-only planner '
            '(no git filter-repo, no git gc, no deletion, no SSH). Review the printed '
            'plan and run the approved steps by hand.')
    if args.top < 0:
        parser.error('--top must be >= 0')
    if args.large_threshold_mb < 0:
        parser.error('--large-threshold-mb must be >= 0')
    try:
        report = audit(args.repo, large_threshold_mb=args.large_threshold_mb,
                       top=args.top)
        report['plan'] = build_plan(
            args.repo, large_files=report['large_files'],
            bundle_path=args.bundle_out, clone_path=args.clone_out,
            pi_host=args.pi_host, head=report['head']['commit'])
    except RepoHygieneError as exc:
        print(f'repo hygiene audit failed: {exc}', file=sys.stderr)
        return 2
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.json is not None:
        args.json.write_text(text + '\n', encoding='utf-8')
    print(render_text(report))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
