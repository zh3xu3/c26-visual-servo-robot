"""Unit tests for the read-only / dry-run-only repo hygiene planner (Track 6 prep).

Every test asserts the planner never mutates the repository: HEAD, the worktree
status and the git object count are captured before and after, and the planned
bundle/remote/SSH steps must remain unexecuted text + argv arrays.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from tools import repo_hygiene as hyg

GIT = shutil.which('git')
pytestmark = pytest.mark.skipif(GIT is None, reason='git is not installed')

REQUIRED_IGNORES = (
    'train_log*.txt',
    'train_phase*.log',
    '*.log',
    '__pycache__/',
    '.pytest_cache/',
)


def _git(repo, *args, check=True):
    proc = subprocess.run([GIT, *args], cwd=str(repo), capture_output=True, text=True)
    if check and proc.returncode != 0:
        raise AssertionError(f'git {args} failed: {proc.stderr}')
    return proc.stdout.strip()


def _snapshot(repo):
    return {
        'head': _git(repo, 'rev-parse', 'HEAD'),
        'status': _git(repo, 'status', '--porcelain'),
        'objects': _git(repo, 'count-objects', '-v'),
    }


@pytest.fixture()
def sample_repo(tmp_path):
    """A throw-away repository with one large tracked blob and one small file.

    ``train_phase1.log`` is force-added on purpose: it reproduces the real repository
    situation where multi-GB logs were committed *before* the ignore rule existed, so
    the planner has something to audit and plan a history rewrite for.
    """
    repo = tmp_path / 'c26-sample'
    repo.mkdir()
    _git(repo, 'init', '-q', '-b', 'main')
    _git(repo, 'config', 'user.email', 'dsh@example.invalid')
    _git(repo, 'config', 'user.name', 'dsh test')
    (repo / '.gitignore').write_text('\n'.join(REQUIRED_IGNORES) + '\n', encoding='utf-8')
    (repo / 'README.md').write_text('c26 sample repository\n', encoding='utf-8')
    (repo / 'train_phase1.log').write_bytes(b'x' * (3 * 1024 * 1024))
    _git(repo, 'add', '-f', 'train_phase1.log')
    _git(repo, 'add', '.')
    _git(repo, 'commit', '-q', '-m', 'sample commit')
    return repo


def test_gitignore_ships_every_required_training_log_pattern():
    root = Path(hyg.__file__).resolve().parents[1]
    patterns = hyg.read_gitignore_patterns(root / '.gitignore')
    for required in REQUIRED_IGNORES:
        assert required in patterns, f'{required!r} missing from .gitignore'
    report = hyg.check_gitignore(root / '.gitignore')
    assert report['ok'] is True
    assert report['missing'] == []


def test_check_gitignore_reports_the_missing_patterns(tmp_path):
    path = tmp_path / '.gitignore'
    path.write_text('__pycache__/\n', encoding='utf-8')
    report = hyg.check_gitignore(path)
    assert report['ok'] is False
    assert 'train_log*.txt' in report['missing']
    assert '*.log' in report['missing']
    # An absent .gitignore is a reported finding, never a crash.
    absent = hyg.check_gitignore(tmp_path / 'no-such-file')
    assert absent['ok'] is False and absent['exists'] is False


def test_audit_reports_large_tracked_files_and_git_size(sample_repo):
    before = _snapshot(sample_repo)
    report = hyg.audit(sample_repo, large_threshold_mb=1.0)
    after = _snapshot(sample_repo)

    assert report['mode'] == 'dry_run'
    assert Path(report['repo']) == sample_repo.resolve()
    # The log is ignored for NEW commits but is still tracked, exactly like the real
    # multi-GB train logs: ignoring alone never un-tracks an existing blob, which is
    # why the plan needs an operator-approved history rewrite.
    ignored = subprocess.run([GIT, 'check-ignore', '--no-index', '-v', 'train_phase1.log'],
                             cwd=str(sample_repo), capture_output=True, text=True)
    assert ignored.returncode == 0 and 'train_phase1.log' in ignored.stdout
    assert report['head']['commit'] == before['head']
    assert report['head']['branch'] == 'main'
    assert report['head']['dirty'] is False
    paths = [row['path'] for row in report['large_files']]
    assert 'train_phase1.log' in paths
    assert 'README.md' not in paths
    row = next(r for r in report['large_files'] if r['path'] == 'train_phase1.log')
    assert row['bytes'] == 3 * 1024 * 1024
    assert row['mb'] == pytest.approx(3.0, abs=0.01)
    assert report['tracked']['count'] == 3
    assert report['tracked']['total_bytes'] > 3 * 1024 * 1024
    assert report['git']['objects_count'] >= 3
    assert report['git']['objects_size_bytes'] > 0
    assert report['remotes'] == []
    assert report['remote_status'] == 'no_remote_configured'
    assert report['destructive_actions_executed'] == 0

    # Nothing was touched by auditing.
    assert _snapshot(sample_repo) == before


def test_plan_is_reproducible_dry_run_text_and_never_executed(sample_repo):
    before = _snapshot(sample_repo)
    bundle = sample_repo.parent / 'bundle' / 'c26.bundle'
    plan_a = hyg.build_plan(sample_repo, large_files=[{'path': 'train_phase1.log',
                                                      'bytes': 3 * 1024 * 1024}],
                            bundle_path=bundle, pi_host='zh3@pi-c26.local')
    plan_b = hyg.build_plan(sample_repo, large_files=[{'path': 'train_phase1.log',
                                                       'bytes': 3 * 1024 * 1024}],
                            bundle_path=bundle, pi_host='zh3@pi-c26.local')
    assert plan_a == plan_b, 'the emitted plan must be byte-for-byte reproducible'
    steps = plan_a['steps']
    kinds = [s['kind'] for s in steps]
    assert kinds[0] == 'bundle_backup'
    assert 'filter_repo_slimming' in kinds
    assert 'pi_ssh_key_migration' in kinds
    for step in steps:
        assert isinstance(step['argv'], list) and step['argv'], step
        assert all(isinstance(part, str) for part in step['argv'])
        assert step['executed'] is False
        assert step['requires_operator_approval'] is True
        # No step may be a shell pipeline/chain; argv only.
        assert not any(ch in ' '.join(step['argv']) for ch in ('&&', '||', '|', ';'))
    bundle_step = steps[0]
    assert bundle_step['argv'][:3] == ['git', 'bundle', 'create']
    assert str(bundle) in bundle_step['argv']
    slimming = next(s for s in steps if s['kind'] == 'filter_repo_slimming')
    assert '--invert-paths' in slimming['argv']
    assert '--path' in slimming['argv']
    assert 'train_phase1.log' in slimming['argv']
    assert slimming['destructive'] is True
    ssh = next(s for s in steps if s['kind'] == 'pi_ssh_key_migration')
    assert any('ssh-copy-id' in part for part in ssh['argv'])
    assert 'zh3@pi-c26.local' in ' '.join(ssh['argv'])
    # No credential material may ride along in the plan (no sshpass, no password argv).
    plan_text = json.dumps(plan_a).lower()
    assert 'sshpass' not in plan_text
    assert 'password=' not in plan_text and '--password' not in plan_text
    assert not bundle.exists(), 'the planner must never create the backup bundle'
    assert _snapshot(sample_repo) == before


def test_run_git_only_allows_read_only_subcommands(sample_repo):
    assert hyg.run_git(sample_repo, ['rev-parse', '--short', 'HEAD']).strip()
    for forbidden in (['filter-repo', '--help'], ['gc', '--prune=now'], ['push'],
                      ['commit', '-m', 'x'], ['rm', '-r', '--cached', '.'],
                      ['reset', '--hard'], ['clean', '-fdx'], ['checkout', '--', '.']):
        with pytest.raises(hyg.RepoHygieneError, match='read-only'):
            hyg.run_git(sample_repo, forbidden)


def test_cli_dry_run_prints_report_and_writes_json(sample_repo, tmp_path, capsys):
    out = tmp_path / 'hygiene.json'
    code = hyg.main(['--repo', str(sample_repo), '--large-threshold-mb', '1',
                     '--json', str(out)])
    assert code == 0
    text = capsys.readouterr().out
    assert 'DRY-RUN' in text
    assert 'train_phase1.log' in text
    report = json.loads(out.read_text(encoding='utf-8'))
    assert report['mode'] == 'dry_run'
    assert report['schema'] == hyg.SCHEMA
    assert report['destructive_actions_executed'] == 0
    assert report['plan']['steps']


def test_cli_refuses_execute_and_stays_dry_run(sample_repo, tmp_path):
    out = tmp_path / 'hygiene-exec.json'
    with pytest.raises(SystemExit) as excinfo:
        hyg.main(['--repo', str(sample_repo), '--execute', '--json', str(out)])
    assert excinfo.value.code == 2
    assert not out.exists()
    with pytest.raises(hyg.RepoHygieneError, match='dry-run|destructive|read-only'):
        hyg.execute_plan(hyg.build_plan(sample_repo, large_files=[]))
