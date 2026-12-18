"""Hermetic contract tests for deploy/pi/sync_to_pi.py (no network, no subprocess).

The orchestrator is the only thing that will ever upload to the Pi, so its default
behaviour has to be boring: DRY-RUN unless ``--execute`` is explicit, credentials
from the environment only, a SHA256 manifest of everything it would send, a
timestamped remote backup path, and a restart/verify command set that is provably
loopback-only and lock-asserting.  Every test here runs in-memory against a
synthetic repo tree or against the real ``deploy/pi`` artifacts; none of them opens
a socket or spawns a process.
"""
from __future__ import annotations

import importlib.util
import json
import re
import shlex
import tarfile
import io
from pathlib import Path

import pytest

WORKTREE = Path(__file__).resolve().parents[3]
DEPLOY_PI = WORKTREE / 'deploy' / 'pi'
SYNC_SCRIPT = DEPLOY_PI / 'sync_to_pi.py'

SECRET_SENTINEL = 'sentinel-not-a-real-password-9c1f'
FORBIDDEN_COMMAND_TOKENS = ('$c26arm!', '$dst!', 'submit_twist', 'send_servos',
                            'motion_enabled=true', '--armed', 'car:', '#00')


def _load_module():
    spec = importlib.util.spec_from_file_location('c26_sync_to_pi_under_test', SYNC_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SYNC = _load_module()


# --------------------------------------------------------------------------- #
# helpers / fixtures
# --------------------------------------------------------------------------- #
class Outcome:
    def __init__(self, returncode=0, stdout=b'', stderr=b''):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def recorder(calls, results=None):
    """Fake ``subprocess.run``: records argv/kwargs and never spawns anything."""
    def run(argv, **kwargs):
        calls.append({'argv': list(argv), 'kwargs': kwargs})
        if results is not None:
            return results.pop(0)
        return Outcome()
    return run


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8', newline='\n')
    return path


def _mini_repo(root: Path) -> Path:
    """A synthetic repo tree that satisfies SYNC_ENTRIES without touching the worktree."""
    for name in ('c26-arm-hand-eye.service', 'c26-auto-grasp.service',
                 'verify-cold-boot.sh', 'install-c26-test-hub.sh', 'sync_to_pi.py'):
        source = DEPLOY_PI / name
        _write(root / 'deploy' / 'pi' / name,
               source.read_text(encoding='utf-8'))
    _write(root / 'c26_test_hub' / '__init__.py', '# hub\n')
    _write(root / 'c26_test_hub' / 'server.py', '# server\n')
    _write(root / 'c26_test_hub' / '__pycache__' / 'server.cpython-311.pyc', 'noise')
    _write(root / 'visual_servo_nav' / '__init__.py', '# vsn\n')
    _write(root / 'visual_servo_nav' / 'auto_grasp_web.py', '# web\n')
    _write(root / 'calibration' / '__init__.py', '# cal\n')
    _write(root / 'calibration' / 'charuco_intrinsics_640x480.json', '{}\n')
    _write(root / 'calibration' / 'eye_in_hand_c26_20261208.json', '{}\n')
    _write(root / 'c26_isaac' / 'control_link.py', '# link\n')
    _write(root / 'visual_servo_config.json', '{"schema": "c26-visual-servo-config-v1"}\n')
    return root


@pytest.fixture()
def mini_repo(tmp_path):
    return _mini_repo(tmp_path / 'repo')


@pytest.fixture()
def mini_plan(mini_repo):
    return SYNC.plan(repo_root=mini_repo, env={}, utc_ts='20261212T000000Z')


ALL_STEPS = lambda plan_payload: [step for steps in plan_payload['phases'].values()
                                  for step in steps]


# --------------------------------------------------------------------------- #
# 1. dry-run is the default, execution requires --execute
# --------------------------------------------------------------------------- #
def test_plan_defaults_to_dry_run(mini_repo):
    payload = SYNC.plan(repo_root=mini_repo, env={})
    assert payload['dry_run'] is True
    assert payload['execute_requested'] is False
    assert payload['schema'] == 'c26-pi-sync-plan-v1'


def test_plan_marks_dry_run_false_only_when_execute_is_requested(mini_repo):
    payload = SYNC.plan(repo_root=mini_repo, env={}, execute=True)
    assert payload['dry_run'] is False
    assert payload['execute_requested'] is True


def test_cli_without_execute_uploads_nothing(mini_repo, capsys):
    calls = []
    code = SYNC.main(['--json', '--repo-root', str(mini_repo)], env={},
                     run=recorder(calls))
    assert code == 0
    assert calls == [], 'dry-run must never spawn a process'
    out = json.loads(capsys.readouterr().out)
    assert out['dry_run'] is True
    assert 'execution' not in out


def test_cli_text_plan_says_nothing_was_uploaded(mini_repo, capsys):
    code = SYNC.main(['--repo-root', str(mini_repo)], env={}, run=recorder([]))
    assert code == 0
    text = capsys.readouterr().out
    assert 'DRY-RUN (default)' in text
    assert 'nothing was uploaded or restarted' in text


def test_cli_accepts_the_explicit_dry_run_flag(mini_repo, capsys):
    """``--dry-run`` is the explicit spelling of the default mode (never uploads)."""
    calls = []
    code = SYNC.main(['--dry-run', '--json', '--repo-root', str(mini_repo)],
                     env={}, run=recorder(calls))
    assert code == 0
    assert calls == [], '--dry-run must never spawn a process'
    out = json.loads(capsys.readouterr().out)
    assert out['dry_run'] is True
    assert out['execute_requested'] is False
    assert 'execution' not in out


def test_cli_rejects_dry_run_and_execute_together(mini_repo):
    """A typo may never turn a review run into a real deploy."""
    calls = []
    with pytest.raises(SystemExit) as excinfo:
        SYNC.main(['--dry-run', '--execute', '--json', '--repo-root', str(mini_repo)],
                  env={}, run=recorder(calls))
    assert excinfo.value.code == 2
    assert calls == [], 'a refused flag combination must not touch the network'


def test_cli_execute_without_credentials_refuses_and_does_not_run(mini_repo, capsys):
    calls = []
    code = SYNC.main(['--execute', '--json', '--repo-root', str(mini_repo)],
                     env={}, run=recorder(calls))
    assert code == 2, 'missing credentials must abort before any ssh call'
    assert calls == []
    assert 'refusing --execute' in capsys.readouterr().err


def test_cli_execute_refuses_when_sshpass_is_missing(mini_repo, monkeypatch, capsys):
    monkeypatch.setattr(SYNC.shutil, 'which', lambda name: None)
    calls = []
    code = SYNC.main(['--execute', '--json', '--repo-root', str(mini_repo)],
                     env={SYNC.SECRET_ENV: SECRET_SENTINEL}, run=recorder(calls))
    assert code == 2
    assert calls == []
    assert 'sshpass' in capsys.readouterr().err


def test_cli_execute_refuses_a_missing_identity_file(mini_repo, capsys):
    calls = []
    code = SYNC.main(['--execute', '--json', '--repo-root', str(mini_repo),
                      '--identity', str(mini_repo / 'no-such-key')],
                     env={}, run=recorder(calls))
    assert code == 2
    assert calls == []
    assert 'identity file not found' in capsys.readouterr().err


# --------------------------------------------------------------------------- #
# 2. secrets: environment only, never in the plan, never in argv
# --------------------------------------------------------------------------- #
def test_secret_is_read_from_the_environment_only(monkeypatch):
    assert SYNC.resolve_secret({}) == (None, 'absent')
    assert SYNC.resolve_secret({SYNC.SECRET_ENV: 'abc'}) == ('abc', f'env:{SYNC.SECRET_ENV}')
    assert SYNC.resolve_secret({}) == (None, 'absent')
    monkeypatch.delenv(SYNC.SECRET_ENV, raising=False)
    assert SYNC.resolve_secret() == (None, 'absent')
    monkeypatch.setenv(SYNC.SECRET_ENV, 'from-real-env')
    assert SYNC.resolve_secret() == ('from-real-env', f'env:{SYNC.SECRET_ENV}')


def test_plan_never_contains_the_secret(mini_repo):
    payload = SYNC.plan(repo_root=mini_repo, env={SYNC.SECRET_ENV: SECRET_SENTINEL})
    assert payload['auth']['secret_present'] is True
    assert payload['auth']['secret_source'] == f'env:{SYNC.SECRET_ENV}'
    assert payload['auth']['method'] == 'sshpass-env'
    assert SECRET_SENTINEL not in json.dumps(payload)


def test_plan_never_contains_the_secret_even_without_it_set(mini_repo):
    payload = SYNC.plan(repo_root=mini_repo, env={})
    assert payload['auth']['secret_present'] is False
    assert payload['auth']['method'] == 'ssh-key'
    assert payload['auth']['secret_source'] == 'absent'


def test_module_source_has_no_hardcoded_password():
    source = SYNC_SCRIPT.read_text(encoding='utf-8')
    assert SYNC.SECRET_ENV == 'C26_PI_PASSWORD'
    assert 'C26_PI_PASSWORD' in source
    # no literal assignment to a credential-ish name and no password on the argv
    assert not re.search(r'(?i)\b(password|passwd|secret|passphrase)\s*=\s*[\'"]', source)
    assert not re.search(r'sshpass\s+-p', source), 'the secret must ride SSHPASS, not argv'
    assert 'sshpass' in source and "'-e'" in source


def test_password_auth_keeps_the_secret_out_of_argv(mini_repo, monkeypatch, capsys):
    monkeypatch.setattr(SYNC.shutil, 'which', lambda name: '/usr/bin/sshpass')
    calls = []
    code = SYNC.main(['--execute', '--json', '--repo-root', str(mini_repo)],
                     env={SYNC.SECRET_ENV: SECRET_SENTINEL}, run=recorder(calls))
    assert code == 0
    assert calls, 'execute mode must drive the plan'
    for call in calls:
        assert call['argv'][:2] == ['sshpass', '-e']
        assert SECRET_SENTINEL not in ' '.join(call['argv'])
        assert call['kwargs']['env']['SSHPASS'] == SECRET_SENTINEL
    assert SECRET_SENTINEL not in capsys.readouterr().out


def test_key_auth_uses_identity_and_batch_mode(mini_repo, tmp_path):
    key = _write(tmp_path / 'id_ed25519_test', 'not-a-real-key\n')
    calls = []
    code = SYNC.main(['--execute', '--json', '--repo-root', str(mini_repo),
                      '--host', 'pi.test', '--identity', str(key)],
                     env={}, run=recorder(calls))
    assert code == 0
    assert calls
    for call in calls:
        argv = call['argv']
        assert argv[0] == 'ssh'
        assert str(key) in argv and '-i' in argv
        assert 'BatchMode=yes' in argv
        assert 'sshpass' not in argv


# --------------------------------------------------------------------------- #
# 3. SHA256 manifest of every listed file
# --------------------------------------------------------------------------- #
def test_plan_pins_unit_files_and_cold_boot_gate_with_sha256(mini_plan, mini_repo):
    files = {item['local_path']: item for item in mini_plan['files']}
    for required in ('deploy/pi/c26-arm-hand-eye.service',
                     'deploy/pi/c26-auto-grasp.service',
                     'deploy/pi/verify-cold-boot.sh'):
        assert required in files, f'{required} must be part of the deployment plan'
        entry = files[required]
        assert re.fullmatch(r'[0-9a-f]{64}', entry['sha256'])
        assert entry['sha256'] == SYNC.sha256_file(mini_repo / required)
        assert entry['size'] == (mini_repo / required).stat().st_size
        assert entry['remote_path'] == f"/home/zh3/c26_test_bench/{required}"


def test_plan_hashes_every_listed_file_and_counts_totals(mini_plan):
    for item in mini_plan['files']:
        assert re.fullmatch(r'[0-9a-f]{64}', item['sha256'])
    assert mini_plan['totals']['file_count'] == len(mini_plan['files'])
    assert mini_plan['totals']['bytes'] == sum(item['size'] for item in mini_plan['files'])


def test_plan_covers_the_python_packages_changed_by_this_track(mini_plan):
    prefixes = {item['local_path'].split('/')[0] for item in mini_plan['files']}
    assert {'c26_test_hub', 'visual_servo_nav', 'calibration', 'deploy'} <= prefixes
    paths = {item['local_path'] for item in mini_plan['files']}
    assert 'c26_isaac/control_link.py' in paths         # serial/wheel transport
    assert 'visual_servo_config.json' in paths


def test_plan_skips_caches_and_bytecode(mini_plan):
    for item in mini_plan['files']:
        assert '__pycache__' not in item['local_path']
        assert not item['local_path'].endswith('.pyc')


def test_plan_flags_protected_calibration_truths(mini_plan):
    protected = {item['local_path'] for item in mini_plan['files'] if item['protected']}
    assert protected == set(SYNC.PROTECTED_TRUTH_FILES)
    assert mini_plan['totals']['protected_count'] == len(protected)
    assert any('read-only calibration truths' in warning for warning in mini_plan['warnings'])


def test_plan_covers_the_real_repository_artifacts():
    payload = SYNC.plan(repo_root=WORKTREE, env={}, utc_ts='20261212T000000Z')
    files = {item['local_path']: item for item in payload['files']}
    for required in ('deploy/pi/c26-arm-hand-eye.service',
                     'deploy/pi/c26-auto-grasp.service',
                     'deploy/pi/verify-cold-boot.sh',
                     'deploy/pi/sync_to_pi.py'):
        assert required in files, f'{required} is missing from the real deployment plan'
        assert files[required]['sha256'] == SYNC.sha256_file(WORKTREE / required)
    assert payload['totals']['file_count'] > 50


# --------------------------------------------------------------------------- #
# 4. remote backup path
# --------------------------------------------------------------------------- #
def test_remote_backup_path_shape():
    path = SYNC.remote_backup_path('20261212T000000Z')
    assert path == '/home/zh3/c26_deploy/backups/20261212T000000Z-pre-sync'
    assert path.endswith('-pre-sync')


def test_remote_backup_path_normalises_an_iso_stamp():
    assert SYNC.remote_backup_path('2026-12-12T04:55:00Z') == \
        '/home/zh3/c26_deploy/backups/20261212T045500Z-pre-sync'


def test_remote_backup_path_honours_a_custom_root():
    assert SYNC.remote_backup_path('20261212T000000Z', backup_root='/srv/backups') == \
        '/srv/backups/20261212T000000Z-pre-sync'


def test_utc_stamp_shape():
    assert re.fullmatch(r'\d{8}T\d{6}Z', SYNC.utc_stamp())


def test_plan_carries_the_timestamped_backup_dir(mini_plan):
    assert mini_plan['remote_backup_dir'] == \
        '/home/zh3/c26_deploy/backups/20261212T000000Z-pre-sync'
    backup_steps = mini_plan['phases']['backup']
    assert len(backup_steps) == 1
    command = backup_steps[0]['command']
    assert mini_plan['remote_backup_dir'] in command
    assert 'cp -a' in command
    for path in ('deploy/pi', 'c26_test_hub', 'visual_servo_nav', 'calibration',
                 'visual_servo_config.json'):
        assert path in command


# --------------------------------------------------------------------------- #
# 5. restart / verify command shape
# --------------------------------------------------------------------------- #
def test_restart_commands_reload_then_try_restart_each_unit():
    commands = SYNC.restart_commands()
    assert commands[0] == 'systemctl --user daemon-reload'
    for unit in SYNC.RESTART_UNITS:
        assert f'systemctl --user enable {unit}' in commands
        assert f'systemctl --user try-restart {unit}' in commands
    # plain restart would START a stopped hardware-facing unit; try-restart cannot.
    assert not any(re.search(r'systemctl --user restart\b', c) for c in commands)
    assert not any('--user start' in c for c in commands)


def test_plan_restart_phase_matches_restart_commands(mini_plan):
    emitted = [step['command'] for step in mini_plan['phases']['restart']]
    assert emitted == SYNC.restart_commands()


def test_verify_commands_cover_8095_8099_8100_with_lock_asserts():
    steps = SYNC.verify_commands()
    commands = '\n'.join(step['command'] for step in steps)
    for port in (8095, 8099, 8100):
        assert f'http://127.0.0.1:{port}/healthz' in commands
    assert 'd.get("unlocked") is False' in commands
    assert 'd.get("motion_enabled") is False' in commands
    assert 'd.get("port") == 8099' in commands
    assert 'deploy/pi/verify-cold-boot.sh' in commands
    assert 'c26-test-chassis.service' in commands


def test_verify_8099_is_allowed_offline_but_8095_and_8100_are_not():
    by_url = {step['url']: step for step in SYNC.verify_commands() if step['url']}
    assert by_url['http://127.0.0.1:8099/healthz']['allow_offline'] is True
    assert by_url['http://127.0.0.1:8095/healthz']['allow_offline'] is False
    assert by_url['http://127.0.0.1:8100/healthz']['allow_offline'] is False
    assert by_url['http://127.0.0.1:8095/healthz']['checks'] == \
        {'ok': True, 'hardware_mode': True, 'unlocked': False}
    assert by_url['http://127.0.0.1:8099/healthz']['checks'] == \
        {'ok': True, 'port': 8099, 'motion_enabled': False, 'unlocked': False}


def test_every_emitted_url_is_loopback(mini_plan):
    commands = '\n'.join(step['command'] for step in ALL_STEPS(mini_plan))
    urls = re.findall(r'https?://[^\s"\']+', commands)
    assert urls, 'the plan must poll the local consoles'
    for url in urls:
        assert url.startswith('http://127.0.0.1:'), f'non-loopback endpoint: {url}'


def test_plan_phase_order_is_fail_closed(mini_plan):
    assert list(mini_plan['phases']) == ['preflight', 'backup', 'upload', 'install',
                                         'restart', 'verify']
    preflight = '\n'.join(step['command'] for step in mini_plan['phases']['preflight'])
    # read-only, and it refuses to restart a live station
    assert 'd.get("unlocked") is False' in preflight
    assert 'd.get("running") is False' in preflight
    assert 'systemctl' not in preflight.replace('systemd', '')
    assert 'tar' in preflight  # remote tooling probe


def test_upload_phase_streams_a_tar_over_ssh(mini_plan):
    steps = mini_plan['phases']['upload']
    assert len(steps) == 1
    assert steps[0]['stdin'] == 'sync-archive'
    assert 'tar -xz -C /home/zh3/c26_test_bench' in steps[0]['command']
    assert 'mkdir -p /home/zh3/c26_test_bench' in steps[0]['command']


def test_install_phase_never_enables_the_legacy_chassis_panel(mini_plan):
    text = '\n'.join(step['command'] for stage in ('install', 'restart')
                     for step in mini_plan['phases'][stage])
    assert 'c26-test-chassis.service' not in text
    assert 'systemctl --user start' not in text


def test_every_step_has_an_ssh_argv_without_a_secret(mini_plan):
    for step in ALL_STEPS(mini_plan):
        assert isinstance(step['argv'], list) and step['argv']
        assert step['argv'][0] == 'ssh'
        assert 'BatchMode=yes' in step['argv']
        assert step['argv'][-1] == step['command']
        assert step['shell'] == shlex.join(step['argv'])


def test_emitted_commands_hold_no_motion_token(mini_plan):
    text = '\n'.join(step['command'] for step in ALL_STEPS(mini_plan)).lower()
    for forbidden in FORBIDDEN_COMMAND_TOKENS:
        assert forbidden not in text, f'deployment plan must never contain {forbidden!r}'


# --------------------------------------------------------------------------- #
# 6. execution runs the plan in order and aborts on failure
# --------------------------------------------------------------------------- #
def test_execution_runs_every_phase_and_reports_ok(mini_repo, mini_plan):
    calls = []
    result = SYNC.execute_plan(mini_plan, secret=None, run=recorder(calls),
                               repo_root=mini_repo)
    assert result['ok'] is True
    assert result['failed_phase'] is None
    assert [phase['stage'] for phase in result['phases']] == list(mini_plan['phases'])
    assert len(calls) == len(ALL_STEPS(mini_plan))
    # the upload step hands the in-memory gzip archive to ssh on stdin
    upload_call = calls[sum(len(steps) for stage, steps in mini_plan['phases'].items()
                            if stage in ('preflight', 'backup'))]
    assert upload_call['kwargs']['input'][:2] == b'\x1f\x8b'


def test_execution_aborts_on_the_first_failed_phase(mini_plan):
    calls = []
    results = [Outcome(), Outcome(returncode=1, stderr=b'boom')]
    result = SYNC.execute_plan(mini_plan, secret='secret-value',
                               run=recorder(calls, results),
                               repo_root=None)
    assert result['ok'] is False
    assert result['failed_phase'] == 'preflight'
    assert len(calls) == 2, 'phases after the failure must not run'
    assert calls[0]['kwargs']['env']['SSHPASS'] == 'secret-value'


def test_execution_attach_secret_only_to_the_environment(mini_plan):
    calls = []
    SYNC.execute_plan(mini_plan, secret=SECRET_SENTINEL, run=recorder(calls), repo_root=None)
    for call in calls:
        assert call['kwargs']['env']['SSHPASS'] == SECRET_SENTINEL
        assert SECRET_SENTINEL not in ' '.join(call['argv'])


def test_sync_archive_matches_the_planned_files(mini_repo, mini_plan):
    archive_bytes = SYNC.build_sync_archive(mini_repo, mini_plan['files'])
    assert archive_bytes[:2] == b'\x1f\x8b'
    with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode='r:gz') as archive:
        names = archive.getnames()
    assert names == [item['local_path'] for item in mini_plan['files']]
