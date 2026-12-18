import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]


def invoke(*args):
    return subprocess.run([sys.executable, '-B', '-m', 'visual_alignment', *map(str, args)],
                          cwd=ROOT, capture_output=True, text=True, timeout=60)


def test_blank_profile_cli_writes_once_and_blocks_missing_measurements(tmp_path):
    path = tmp_path / 'profile.json'
    made = invoke('init-profile', '--output', path)
    assert made.returncode == 0, made.stderr
    assert path.is_file()
    result = invoke('check-profile', '--profile', path)
    assert result.returncode == 2
    assert json.loads(result.stdout)['status'] == 'blocked'
    assert invoke('init-profile', '--output', path).returncode == 2


def test_portable_package_cli_can_verify_without_enabling_hardware(tmp_path):
    root = tmp_path / 'release'
    result = invoke('build-package', '--output', root)
    assert result.returncode == 0, result.stderr
    checked = invoke('verify-package', '--root', root)
    assert checked.returncode == 0, checked.stderr
    assert json.loads(checked.stdout)['hardware_enabled'] is False
    (root / 'visual_alignment/profile.py').write_text('tampered', encoding='utf-8')
    assert invoke('verify-package', '--root', root).returncode == 2


def test_console_help_and_firmware_audit_are_exposed():
    result = invoke('console', '--help')
    assert result.returncode == 0, result.stderr
    assert '--data-root' in result.stdout
    assert 'audit-firmware' in invoke('--help').stdout
    assert 'infer-recording' in invoke('--help').stdout
