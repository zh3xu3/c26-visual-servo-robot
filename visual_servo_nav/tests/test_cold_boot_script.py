"""Contract tests for deploy/pi/verify-cold-boot.sh (static analysis only).

The script itself runs on the Raspberry Pi; these tests prove that it stays a
read-only cold-boot gate: valid bash syntax, covers the accepted hand-eye
calibration + 4-DOF grasp ONNX artifacts (including the SHA256 pin), keeps the
motion-free invariants, and never grows a motion/arming command.
"""
import re
import shutil
import subprocess
from pathlib import Path

import pytest

WORKTREE = Path(__file__).resolve().parents[2]
SCRIPT = WORKTREE / 'deploy' / 'pi' / 'verify-cold-boot.sh'
ACCEPTED_ONNX_SHA256 = '5b1d349cd3ac6da7b219059bb086c0d7dbed4a412bec1be3158d2d9f1e252d3d'


def _text():
    return SCRIPT.read_text(encoding='utf-8')


def _bash():
    for candidate in ('bash', shutil.which('bash')):
        if candidate and shutil.which(candidate):
            return candidate
    return None


def test_cold_boot_script_exists_and_is_executable_shell():
    assert SCRIPT.is_file()
    text = _text()
    assert text.startswith('#!/usr/bin/env bash')
    assert 'set -euo pipefail' in text


def test_cold_boot_script_has_valid_bash_syntax():
    bash = _bash()
    if bash is None:
        pytest.skip('bash is unavailable on this host (validated on the Pi instead)')
    # Feed the script on stdin as BYTES so a Windows-hosted bash (WSL / Git Bash)
    # never sees CRLF translation and never has to resolve a drive-letter path.
    proc = subprocess.run([bash, '-n', '-s'], input=_text().encode('utf-8'),
                          capture_output=True)
    assert proc.returncode == 0, proc.stderr.decode('utf-8', 'replace')


def test_cold_boot_script_uses_lf_endings():
    raw = SCRIPT.read_bytes()
    assert b'\r\n' not in raw, 'shell scripts must keep LF endings for the Pi'


def test_cold_boot_script_checks_new_model_and_hand_eye_artifacts():
    text = _text()
    # hand-eye calibration truth
    assert 'latest_eye_in_hand_result.json' in text
    assert 'stationary_board_gate' in text
    assert "ch['4']['enabled'] is False" in text
    # accepted 4-DOF grasp ONNX artifact with a pinned digest
    assert 's2_ff_target_4dof.onnx' in text
    assert ACCEPTED_ONNX_SHA256 in text
    assert 'hashlib.sha256' in text
    # grasp320 / search640 readiness is still asserted via the detector status
    assert "'frozen320'" in text and "'search640'" in text
    # offline verify.py must remain importable/parsable without hardware
    assert 'verify.py' in text
    # deployed dry-run modules must import
    assert 'visual_servo_nav.mission_orchestrator' in text
    assert 'visual_servo_nav.hand_eye_bridge' in text


def test_cold_boot_script_has_no_motion_or_arming_command():
    text = _text()
    lowered = text.lower()
    for forbidden in ('$c26arm!', '$dst!', 'submit_twist', 'send_servos',
                      'motion_enabled=true', '--armed', 'car:', '#00'):
        assert forbidden not in lowered, f'cold-boot check must never contain {forbidden!r}'
    # It must assert the locked / motion-free invariants instead.
    assert 'unlocked' in text
    assert 'ttyusb0' in lowered
    assert 'motion_enabled' in text


def test_cold_boot_script_fails_closed_on_any_failed_check():
    text = _text()
    assert re.search(r'\[ "\$FAIL" -eq 0 \]', text)
    assert text.rstrip().endswith('[ "$FAIL" -eq 0 ]')


def test_cold_boot_script_accepts_linger_or_gdm_autologin_for_autostart():
    text = _text()
    # This Pi boots the user session through GDM AutomaticLoginEnable=true; user
    # lingering is disabled.  Either mechanism satisfies "services start on boot".
    assert 'Linger=yes' in text
    assert 'AutomaticLoginEnable' in text
    assert 'AutomaticLogin' in text
    assert 'loginctl show-user' in text


def test_cold_boot_script_summary_counts_pass_and_fail():
    text = _text()
    assert 'PASS=$((PASS + 1))' in text
    assert 'FAIL=$((FAIL + 1))' in text
    assert '=== Summary: PASS=$PASS FAIL=$FAIL ===' in text

def test_cold_boot_script_fails_closed_when_no_owner_tool_is_installed():
    """A missing fuser/lsof must FAIL the gate, never silently count zero."""
    text = _text()
    assert 'command -v fuser' in text
    assert 'command -v lsof' in text
    assert 'neither fuser nor lsof' in text
    assert 'check_owner_count' in text


def test_cold_boot_script_does_not_trust_a_bare_fuser_pipe():
    text = _text()
    # The superseded shape (fuser ... | wc -w inside bash -c) reported 0 when the
    # tool was absent, so an unheld-serial gate could pass spuriously.
    assert 'check_owner_count' in text
    assert 'lsof -t' in text
    assert "usb-1a86_*" in text
    assert 'usb-OpenMV_*' in text
    assert 'ttyUSB0' in text


# --- Plan-3 (cube yaw) + auto-grasp console gates (2026-12-12) ---------------------
# The 8095/8099 stations are only useful if the deployed modules actually import and
# the chassis sign truth is provably calibrated.  These gates stay conditional where
# the Pi may legitimately lack the artifact (fail-closed, never fail-open).


def test_cold_boot_script_checks_plan3_and_auto_grasp_modules_import():
    text = _text()
    assert 'visual_servo_nav.cube_yaw_estimator' in text
    assert 'visual_servo_nav.auto_grasp_controller' in text
    # same deployed-venv style as the existing mission_orchestrator import check
    assert 'PYTHONPATH=/home/zh3/c26_test_bench' in text
    assert 'cd /home/zh3/c26_test_bench' in text
    assert '${PY} -B -c' in text


def test_cold_boot_script_validates_the_calibrated_chassis_config():
    text = _text()
    assert '/home/zh3/c26_deploy/visual_servo_config_calibrated.json' in text
    assert 'CALIBRATED_CHASSIS_CONFIG' in text
    assert "d.get('calibrated') is True" in text
    assert "'signs'" in text
    assert "for a in ('vx','vy','omega')" in text
    assert 'signs[a] in (1,-1)' in text
    # an absent artifact is [INFO] (the console then stays in dry-run), not a failure
    assert '[ -f "${CALIBRATED_CHASSIS_CONFIG}" ]' in text
    assert '[INFO] calibrated chassis config absent' in text


def test_cold_boot_script_checks_8099_console_is_idle_and_locked():
    text = _text()
    assert '127.0.0.1:8099/healthz' in text
    assert "d.get('port') == 8099" in text
    assert "d.get('unlocked') is False" in text
    assert "d.get('motion_enabled') is False" in text
    # offline is [INFO]; only an ONLINE station that violates the locks fails
    assert '[INFO] 8099 auto-grasp console offline' in text
    assert 'curl -fsS --max-time 3 http://127.0.0.1:8099/healthz' in text


def test_cold_boot_script_keeps_the_documented_gate_count():
    text = _text()
    literal_checks = re.findall(r'^\s*check "', text, re.MULTILINE)
    owner_checks = re.findall(r'^\s*check_owner_count "', text, re.MULTILINE)
    # 19 original literal gates + 3 new (import / calibrated config / 8099) = 22
    assert len(literal_checks) == 22
    assert len(owner_checks) == 3
    # docs pin the total: 22 baseline gate items + 3 new gates = 25 read-only gates
    assert len(literal_checks) + len(owner_checks) == 25

