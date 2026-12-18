"""Static contract tests for the C26 Pi user systemd units (deploy/pi/*.service).

The units are the deploy topology of this track: 8095 arm/eye-in-hand station and
8099 auto-grasp console.  These tests are hermetic (file reads only, no network, no
subprocess) and lock the fail-closed invariants that must survive future edits:

* valid user-unit shape (``[Unit]``/``[Service]``/``[Install]`` + ``default.target``);
* exactly one ``ExecStart=`` with the module pinned by ``-B -m``;
* loopback-only binding (no ``0.0.0.0`` / non-127.0.0.1 ``--host``);
* no motion/arming token, no legacy servo-frame token;
* 8099 ownership documented against ``c26-test-chassis.service``.
"""
from __future__ import annotations

import shlex
from pathlib import Path

import pytest

DEPLOY_PI = Path(__file__).resolve().parents[1]
ARM_UNIT = DEPLOY_PI / 'c26-arm-hand-eye.service'
GRASP_UNIT = DEPLOY_PI / 'c26-auto-grasp.service'
INSTALL_SH = DEPLOY_PI / 'install-c26-test-hub.sh'
CALIBRATED_CHASSIS_CONFIG = '/home/zh3/c26_deploy/visual_servo_config_calibrated.json'
DEPLOY_PYTHON = '/home/zh3/c26_deploy/.venv/bin/python'
UNITS = (ARM_UNIT, GRASP_UNIT)

# Tokens that may never appear anywhere in a unit (comment or directive).
FORBIDDEN_TOKENS = ('$c26arm!', '$dst!', 'submit_twist', 'send_servos',
                    'motion_enabled=true', '--armed', 'car:', '#00')


def _text(unit: Path) -> str:
    return unit.read_text(encoding='utf-8')


def _section_names(text: str) -> list[str]:
    return [line.strip()[1:-1] for line in text.splitlines()
            if line.strip().startswith('[') and line.strip().endswith(']')]


def _directive_values(text: str, name: str) -> list[str]:
    prefix = name + '='
    values = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith('#'):
            continue
        if stripped.startswith(prefix):
            values.append(stripped[len(prefix):].strip())
    return values


def _single_exec_tokens(text: str) -> list[str]:
    values = _directive_values(text, 'ExecStart')
    assert len(values) == 1, f'expected exactly one ExecStart= line, got {values!r}'
    return shlex.split(values[0])


def _flag_value(tokens: list[str], flag: str) -> str:
    assert flag in tokens, f'missing {flag} in ExecStart: {tokens!r}'
    index = tokens.index(flag)
    assert index + 1 < len(tokens), f'{flag} has no value in ExecStart: {tokens!r}'
    return tokens[index + 1]


@pytest.mark.parametrize('unit', UNITS, ids=lambda p: p.name)
def test_unit_file_exists_and_is_utf8_lf(unit: Path):
    assert unit.is_file(), f'missing user unit {unit}'
    raw = unit.read_bytes()
    assert b'\r\n' not in raw, f'{unit.name} must keep LF endings for the Pi'
    assert not raw.startswith(b'\xef\xbb\xbf'), f'{unit.name} must be UTF-8 without BOM'
    decoded = raw.decode('utf-8')  # raises if the file is not UTF-8
    assert decoded.strip(), f'{unit.name} must not be empty'


@pytest.mark.parametrize('unit', UNITS, ids=lambda p: p.name)
def test_unit_has_required_sections_and_default_target(unit: Path):
    text = _text(unit)
    names = _section_names(text)
    for required in ('Unit', 'Service', 'Install'):
        assert required in names, f'{unit.name} is missing [{required}]'
    assert names.index('Unit') < names.index('Service') < names.index('Install')
    assert _directive_values(text, 'WantedBy') == ['default.target']


@pytest.mark.parametrize('unit', UNITS, ids=lambda p: p.name)
def test_unit_has_exactly_one_exec_start_on_the_deployed_python(unit: Path):
    tokens = _single_exec_tokens(_text(unit))
    assert tokens[0] == DEPLOY_PYTHON, f'{unit.name} must use the deployed venv python'
    assert tokens[1] == '-B', f'{unit.name} must run with -B (no bytecode writes)'
    assert tokens[2] == '-m', f'{unit.name} must pin its entry point with -m'
    assert _directive_values(_text(unit), 'Type') == ['simple']


def test_arm_hand_eye_unit_pins_loopback_8095_with_hardware():
    tokens = _single_exec_tokens(_text(ARM_UNIT))
    assert tokens[3] == 'calibration.arm_hand_eye_web'
    assert 'calibration.arm_hand_eye_web' in tokens
    assert _flag_value(tokens, '--host') == '127.0.0.1'
    assert _flag_value(tokens, '--port') == '8095'
    assert '--hardware' in tokens
    assert _flag_value(tokens, '--storage') == '/home/zh3/c26_deploy/test-hub/hand_eye_arm'
    # --serial-port is deliberately left to the module default (the single verified
    # CH340 by-id path), so a hand-typed typo can never redirect the arm station.
    assert '--serial-port' not in tokens


def test_arm_hand_eye_unit_documents_locked_boot():
    text = _text(ARM_UNIT)
    lowered = text.lower()
    assert 'locked' in lowered
    assert 'unlocked=false' in lowered, 'must document that the controller boots locked'
    assert 'dialout' in lowered, 'must document the serial group requirement'


def test_auto_grasp_unit_pins_loopback_8099_and_calibrated_chassis_config():
    tokens = _single_exec_tokens(_text(GRASP_UNIT))
    assert tokens[3] == 'visual_servo_nav.auto_grasp_web'
    assert _flag_value(tokens, '--host') == '127.0.0.1'
    assert _flag_value(tokens, '--port') == '8099'
    assert _flag_value(tokens, '--chassis-config') == CALIBRATED_CHASSIS_CONFIG


def test_auto_grasp_unit_documents_8099_mutual_exclusion_with_chassis_panel():
    text = _text(GRASP_UNIT)
    comments = '\n'.join(line for line in text.splitlines()
                         if line.strip().startswith('#'))
    assert 'c26-test-chassis.service' in comments, \
        'auto-grasp unit must name the legacy 8099 owner it replaces'
    assert '8099' in comments
    lowered = comments.lower()
    assert any(word in lowered for word in ('exclusive', 'mutual', 'collid', 'coexist')), \
        'comments must state that the two 8099 services are mutually exclusive'


def test_auto_grasp_unit_does_not_bind_8095_or_enable_a_session():
    text = _text(GRASP_UNIT)
    tokens = _single_exec_tokens(text)
    assert '--port' in tokens and '8095' not in tokens, \
        'the grasp console must not try to own the arm station port'
    lowered = text.lower()
    assert 'starts with running=false' in lowered or 'running=false' in lowered
    assert 'motion_enabled=false' in lowered, 'must document the idle/locked boot state'


@pytest.mark.parametrize('unit', UNITS, ids=lambda p: p.name)
def test_unit_never_binds_a_non_loopback_host(unit: Path):
    tokens = _single_exec_tokens(_text(unit))
    if '--host' in tokens:
        assert _flag_value(tokens, '--host') == '127.0.0.1'
    lowered = _text(unit).lower()
    assert '0.0.0.0' not in lowered, f'{unit.name} must never bind all interfaces'
    assert 'localhost' not in lowered or '127.0.0.1' in lowered


@pytest.mark.parametrize('unit', UNITS, ids=lambda p: p.name)
def test_unit_contains_no_motion_or_arming_token(unit: Path):
    lowered = _text(unit).lower()
    for forbidden in FORBIDDEN_TOKENS:
        assert forbidden not in lowered, f'{unit.name} must never contain {forbidden!r}'
    tokens = _single_exec_tokens(_text(unit))
    for flag in ('--armed', '--send-servos', '--submit-twist', '--unlock',
                 '--motion-enabled', '--start-session'):
        assert flag not in tokens, f'{unit.name} must not enable motion via {flag}'


@pytest.mark.parametrize('unit', UNITS, ids=lambda p: p.name)
def test_unit_keeps_hardening_and_restart_policy(unit: Path):
    text = _text(unit)
    assert _directive_values(text, 'Restart') == ['on-failure']
    assert _directive_values(text, 'NoNewPrivileges') == ['yes']
    assert _directive_values(text, 'PrivateTmp') == ['yes']
    assert _directive_values(text, 'ProtectSystem') == ['full']


# --------------------------------------------------------------------------- #
# the full-install helper must stay in sync with these units
# --------------------------------------------------------------------------- #
def test_install_script_writes_both_new_units():
    raw = INSTALL_SH.read_bytes()
    assert b'\r\n' not in raw, 'install helper must keep LF endings for the Pi'
    text = raw.decode('utf-8')
    assert 'UNIT_ARM_HAND_EYE=c26-arm-hand-eye.service' in text
    assert 'UNIT_AUTO_GRASP=c26-auto-grasp.service' in text
    assert 'write_unit "$UNIT_ARM_HAND_EYE" <<UNIT' in text
    assert 'write_unit "$UNIT_AUTO_GRASP" <<UNIT' in text
    for token in ('-B -m calibration.arm_hand_eye_web', '--port 8095', '--hardware'):
        assert token in text, f'install helper lost {token!r}'
    for token in ('-B -m visual_servo_nav.auto_grasp_web', '--port 8099',
                  CALIBRATED_CHASSIS_CONFIG):
        assert token in text, f'install helper lost {token!r}'
    assert '--host 127.0.0.1' in text


def test_install_script_never_enables_the_legacy_8099_owner():
    text = INSTALL_SH.read_text(encoding='utf-8')
    # enabling both 8099 owners would make the cold-boot healthz gate ambiguous
    assert 'systemctl --user enable "$UNIT_CHASSIS"' not in text
    assert 'systemctl --user enable "$UNIT_AUTO_GRASP"' not in text or \
        'for unit in "$UNIT_HUB" "$UNIT_ARM_HAND_EYE" "$UNIT_AUTO_GRASP"' in text
    assert '"$UNIT_CHASSIS"' in text, 'the chassis unit must still be explicitly disabled'
    assert 'systemctl --user disable "$unit"' in text
    assert 'c26-test-chassis.service' in text
    lowered = text.lower()
    assert '8099' in text and ('互斥' in text or 'exclusive' in lowered)
