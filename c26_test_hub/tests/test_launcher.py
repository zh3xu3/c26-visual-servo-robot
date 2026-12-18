"""Launcher contract: one forwarded port, health-checked, no credentials stored."""
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]


def launcher():
    path = REPO / 'Start-C26-TestHub.ps1'
    assert path.is_file(), 'the Windows one-click launcher must ship'
    return path.read_text(encoding='utf-8')


def test_launcher_forwards_only_the_hub_port():
    text = launcher()
    assert '-L 8100:127.0.0.1:8100' in text
    for other in ('8092', '8097', '8098', '8099', '8101', '8102'):
        assert f'-L {other}:' not in text, f'the launcher must not forward {other}'


def test_launcher_waits_for_health_before_opening_the_browser():
    text = launcher()
    assert '/healthz' in text
    wait_loop = text.index('while ((Get-Date) -lt $deadline)')
    open_call = text.index('Start-Process $HomeUrl', wait_loop)
    assert open_call > wait_loop, 'the browser must open only after the health loop'
    assert 'http://127.0.0.1:8100/' in text


def test_launcher_uses_one_connection_for_start_and_tunnel():
    text = launcher()
    # A single ssh invocation carries the remote start and the -L forward, so a
    # password (if OpenSSH prompts) is asked for once, not twice.
    assert text.count("'-L',") == 1
    assert 'exec tail -f /dev/null' in text
    assert 'C26-HUB-STARTED' in text


def test_launcher_starts_the_pinned_unit_over_ssh():
    text = launcher()
    assert 'c26-test-hub.service' in text
    assert 'systemctl --user start' in text
    assert 'StrictHostKeyChecking=yes' in text
    # Key/agent auth is preferred when present; the same connection falls back
    # to OpenSSH's own prompt instead of a stored password.
    assert "'BatchMode=yes'" in text and "'BatchMode=no'" in text


def test_launcher_has_no_embedded_credentials():
    text = launcher().lower()
    for banned in ('password=', 'sshpass', 'plink -pw', 'passphrase='):
        assert banned not in text
    assert 'ConvertTo-SecureString' not in text


def test_launcher_defaults_come_from_one_explicit_parameter_set():
    text = launcher()
    for parameter in ('$PiHost', '$PiUser', '$HubPort', '$SshPort'):
        assert parameter in text, f'missing {parameter}'
    assert '100.97.4.90' in text and 'zh3' in text


def test_launcher_reuses_pinned_host_key_and_reports_failure():
    text = launcher()
    assert 'known_hosts' in text
    assert 'exit 1' in text.lower() or 'exit 1' in text
    assert 'finally' in text.lower(), 'the tunnel must be cleaned up'


def test_double_click_entry_exists_and_calls_the_script():
    for name in ('Start-C26-TestHub.cmd', 'Start-C26-TestHub.bat'):
        path = REPO / name
        if path.is_file():
            text = path.read_text(encoding='utf-8', errors='replace')
            assert 'Start-C26-TestHub.ps1' in text
            assert 'powershell' in text.lower() or 'pwsh' in text.lower()
            assert '$KeepTunnel = $true' in launcher(), \
                'double-click launch must keep the SSH tunnel alive by default'
            return
    pytest.fail('a double-clickable .cmd/.bat entry is required')


def test_pi_install_script_installs_and_removes_the_unit():
    path = REPO / 'deploy' / 'pi' / 'install-c26-test-hub.sh'
    assert path.is_file(), 'the Pi user-service installer must ship'
    text = path.read_text(encoding='utf-8')
    assert 'c26-test-hub.service' in text
    assert 'systemctl --user daemon-reload' in text
    assert '--uninstall' in text
    assert '127.0.0.1' in text
    for unit in ('c26-test-detector.service', 'c26-test-chassis.service',
                 'c26-test-arm.service', 'c26-test-stress.service'):
        assert unit in text


def test_install_script_does_not_touch_existing_camera_services():
    text = (REPO / 'deploy' / 'pi' / 'install-c26-test-hub.sh').read_text(
        encoding='utf-8')
    for forbidden in ('systemctl --user stop c26-openmv', 'systemctl --user disable c26-openmv',
                      'systemctl --user stop c26-vga640', 'kill ', 'pkill '):
        assert forbidden not in text


def test_install_script_ships_the_protocol_module_but_not_isaac_sim():
    """The fake wire needs c26_isaac.control_link; the rest of the package is huge."""
    text = (REPO / 'deploy' / 'pi' / 'install-c26-test-hub.sh').read_text(
        encoding='utf-8')
    assert 'c26_isaac/control_link.py' in text
    assert 'cp -a "$REPO_SRC/c26_isaac"' not in text, \
        'copying the whole c26_isaac package would drag in Isaac Sim'


def test_every_python_module_imported_by_the_installer_is_staged():
    from importlib import util

    text = (REPO / 'deploy' / 'pi' / 'install-c26-test-hub.sh').read_text(
        encoding='utf-8')
    for module in ('c26_test_hub', 'chassis_power_web', 'visual_servo_nav',
                   'visual_alignment', 'c26_isaac/control_link.py'):
        assert module in text, module


def test_chassis_panel_reuses_the_deployed_controller_not_a_copy():
    text = (REPO / 'c26_test_hub' / 'chassis.py').read_text(encoding='utf-8')
    assert 'from chassis_power_web import controller' in text
    assert 'from chassis_power_web.demo_wire import fake_link_factory' in text
    assert 'from chassis_power_web.server import' in text
    for forbidden in ('def wheel_signs', 'def twist_for', 'class JogController'):
        assert forbidden not in text, 'the controller must not be re-implemented'


def test_install_script_restarts_an_already_running_hub():
    """A redeploy must load the new code, but must not touch the camera services."""
    text = (REPO / 'deploy' / 'pi' / 'install-c26-test-hub.sh').read_text(
        encoding='utf-8')
    assert 'systemctl --user restart "$UNIT_HUB"' in text
    assert 'healthz' in text
    for forbidden in ('restart c26-openmv', 'restart c26-vga640',
                      'stop "$UNIT_DETECTOR"', 'stop "$UNIT_CHASSIS"'):
        assert forbidden not in text


def test_systemd_unit_template_is_loopback_bound():
    path = REPO / 'deploy' / 'pi' / 'c26-test-hub.service'
    assert path.is_file()
    text = path.read_text(encoding='utf-8')
    assert 'ExecStart=' in text
    assert '--host 127.0.0.1' in text
    assert '--port 8100' in text
    assert 'WantedBy=default.target' in text
    assert 'Restart=on-failure' in text
    assert 'Environment=PYTHONPATH=' in text


def test_helper_module_probes_are_pure_functions():
    from c26_test_hub.launcher import health_url, forward_args, parse_ssh_target

    target = parse_ssh_target('zh3@100.97.4.90')
    assert target == ('zh3', '100.97.4.90')
    with pytest.raises(ValueError):
        parse_ssh_target('100.97.4.90')
    with pytest.raises(ValueError):
        parse_ssh_target('zh3@')
    with pytest.raises(ValueError):
        parse_ssh_target('zh3@100.97.4.90; rm -rf /')
    args = forward_args(target, ssh_port=22, hub_port=8100)
    assert '-N' in args and '-L' in args
    assert '8100:127.0.0.1:8100' in args
    assert 'BatchMode=yes' in ' '.join(args)
    assert health_url(8100) == 'http://127.0.0.1:8100/healthz'


def test_forward_args_refuse_any_other_port():
    from c26_test_hub.launcher import forward_args

    for port in (8092, 8097, 8098, 8099, 8101, 8102, 22):
        with pytest.raises(ValueError):
            forward_args(('zh3', '100.97.4.90'), hub_port=port)


def test_start_args_name_the_pinned_unit_only():
    from c26_test_hub.launcher import start_args

    argv = start_args(('zh3', '100.97.4.90'))
    remote = argv[-1]
    assert 'c26-test-hub.service' in remote
    assert remote.count(';') == 0, 'no command chaining beyond the pinned unit'
    assert 'sudo' not in remote
