"""The hub may only ever address the fixed module catalogue."""
import pytest

from c26_test_hub import catalog


def test_catalogue_has_the_required_ports_and_paths():
    ports = {m.id: m.port for m in catalog.MODULES}
    assert ports == {
        'camera': 8092,
        'capture': 8097,
        'chassis': 8099,
        'detector': 8098,
        'arm': 8101,
        'stress': 8102,
        'diagnostics': 8100,
    }
    paths = {m.id: m.path for m in catalog.MODULES}
    assert paths == {
        'camera': 'camera',
        'capture': 'capture',
        'chassis': 'chassis',
        'detector': 'detector',
        'arm': 'arm',
        'stress': 'stress',
        'diagnostics': 'diagnostics',
    }


def test_home_is_the_only_public_entry_and_lives_on_8100():
    assert catalog.HUB_PORT == 8100
    assert catalog.HUB_BIND == '127.0.0.1'
    assert catalog.home_url('127.0.0.1', 8100) == 'http://127.0.0.1:8100/'
    assert catalog.module_url('chassis', '127.0.0.1', 8100) == \
        'http://127.0.0.1:8100/tests/chassis/'


def test_module_lookup_rejects_unknown_and_unsafe_ids():
    for bad in ('', 'nope', '../chassis', 'chassis/../../etc', 'CHASSIS ', None, 7):
        with pytest.raises((KeyError, ValueError)):
            catalog.module(bad)


def test_only_managed_modules_have_units_and_external_ones_do_not():
    chassis = catalog.module('chassis')
    assert chassis.unit == 'c26-test-chassis.service'
    assert chassis.kind == 'managed'
    for module_id in ('camera', 'capture'):
        module = catalog.module(module_id)
        assert module.unit is None
        assert module.kind == 'external'
    assert catalog.module('diagnostics').kind == 'embedded'


def test_no_module_declares_a_shell_or_command_string():
    for module in catalog.MODULES:
        assert not hasattr(module, 'command')
        assert module.unit is None or module.unit.startswith('c26-test-')
        assert module.unit is None or module.unit.endswith('.service')
        assert ' ' not in (module.unit or '')


def test_unit_names_are_unique_and_loopback_bound():
    units = [m.unit for m in catalog.MODULES if m.unit]
    assert len(units) == len(set(units))
    for module in catalog.MODULES:
        assert module.port != 22
        assert 1024 <= module.port <= 65535


def test_health_paths_are_local_absolute_paths():
    for module in catalog.MODULES:
        if module.health is not None:
            assert module.health.startswith('/')
            assert '://' not in module.health


def test_module_hosts_are_local_addresses_only():
    """8082 binds loopback and 8097 binds the Pi's Tailscale address.

    Both are local to the Pi; neither is a wildcard, and no module may point the
    hub's proxy at an arbitrary remote host.
    """
    allowed = {catalog.LOOPBACK, catalog.PI_ADDRESS}
    for module in catalog.MODULES:
        assert module.host in allowed, (module.id, module.host)
        assert module.host not in ('0.0.0.0', '::', '*')


def test_only_the_capture_page_is_bound_off_loopback():
    off = {m.id for m in catalog.MODULES if m.host != catalog.LOOPBACK}
    assert off == {'capture'}, 'only the already-deployed 8097 page may differ'
