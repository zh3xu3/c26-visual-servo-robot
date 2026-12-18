"""Service manager behaviour: fixed units, idempotent start, port conflicts."""
from types import SimpleNamespace

import pytest

from c26_test_hub import catalog
from c26_test_hub.services import ServiceManager

DEAD = 'c26-test-detector.service'


def manager(recorder, busy=(), health=True, clock=None, linger=''):
    return ServiceManager(
        recorder,
        port_probe=lambda module: module.port in set(busy),
        health_probe=lambda module: health,
        clock=clock or (lambda: 1000.0),
        sleep=lambda seconds: None,
        wait_s=0.05,
    )


def test_start_then_start_again_is_idempotent(recorder):
    services = manager(recorder)
    first = services.start('detector')
    assert first['result'] == 'started'
    second = services.start('detector')
    assert second['result'] == 'already_running'
    assert recorder.start_count == 1


def test_port_conflict_is_reported_and_start_is_not_called(recorder):
    services = manager(recorder, busy=(8098,))
    result = services.start('detector')
    assert result['result'] == 'conflict'
    assert result['detail'] == 'port_conflict'
    assert recorder.start_count == 0
    # The existing process must be left alone: no stop, no kill.
    assert not [c for c in recorder.calls if 'stop' in c or 'kill' in c]


def test_conflict_status_marks_the_port_as_foreign(recorder):
    services = manager(recorder, busy=(8098,))
    status = services.status('detector')
    assert status['state'] == 'conflict'
    assert status['port_in_use'] is True


def test_external_modules_are_never_started(recorder):
    services = manager(recorder, busy=(8092, 8097))
    for module_id in ('camera', 'capture'):
        status = services.status(module_id)
        assert status['state'] == 'external'
        assert services.start(module_id)['result'] == 'external'
    assert recorder.start_count == 0


def test_unknown_module_is_rejected_before_any_system_call(recorder):
    services = manager(recorder)
    for bad in ('nope', '../chassis', ''):
        with pytest.raises(ValueError):
            services.start(bad)
        with pytest.raises(ValueError):
            services.status(bad)
    assert recorder.calls == []


def test_process_that_died_after_being_started_is_a_fault(recorder):
    services = manager(recorder)
    services.start('detector')
    recorder.active.clear()                      # the unit crashed afterwards
    status = services.status('detector')
    assert status['state'] == 'fault'
    assert status['detail'] == 'process_exited'


def test_stop_is_idempotent_and_keeps_state_consistent(recorder):
    services = manager(recorder)
    services.start('detector')
    first = services.stop('detector')
    second = services.stop('detector')
    assert first['result'] == 'stopped'
    assert second['result'] == 'already_stopped'
    assert services.status('detector')['state'] == 'stopped'


def test_start_failure_is_reported_without_claiming_running(recorder):
    recorder.start_rc = 1
    services = manager(recorder)
    result = services.start('detector')
    assert result['result'] == 'error'
    assert result['detail'] == 'start_failed'
    assert result['state'] != 'running'


def test_crash_loop_after_start_is_reported_without_waiting_the_full_window(recorder):
    """A unit systemd already calls failed must not burn the readiness window."""
    services = manager(recorder)
    clock = []

    def start_but_die(*args, **kwargs):
        argv = list(args[0])
        recorder.calls.append(argv)
        verb = argv[2]
        if verb == 'start':
            recorder.start_count += 1
            return SimpleNamespace(returncode=0, stdout='', stderr='')
        if verb == 'is-active':
            return SimpleNamespace(returncode=3, stdout='inactive\n', stderr='')
        if verb == 'show':
            return SimpleNamespace(returncode=0, stdout='failed\n', stderr='')
        return SimpleNamespace(returncode=0, stdout='', stderr='')

    services._runner = start_but_die
    services.wait_s = 30.0
    result = services.start('detector')
    assert result['result'] == 'error'
    assert result['detail'] == 'process_exited'


def test_logs_use_the_fixed_unit_and_requested_line_count(recorder):
    services = manager(recorder)
    text = services.logs('detector', lines=50)
    assert text == 'log line\n'
    journal = [c for c in recorder.calls if 'journalctl' in c][-1]
    assert journal[0] == 'journalctl'
    assert '--user' in journal
    assert DEAD in journal
    assert '-n' in journal and '50' in journal


def test_logs_failure_is_reported_not_silently_empty(recorder):
    def failing(argv, timeout=None):
        recorder.calls.append(list(argv))
        from types import SimpleNamespace
        if argv[0] == 'journalctl':
            return SimpleNamespace(returncode=1, stdout='',
                                   stderr='No journal files were found.')
        return SimpleNamespace(returncode=0, stdout='log line\n', stderr='')

    services = manager(failing)
    with pytest.raises(RuntimeError) as excinfo:
        services.logs('detector', lines=10)
    assert 'No journal files' in str(excinfo.value)


def test_logs_line_count_is_bounded(recorder):
    services = manager(recorder)
    with pytest.raises(ValueError):
        services.logs('detector', lines=100000)
    with pytest.raises(ValueError):
        services.logs('detector', lines=0)


def test_units_are_taken_from_the_catalogue_only(recorder):
    services = manager(recorder)
    for module_id in catalog.MANAGED_IDS:
        services.start(module_id)
    started = [c[3] for c in recorder.calls if len(c) > 3 and c[2] == 'start']
    for unit in started:
        assert unit.startswith('c26-test-') and unit.endswith('.service')
