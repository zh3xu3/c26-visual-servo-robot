"""Stress service: two fixed durations, one job, cancel and timeout reclaim."""
import pytest

from c26_test_hub.stress import StressService, StressUnavailable
from c26_test_hub.tests.conftest import FakeClock


class Model:
    def __init__(self, clock=None, advance=0.01, fail_at=None):
        self.calls = 0
        self.clock = clock
        self.advance = advance
        self.fail_at = fail_at

    def __call__(self):
        self.calls += 1
        if self.clock:
            self.clock.advance(self.advance)
        if self.fail_at is not None and self.calls == self.fail_at:
            raise RuntimeError('onnx exploded')
        return 2.5


def service(clock, model, *, grace=5.0):
    return StressService(
        models={
            'detector320': {'ready': True, 'sha256': 'a' * 64, 'threads': 2,
                            'run': model},
            'arm_s2': {'ready': False, 'reason': 'missing_model'},
        },
        clock=clock, sleep=lambda seconds: None, timeout_grace_s=grace,
        memory_reader=lambda: 123.4,
        temperature_reader=lambda: 46.85,
        load_reader=lambda: (0.5, 0.4, 0.3),
    )


def test_only_the_two_fixed_durations_are_accepted(clock=None):
    clock = FakeClock()
    svc = service(clock, Model(clock))
    for bad in (0, 1, 29, 31, 299, 600, -30, '30', None):
        with pytest.raises(ValueError):
            svc.start('detector320', bad)
    assert svc.status()['job'] is None


def test_only_known_and_ready_models_can_be_stressed(clock=None):
    clock = FakeClock()
    svc = service(clock, Model(clock))
    with pytest.raises(ValueError):
        svc.start('nope', 30)
    with pytest.raises(StressUnavailable):
        svc.start('arm_s2', 30)
    assert svc.status()['job'] is None


def test_thirty_second_job_reports_percentiles_and_environment():
    clock = FakeClock()
    model = Model(clock)
    svc = service(clock, model)
    started = svc.start('detector320', 30)
    assert started['result'] == 'started'
    svc.wait(5)
    job = svc.status()['job']
    assert job['state'] == 'finished'
    assert job['duration_s'] == 30
    assert job['metrics']['count'] > 0
    metrics = job['metrics']
    assert metrics['p50_ms'] <= metrics['p95_ms'] <= metrics['p99_ms']
    assert metrics['throughput_per_s'] > 0
    assert metrics['errors'] == 0
    assert metrics['memory_mb'] == 123.4
    assert metrics['temperature_c'] == 46.85
    assert metrics['load_1m'] == 0.5
    assert metrics['model_sha256'] == 'a' * 64
    assert metrics['threads'] == 2


def test_one_job_at_a_time():
    clock = FakeClock()
    # A frozen clock keeps the first job running until it is cancelled, which
    # makes the "second start is refused" assertion deterministic.
    svc = service(clock, Model(clock, advance=0.0))
    svc.start('detector320', 30)
    second = svc.start('detector320', 30)
    assert second['result'] == 'busy'
    svc.cancel()
    svc.wait(5)
    assert svc.status()['job']['state'] == 'cancelled'


def test_cancel_stops_the_loop_and_frees_the_slot():
    clock = FakeClock()
    svc = service(clock, Model(clock, advance=0.0))
    svc.start('detector320', 300)
    assert svc.cancel()['result'] == 'cancel_requested'
    svc.wait(5)
    job = svc.status()['job']
    assert job['state'] == 'cancelled'
    again = svc.start('detector320', 30)
    assert again['result'] == 'started'
    svc.cancel()
    svc.wait(5)


def test_timeout_is_reclaimed_so_a_new_job_can_start():
    clock = FakeClock()
    # Every call jumps 40 s, so the 30 s + 5 s hard deadline is exceeded.
    svc = service(clock, Model(clock, advance=40.0))
    svc.start('detector320', 30)
    svc.wait(5)
    job = svc.status()['job']
    assert job['state'] == 'timeout'
    assert svc.status()['busy'] is False
    assert svc.start('detector320', 30)['result'] == 'started'
    svc.cancel()
    svc.wait(5)


def test_model_exception_is_counted_and_reported():
    clock = FakeClock()
    svc = service(clock, Model(clock, fail_at=3))
    svc.start('detector320', 30)
    svc.wait(5)
    metrics = svc.status()['job']['metrics']
    assert metrics['errors'] == 1
    assert 'onnx exploded' in metrics['last_error']


def test_status_lists_model_readiness_and_hashes():
    clock = FakeClock()
    svc = service(clock, Model(clock))
    status = svc.status()
    assert status['durations_s'] == [30, 300]
    assert status['models']['detector320']['ready'] is True
    assert status['models']['arm_s2']['reason'] == 'missing_model'
    assert status['motion_enabled'] is False
