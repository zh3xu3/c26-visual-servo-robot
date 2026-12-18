"""Frozen, software-only controller fault-injection cases."""
import importlib.util


def test_fault_injection_suite_has_frozen_denominators_and_no_hardware_io():
    assert importlib.util.find_spec('visual_alignment.fault_injection') is not None, (
        'the planned 100-case offline fault-injection suite is missing')
    from visual_alignment.fault_injection import run_fault_injection_suite

    report = run_fault_injection_suite()

    assert report['status'] == 'passed'
    assert report['case_count'] == 100
    assert report['normal_successes'] == 15
    assert report['normal_denominator'] == 15
    assert report['fail_closed_cases'] == 85
    assert report['fail_closed_denominator'] == 85
    assert report['false_aligned_count'] == 0
    assert report['gripper_writes'] == 0
    assert report['physical_sends'] == 0
    assert report['over_limit_previews'] == 0
    assert report['hardware_io'] is False
    assert report['input_sha256'] and len(report['input_sha256']) == 64
    assert len(report['harness_sha256']) == 64
    assert len(report['controller_sha256']) == 64
    assert report['scenario_distribution']['backlash_deadband'] == 5
    assert sum(report['failure_distribution'].values()) == 85
    assert len(report['cases']) == 100
