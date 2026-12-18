import importlib


def api():return importlib.import_module('navigation_optimization.qualification')


def report(count,unstable=0,collision=0):
    results=(['arrived']*(count-unstable-collision)+['unstable']*unstable+['collision']*collision)
    prefix='full' if count==128 else 'near'
    return {'cases':[{'case_id':f'{prefix}:{i}','result':result} for i,result in enumerate(results)]}


def test_tilt_failure_rate_rejects_simulation_candidate():
    result=api().qualify(report(128,unstable=3),report(64),native_contract_verified=True)
    assert result['simulation_candidate_accepted'] is False
    assert result['hardware_motion_allowed'] is False


def test_sparse_clear_scenes_do_not_override_failed_near_obstacle_suite():
    result=api().qualify(report(128),report(64,collision=10),native_contract_verified=True)
    assert result['simulation_candidate_accepted'] is False


def test_missing_native_evidence_rejects_even_perfect_report():
    assert api().qualify(report(128),report(64),native_contract_verified=False)['simulation_candidate_accepted'] is False


def test_good_simulation_report_still_does_not_authorize_hardware():
    result=api().qualify(report(128),report(64),native_contract_verified=True)
    assert result['simulation_candidate_accepted'] is True
    assert result['hardware_motion_allowed'] is False
