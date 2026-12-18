"""Distinct case IDs are necessary evidence, never proof of independent physics."""
import pytest

from navigation_optimization.qualification import qualify


def report(prefix,count):
    return {'cases':[{'case_id':f'{prefix}:{i}','result':'arrived'} for i in range(count)]}


def rejected(full,near):
    result=qualify(full,near,True)
    assert result['simulation_candidate_accepted'] is False
    assert result['hardware_motion_allowed'] is False
    assert any('case' in reason or 'identity' in reason for reason in result['reasons'])


def test_repeated_same_case_does_not_fill_independent_count():
    rejected({'cases':[{'case_id':'only-one-full-case','result':'arrived'}]*128},report('near',64))


def test_single_duplicate_rejects_even_if_distinct_minimum_still_met():
    full=report('full',129);full['cases'][-1]['case_id']=full['cases'][0]['case_id']
    rejected(full,report('near',64))


def test_near_report_duplicate_also_rejects():
    near=report('near',64);near['cases'][-1]['case_id']=near['cases'][0]['case_id']
    rejected(report('full',128),near)


def test_overlapping_identity_across_suites_rejects():
    full=report('full',128);near=report('near',64)
    near['cases'][0]['case_id']=full['cases'][0]['case_id']
    rejected(full,near)


@pytest.mark.parametrize('identity',[None,'','   ',1,True,[],{}])
def test_invalid_case_identity_rejects_without_crash(identity):
    full=report('full',128);full['cases'][0]['case_id']=identity
    rejected(full,report('near',64))


def test_missing_identity_is_not_anonymous_independent_evidence():
    full=report('full',128);del full['cases'][0]['case_id']
    rejected(full,report('near',64))


def test_distinct_reports_keep_original_success_and_hardware_denial():
    result=qualify(report('full',128),report('near',64),True)
    assert result['simulation_candidate_accepted'] is True
    assert result['hardware_motion_allowed'] is False


def test_real_failure_denominator_and_original_rates_are_unchanged():
    full=report('full',128);full['cases'][0]['result']='timeout'
    result=qualify(full,report('near',64),True)
    assert result['simulation_candidate_accepted'] is True
    assert result['summaries']['full']['total']==128
    assert result['summaries']['full']['arrival_rate']==127/128
    assert result['summaries']['full']['timeout']==1
