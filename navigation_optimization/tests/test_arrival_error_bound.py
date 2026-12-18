"""Arrival requires a declared absolute XY error bound to fit the original radius."""
import numpy as np
import pytest

from navigation_optimization.controller import PreviewController
from navigation_optimization.tests.test_controller import sample


def result(distance, bound):
    calls=[]
    c=PreviewController(lambda obs:calls.append(obs.copy()) or np.zeros(3))
    s=sample();s['goal']=[distance,0.];s['position_error_bound_m']=bound
    return c.step(s,10.1),calls


def test_nominal_arrival_with_overlapping_error_disc_stops_without_policy():
    r,calls=result(.24,.04)
    assert r['state']=='stopped' and 'uncertain' in r['reason']
    assert r['candidate_twist']==r['actuator_twist']==[0.,0.,0.]
    assert r['motion_enabled'] is False and not calls


def test_declared_disc_strictly_inside_global_goal_allows_arrival():
    r,calls=result(.20,.04)
    assert r['state']=='arrived' and not calls
    assert r['actuator_twist']==[0.,0.,0.] and r['motion_enabled'] is False


def test_error_disc_touching_original_radius_is_not_arrived():
    r,calls=result(.20,.05)
    assert r['state']=='stopped' and 'uncertain' in r['reason'] and not calls


@pytest.mark.parametrize('bound',[-.01,float('nan'),float('inf'),None,True,False,'0.04',[],[.04],{},10**400])
def test_invalid_declared_bound_clears_previous_preview(bound):
    c=PreviewController(lambda obs:np.ones(3)); assert c.step(sample(),10.1)['state']=='preview'
    s=sample();s['goal']=[.1,0.];s['position_error_bound_m']=bound
    r=c.step(s,10.2)
    assert r['state']=='stopped' and r['candidate_twist']==[0.,0.,0.]
    assert r['actuator_twist']==[0.,0.,0.] and r['motion_enabled'] is False


def test_large_finite_conservative_bound_never_claims_arrival():
    r,calls=result(.1,1e308)
    assert r['state']=='stopped' and 'uncertain' in r['reason'] and not calls


def test_declared_bound_uses_global_distance_not_local_subgoal():
    r,calls=result(2.,.04)
    assert r['state']=='preview' and len(calls)==1
    assert np.allclose(calls[0][66:68],[.5,0.])


def test_legacy_missing_bound_remains_nominal_only():
    s=sample();s['goal']=[.24,0.]
    assert PreviewController(lambda obs:np.zeros(3)).step(s,10.1)['state']=='arrived'


def test_declared_zero_bound_does_not_round_an_interior_distance_outside():
    r,calls=result(.249999999,0.)
    assert r['state']=='arrived' and not calls


def test_bound_crossing_radius_is_not_hidden_by_float32_observation():
    r,calls=result(.249999999,2e-9)
    assert r['state']=='stopped' and 'uncertain' in r['reason'] and not calls


def test_declared_zero_at_threshold_keeps_strict_arrival_rule():
    r,calls=result(.25,0.)
    assert r['state']=='preview' and len(calls)==1
