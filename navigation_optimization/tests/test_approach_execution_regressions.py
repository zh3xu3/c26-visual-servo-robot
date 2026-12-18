"""Concrete execution boundary regressions for the opt-in candidate."""
import math
import numpy as np
import pytest
from navigation_optimization.controller import PreviewController
from navigation_optimization.tests.test_bounded_approach import sample
from navigation_optimization.tests.test_recovery_benchmark import actual_planner
from navigation_optimization.coherent_benchmark import _make_approach_guard


def test_short_region_waypoint_can_continue_bounded_approach():
    s=sample();s['goal']=[.24,0.];s['subgoal']=[.03,0.]
    c=PreviewController(lambda obs:np.zeros(3),arrival_policy='bounded_approach',approach_guard=lambda *_:True)
    result=c.step(s,10.)
    assert result['state']=='preview' and result['phase']=='bounded_approach'


def test_active_approach_never_falls_back_to_fast_policy_after_pose_drift():
    s=sample();s['goal']=[.24,0.]
    c=PreviewController(lambda obs:np.ones(3),arrival_policy='bounded_approach',approach_guard=lambda *_:True)
    assert c.step(s,10.)['phase']=='bounded_approach'
    s=sample(10.1);s['goal']=[.26,0.]
    result=c.step(s,10.1)
    assert result['state']=='preview' and result['phase']=='bounded_approach'
    assert np.linalg.norm(result['candidate_twist'][:2])<=.030001


def test_swept_endpoint_covers_current_measured_velocity():
    s=sample();s['goal']=[.24,0.];s['world_velocity']=[.15,0.,0.];s['pose']=[0.,0.,0.]
    seen=[]
    c=PreviewController(lambda obs:np.zeros(3),arrival_policy='bounded_approach',
                        approach_guard=lambda sample,end,bound:seen.append(end.copy()) or True)
    c.step(s,10.)
    assert np.linalg.norm(seen[0])>=.149999


def test_approach_speed_obeys_smaller_explicit_controller_cap():
    s=sample();s['goal']=[.24,0.]
    c=PreviewController(lambda obs:np.ones(3),max_linear=.01,arrival_policy='bounded_approach',approach_guard=lambda *_:True)
    result=c.step(s,10.)
    assert np.linalg.norm(result['candidate_twist'][:2])<=.010001


def test_swept_guard_uses_same_inflation_once():
    p=actual_planner();p.obstacle_radius=math.hypot(.475,.37)/2+.15
    obstacle=(2.,2.65,.08);p.set_obstacles([(obstacle[0],obstacle[1],math.sqrt(2)*obstacle[2])])
    assert _make_approach_guard(p,[obstacle])({'pose':[2.,2.,0.],'world_velocity':[0.,0.,0.]},[2.1,2.],.04) is True


def test_swept_guard_rejects_boolean_bound():
    p=actual_planner();p.set_obstacles([])
    assert _make_approach_guard(p,[])({'pose':[2.,2.,0.],'world_velocity':[0.,0.,0.]},[2.1,2.],False) is False


def test_tiny_bound_change_never_crosses_strict_arrival_boundary():
    s=sample();s['pose']=[0.,0.,0.];s['goal']=[.24,0.]
    c=PreviewController(lambda obs:np.zeros(3),arrival_policy='bounded_approach',approach_guard=lambda *_:True)
    assert c.step(s,10.)['state']=='preview'
    s=sample(10.1);s['goal']=[.24,0.];s['position_error_bound_m']=.0500000005
    s['pose']=[.24-(.25-s['position_error_bound_m']),0.,0.]
    assert c.step(s,10.1)['state']=='stopped'


def test_first_fault_latches_without_prior_preview():
    c=PreviewController(lambda obs:np.zeros(3),arrival_policy='bounded_approach',approach_guard=lambda *_:True)
    s=sample();s['map_stamp']=9.
    assert c.step(s,10.)['state']=='stopped'
    assert c.step(sample(10.1),10.1)['state']=='stopped'


def test_replacement_at_exact_expiry_does_not_resurrect_preview():
    c=PreviewController(lambda obs:np.zeros(3),arrival_policy='bounded_approach',approach_guard=lambda *_:True)
    assert c.step(sample(),10.)['state']=='preview'
    assert c.step(sample(10.5),10.5)['state']=='stopped'


def test_evidence_at_exact_max_age_is_expired_for_candidate():
    c=PreviewController(lambda obs:np.zeros(3),arrival_policy='bounded_approach',approach_guard=lambda *_:True)
    assert c.step(sample(),10.5)['state']=='stopped'


def test_explicit_route_projection_consumes_short_waypoint_outside_arrival_band():
    s=sample();s['pose']=[0.,0.,0.];s['goal']=[1.,0.];s['subgoal']=[.03,0.]
    c=PreviewController(lambda obs:[0.,1.,1.],arrival_policy='bounded_approach',
        approach_guard=lambda *_:True,project_route=True)
    result=c.step(s,10.)
    assert result['state']=='preview' and result['phase']=='route_projection'
    assert result['candidate_twist']==pytest.approx([.1,0.,0.])


def test_route_projection_never_steps_past_close_waypoint():
    s=sample();s['pose']=[0.,0.,0.];s['goal']=[1.,0.];s['subgoal']=[.001,0.]
    c=PreviewController(lambda obs:[1.,1.,1.],arrival_policy='bounded_approach',
        approach_guard=lambda *_:True,project_route=True)
    result=c.step(s,10.)
    assert result['candidate_twist']==pytest.approx([.02,0.,0.])


def test_projected_command_expires_before_it_can_overshoot_waypoint():
    s=sample();s['pose']=[0.,0.,0.];s['goal']=[1.,0.];s['subgoal']=[.001,0.]
    c=PreviewController(lambda obs:[1.,1.,1.],arrival_policy='bounded_approach',
        approach_guard=lambda *_:True,project_route=True)
    result=c.step(s,10.)
    assert result['valid_until']<=10.05
    assert c.tick(10.1)['state']=='stopped'


def test_fresh_next_cycle_is_distinct_from_expired_old_command():
    c=PreviewController(lambda obs:[1.,1.,1.],arrival_policy='bounded_approach',
        approach_guard=lambda *_:True,project_route=True)
    s=sample();s['goal']=[1.,0.]
    assert c.step(s,10.)['state']=='preview'
    s=sample(10.05);s['goal']=[1.,0.]
    result=c.step(s,10.05)
    assert result['state']=='preview'
    assert result['sensor_valid_until']==pytest.approx(10.55)
