"""Regression for rejected smoothed paths: search safe edges instead of weakening checks."""
import math
import numpy as np
import pytest
from navigation_optimization.coherent_benchmark import make_layouts
from navigation_optimization.path_lookahead import segment_clear
from navigation_optimization.planner_guidance import planned_delta,PlannerBlocked
from navigation_optimization.tests.test_recovery_benchmark import actual_planner


@pytest.mark.parametrize('layout_id',[5,7])
def test_legal_original_layout_gets_continuously_clear_route(layout_id):
    case=make_layouts(20261043,layout_id,1)[0];p=actual_planner()
    delta=planned_delta(p,case['start'][:2],case['goal'],case['obstacles'],[0,0],.5,
        goal_region_radius=.24,map_origin=[0,0],require_valid_start=True)
    assert 0<np.linalg.norm(delta)<=.500001
    assert segment_clear(case['start'][:2],np.array(case['start'][:2])+delta,
        [(x,y,math.sqrt(2)*r) for x,y,r in case['obstacles']],p.obstacle_radius)


def test_checked_search_validates_anchors_edges_and_smoothed_result():
    p=actual_planner();p.obstacle_radius=.45105;circles=[(2.,2.,.11314)];p.set_obstacles(circles)
    start=[1.,2.];goal=[3.,2.]
    clear=lambda a,b:segment_clear(a,b,circles,p.obstacle_radius)
    path=p.plan_checked(start,goal,clear)
    assert path and np.allclose(path[0],start) and np.allclose(path[-1],goal)
    assert all(clear(a,b) for a,b in zip(path,path[1:]))


def test_checked_search_cannot_cross_a_validator_barrier():
    p=actual_planner();p.set_obstacles([])
    clear=lambda a,b: bool(a[0]<2. and b[0]<2.)
    assert p.plan_checked([1.,2.],[3.,2.],clear) is None


@pytest.mark.parametrize('start,goal',[([-1.,2.],[3.,2.]),([1.,2.],[10.1,2.])])
def test_checked_search_rejects_outside_map_before_clipping(start,goal):
    p=actual_planner();p.set_obstacles([])
    assert p.plan_checked(start,goal,lambda a,b:True) is None


def test_checked_search_guard_exception_fails_closed():
    p=actual_planner();p.set_obstacles([])
    def fail(a,b):raise RuntimeError('map unavailable')
    assert p.plan_checked([1.,2.],[3.,2.],fail) is None


def test_once_only_smoothing_validation_exception_cannot_recover_raw_path():
    p=actual_planner();p.set_obstacles([]);state={'smooth':False,'raised':False}
    smooth=p._smooth_path
    def smoothing(path):state['smooth']=True;return smooth(path)
    p._smooth_path=smoothing
    def clear(a,b):
        if state['smooth'] and not state['raised']:
            state['raised']=True;raise RuntimeError('map unavailable')
        return True
    assert p.plan_checked([1.,2.],[3.,2.],clear) is None
    assert state['raised']


def test_validation_exception_does_not_retry_goal_region():
    p=actual_planner();state={'smooth':False,'raised':False,'calls':0}
    smooth=p._smooth_path;valid=p.is_valid;checked=p.plan_checked
    def smoothing(path):state['smooth']=True;return smooth(path)
    def is_valid(x,y):
        if state['smooth'] and not state['raised']:
            state['raised']=True;raise RuntimeError('map unavailable')
        return valid(x,y)
    def plan(a,b,clear):state['calls']+=1;return checked(a,b,clear)
    p._smooth_path=smoothing;p.is_valid=is_valid;p.plan_checked=plan
    with pytest.raises(PlannerBlocked,match='validation'):
        planned_delta(p,[1.,2.],[3.,2.],[],[0,0],.5,
            goal_region_radius=.24,map_origin=[0,0],require_valid_start=True)
    assert state['raised'] and state['calls']==1


def test_candidate_enumeration_query_exception_never_recovers():
    import inspect
    p=actual_planner();valid=p.is_valid;state={'raised':False}
    def query(x,y):
        if not state['raised'] and any(f.function=='region_path' for f in inspect.stack()):
            state['raised']=True;raise ValueError('map unavailable')
        return valid(x,y)
    p.is_valid=query
    with pytest.raises(PlannerBlocked,match='validation'):
        planned_delta(p,[1.,2.],[3.,2.],[(3.5,2.,.08)],[0,0],.5,
            goal_region_radius=.24,map_origin=[0,0],require_valid_start=True)
    assert state['raised']


def test_checked_route_prefers_clearance_without_changing_occupancy():
    p=actual_planner();p.obstacle_radius=.45105;circles=[(2.,2.,.11314)];p.set_obstacles(circles)
    before=p.grid.copy();clear=lambda a,b:segment_clear(a,b,circles,p.obstacle_radius)
    path=p.plan_checked([1.,2.],[3.,2.],clear)
    assert path and np.array_equal(before,p.grid)
    assert min(np.linalg.norm(np.asarray(point)-[2.,2.])-.11314-p.obstacle_radius for point in path)>=.04
