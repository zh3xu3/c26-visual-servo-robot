"""Actual AStar scenario coverage with frozen geometry; not physical qualification."""
import math
import numpy as np
import pytest
from navigation_optimization.planner_guidance import planned_delta,PlannerBlocked
from navigation_optimization.path_lookahead import segment_clear
from navigation_optimization.tests.test_recovery_benchmark import actual_planner


def test_legal_start_can_plan_to_region_when_exact_goal_is_too_deep_for_snap():
    planner=actual_planner();obstacles=[(2.4,2.,.08)]
    # Goal centre is blocked by >.1m, but a free grid centre exists inside .19m.
    with pytest.raises(PlannerBlocked):
        planned_delta(planner,[1.,2.],[2.,2.],obstacles,[0,0],.5,map_origin=[0,0],require_valid_start=True)
    delta=planned_delta(planner,[1.,2.],[2.,2.],obstacles,[0,0],.5,
        goal_region_radius=.19,map_origin=[0,0],require_valid_start=True)
    assert 0<np.linalg.norm(delta)<=.500001
    assert segment_clear([1.,2.],np.array([1.,2.])+delta,[(2.4,2.,math.sqrt(2)*.08)],planner.obstacle_radius)


def test_fully_occupied_region_is_rejected_from_legal_start():
    with pytest.raises(PlannerBlocked,match='goal region'):
        planned_delta(actual_planner(),[1.,2.],[2.,2.],[(2.,2.,.08)],[0,0],.5,
            goal_region_radius=.19,map_origin=[0,0],require_valid_start=True)


def test_narrow_gap_never_produces_direct_segment_through_inflation():
    obstacles=[(2.,1.6,.1),(2.,2.4,.1)];planner=actual_planner()
    try:
        delta=planned_delta(planner,[1.,2.],[3.,2.],obstacles,[0,0],.5,
            goal_region_radius=.19,map_origin=[0,0],require_valid_start=True)
    except PlannerBlocked:
        return  # Conservative rejection is permitted; forcing this gap is not.
    assert segment_clear([1.,2.],np.array([1.,2.])+delta,
        [(x,y,math.sqrt(2)*r) for x,y,r in obstacles],planner.obstacle_radius)


def test_clipped_goal_outside_map_never_becomes_reachable_region():
    with pytest.raises(PlannerBlocked):
        planned_delta(actual_planner(),[9.,2.],[10.01,2.],[],[0,0],.5,
            goal_region_radius=.19,map_origin=[0,0],require_valid_start=True)
