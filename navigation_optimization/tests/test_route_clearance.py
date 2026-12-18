"""Opt-in route reserve; the original start rejection is never relaxed."""
import inspect
import math
from pathlib import Path

import numpy as np
import pytest

from navigation_optimization.coherent_benchmark import _planner_class
from navigation_optimization.planner_guidance import planned_delta, PlannerBlocked


def planner():
    cls = _planner_class(Path(__file__).parents[2] / 'c26_isaac/navigation/astar_planner.py')
    return cls(map_size=(10., 10.), resolution=.05)


def test_explicit_reserve_preserves_original_occupancy_and_shortcut_margin():
    assert 'extra_clearance_m' in inspect.signature(planned_delta).parameters
    base, reserved = planner(), planner()
    arguments = ([1.9, 2.], [3.3, 2.], [[2.6, 2., .1]], np.zeros(2), .5)
    kwargs = dict(require_valid_start=True, map_origin=[0., 0.], goal_region_radius=.2)
    planned_delta(base, *arguments, **kwargs)
    delta = planned_delta(reserved, *arguments, extra_clearance_m=.07, **kwargs)
    assert reserved.obstacle_radius == pytest.approx(base.obstacle_radius)
    assert np.linalg.norm(delta) <= .5 + 1e-6
    assert base.is_valid(*base.world_to_grid(2.6, 1.375))
    assert reserved.is_valid(*reserved.world_to_grid(2.6, 1.375))
    assert np.array_equal(base.grid, reserved.grid)
    from navigation_optimization.path_lookahead import segment_clear
    assert segment_clear([1.9,2.], np.array([1.9,2.])+delta, [(2.6,2.,math.sqrt(2)*.1)], base.obstacle_radius+.07)


@pytest.mark.parametrize('value', [True, -.01, .101, float('nan'), float('inf'), '0.07'])
def test_bad_reserve_rejected_before_map_mutation(value):
    p = planner()
    before = p.grid.copy()
    with pytest.raises(ValueError):
        planned_delta(p, [1.9, 2.], [3.3, 2.], [[2.6, 2., .1]], [0., 0.], .5,
                      extra_clearance_m=value, require_valid_start=True, map_origin=[0., 0.])
    assert np.array_equal(p.grid, before)


def test_reserve_does_not_snap_a_known_invalid_start_to_free_space():
    with pytest.raises(PlannerBlocked, match='invalid start'):
        planned_delta(planner(), [2.7415974148542444, 1.4008479141403327], [3.3, 2.],
                      [[2.6, 2., .1]], [0., 0.], .5, extra_clearance_m=.07,
                      require_valid_start=True, map_origin=[0., 0.])


def test_nonzero_reserve_requires_strict_start_validation():
    with pytest.raises(ValueError):
        planned_delta(planner(), [1.9, 2.], [3.3, 2.], [], [0., 0.], .5,
                      extra_clearance_m=.07)


def test_valid_original_start_in_reserve_connects_outward_without_snapping():
    p=planner();start=np.array([2.6,1.375])
    delta=planned_delta(p,start,[3.3,2.],[[2.6,2.,.1]],[0.,0.],.5,
        extra_clearance_m=.07,require_valid_start=True,map_origin=[0.,0.],goal_region_radius=.2)
    assert np.linalg.norm(delta)>0
    assert float(np.dot(start-[2.6,2.],delta))>=-1e-10
    assert np.linalg.norm(start+delta-[2.6,2.])>p.obstacle_radius+math.sqrt(2)*.1+.07
