"""Strict recovery-planning regressions for real and adapted A* maps."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from navigation_optimization.goal_region import region_path
from navigation_optimization.planner_guidance import PlannerBlocked, planned_delta


class Grid:
    resolution = .05
    origin = (-.5, -.5)
    grid_width = 40
    grid_height = 20

    def __init__(self):
        self.grid = np.zeros((self.grid_height, self.grid_width), dtype=np.uint8)

    def world_to_grid(self, x, y):
        return int(np.floor((x + .5) / .05)), int(np.floor((y + .5) / .05))

    def grid_to_world(self, x, y):
        return -.5 + (x + .5) * .05, -.5 + (y + .5) * .05

    def is_valid(self, x, y):
        return 0 <= x < self.grid_width and 0 <= y < self.grid_height and self.grid[y, x] == 0

    def set_obstacles(self, obstacles):
        self.obstacles = obstacles

    def plan(self, start, goal):
        return [tuple(start), tuple(goal)]


def actual_astar():
    path = Path(__file__).parents[2] / "c26_isaac" / "navigation" / "astar_planner.py"
    spec = importlib.util.spec_from_file_location("recovery_actual_astar", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.AStarPlanner(map_size=(2, 2), resolution=.05)


def test_actual_astar_origin_zero_region_fallback_reaches_free_cell_near_occupied_goal():
    planner = actual_astar()
    planner.obstacle_radius = .05
    planner.set_obstacles([(.9, .5, .05)])
    assert not hasattr(planner, "origin")
    path = region_path(planner, (.2, .5), (.9, .5), .25,
                       lambda a, b: True, map_origin=(0., 0.))
    assert np.linalg.norm(np.asarray(path[-1]) - [.9, .5]) < .25
    assert planner.is_valid(*planner.world_to_grid(*path[-1]))


def test_region_path_keeps_origin_requirement_when_not_explicit():
    with pytest.raises(ValueError, match="origin"):
        region_path(actual_astar(), (.2, .5), (.9, .5), .25, lambda a, b: True)


def test_strict_mode_rejects_start_inside_inflation_even_when_grid_cell_is_free():
    planner = Grid()
    with pytest.raises(PlannerBlocked, match="invalid start"):
        planned_delta(planner, [.05, 0], [1, 0], [(0, 0, .01)], [0, 0], .5,
                      require_valid_start=True)


@pytest.mark.parametrize("position,goal", [([-.51, 0], [.5, 0]), ([0, 0], [1.51, 0])])
def test_strict_mode_rejects_out_of_map_start_or_goal_without_clipping(position, goal):
    with pytest.raises(PlannerBlocked):
        planned_delta(Grid(), position, goal, [], [0, 0], .5, require_valid_start=True)


def test_strict_mode_checks_real_start_cell_before_any_snap():
    planner = Grid()
    planner.grid[10, 10] = 1
    with pytest.raises(PlannerBlocked, match="invalid start"):
        planned_delta(planner, [.025, .025], [.8, .025], [], [0, 0], .5,
                      require_valid_start=True)


def test_strict_mode_requires_explicit_origin_for_originless_planner():
    with pytest.raises(PlannerBlocked, match="invalid start"):
        planned_delta(actual_astar(), [.2, .5], [.8, .5], [], [0, 0], .5,
                      require_valid_start=True)


@pytest.mark.parametrize("origin", [(True, 0), (0, False), (float("nan"), 0), (10**1000, 0), (0,)])
def test_invalid_explicit_map_origins_are_rejected(origin):
    with pytest.raises(ValueError, match="origin"):
        region_path(Grid(), [0, 0], [.5, 0], .2, lambda a, b: True, map_origin=origin)


@pytest.mark.parametrize("flag", [1, "yes", None, np.bool_(True)])
def test_strict_flag_requires_exact_bool(flag):
    with pytest.raises(ValueError, match="require_valid_start"):
        planned_delta(Grid(), [0, 0], [.5, 0], [], [0, 0], .5, require_valid_start=flag)


def test_strict_region_rejects_unreachable_and_fully_blocked_region():
    planner = Grid()
    planner.plan = lambda start, goal: None
    with pytest.raises(PlannerBlocked, match="goal region"):
        planned_delta(planner, [0, 0], [.5, 0], [], [0, 0], .5,
                      goal_region_radius=.2, require_valid_start=True)
    planner = Grid()
    planner.is_valid = lambda x, y: (0 <= x < planner.grid_width and 0 <= y < planner.grid_height
                                     and not (15 <= x <= 25 and 5 <= y <= 15))
    with pytest.raises(PlannerBlocked, match="goal region"):
        planned_delta(planner, [0, 0], [.5, 0], [], [0, 0], .5,
                      goal_region_radius=.2, require_valid_start=True)


def test_strict_mode_rejects_smoothed_path_crossing_inflated_circle():
    class Smoothed(Grid):
        def plan(self, start, goal):
            return [tuple(start), (.5, .5), tuple(goal)]

    with pytest.raises(PlannerBlocked, match="goal point"):
        planned_delta(Smoothed(), [0, 0], [1, 0], [(.5, .2, .01)], [0, 0], .5,
                      require_valid_start=True)


def test_default_mode_retains_point_goal_delta_and_inflation():
    planner = Grid()
    delta = planned_delta(planner, [0, 0], [.02, 0], [], [0, 0], .5)
    assert delta == pytest.approx([.02, 0])
    assert planner.obstacle_radius == pytest.approx(np.hypot(.475, .37) / 2 + .15)


def test_truncated_point_path_cannot_command_unchecked_original_goal():
    planner=Grid();planner.plan=lambda start,target:[tuple(start)]
    with pytest.raises(PlannerBlocked,match='goal point'):
        planned_delta(planner,[0,0],[1,0],[(.5,0,.01)],[0,0],.5,require_valid_start=True)


def test_short_safe_waypoint_is_not_skipped_to_unsafe_shortcut():
    from navigation_optimization.path_lookahead import segment_clear
    planner=Grid();planner.plan=lambda start,target:[(0,0),(.05,.05),(.1,0)]
    delta=planned_delta(planner,[0,0],[.1,0],[(.05,-.463,.01)],[0,0],.5,require_valid_start=True)
    assert segment_clear([0,0],delta,[(.05,-.463,np.sqrt(2)*.01)],planner.obstacle_radius)
    assert np.linalg.norm(delta)>0


def test_grid_sampling_cannot_miss_short_occupied_corner_crossing():
    from navigation_optimization.planner_guidance import _strict_grid,_strict_path_clear
    from navigation_optimization.tests.test_recovery_benchmark import actual_planner
    # Frozen real layout5 segment: it crosses an occupied cell for only millimetres.
    p=actual_planner()
    p.obstacle_radius=np.hypot(.475,.37)/2+.15
    circles=[(2.5727853747067138,1.900381684237258,np.sqrt(2)*.08)];p.set_obstacles(circles)
    start=np.array([2.197222460578656,1.4536305008203687]);end=[2.4750000131833314,1.1750000057489576]
    assert not _strict_path_clear(p,[end],start,circles,p.obstacle_radius,_strict_grid(p,np.zeros(2)))

