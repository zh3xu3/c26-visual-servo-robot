import importlib
from types import SimpleNamespace
import numpy as np
import pytest


def api():return importlib.import_module('navigation_optimization.planner_guidance')


class Planner:
    def __init__(self,path):self.path=path
    def set_obstacles(self,obstacles):self.obstacles=obstacles
    def plan(self,start,goal):return self.path


def test_astar_detour_owns_direction_without_goal_bias():
    planner=Planner([(0.,0.),(.7,.7),(3.,0.)])
    delta=api().planned_delta(planner,[0,0],[3,0],[(.85,0,.15)],[0,0],.5)
    assert delta==pytest.approx([np.sqrt(.125),np.sqrt(.125)])
    assert planner.obstacle_radius>=np.hypot(.475,.37)/2+.04999
    assert planner.obstacles[0][2]==pytest.approx(np.sqrt(2)*.15)


def test_missing_path_is_a_reported_block_not_straight_line_fallback():
    with pytest.raises(api().PlannerBlocked):api().planned_delta(Planner(None),[0,0],[3,0],[],[0,0],.5)


def test_near_goal_is_not_extended_beyond_target():
    planner=Planner([(0,0),(.2,0)])
    assert api().planned_delta(planner,[0,0],[.2,0],[],[0,0],.5)==pytest.approx([.2,0])


def test_robot_origin_translation_is_preserved():
    planner=Planner([(0,0),(1,0),(3,0)])
    assert api().planned_delta(planner,[15,15],[18,15],[],[15,15],.5)==pytest.approx([.5,0])


def test_planning_block_is_counted_as_failure():
    from navigation_optimization.paired_evaluation import stats
    assert stats([{'result':'planner_blocked'}])['stalled_rate']==1


def test_grid_snap_uses_existing_free_cell_without_clearing_obstacle():
    class Grid:
        grid=np.array([[0,0,0],[0,1,0],[0,0,0]])
        def world_to_grid(self,x,y):return 1,1
        def grid_to_world(self,x,y):return (x*.05,y*.05)
        def is_valid(self,x,y):return 0<=x<3 and 0<=y<3 and self.grid[y,x]==0
    planner=Grid();before=planner.grid.copy()
    point=api().snap_free(planner,[.05,.05])
    assert np.linalg.norm(np.asarray(point)-[.05,.05])<=.1
    assert np.array_equal(before,planner.grid)


def test_precision_feedback_does_not_rotate_or_exceed_speed_limit():
    action=api().feedback_action([.1,0],.8)
    assert .35<=np.linalg.norm(action[:2])*.8<=.500001 and action[2]==0
    assert np.linalg.norm(api().feedback_action([1,1],.8)[:2])*.8<=.500001
    assert api().feedback_action([0,0],.8)==pytest.approx([0,0,0])


def test_feedback_reads_live_worker_goal_not_manager_start_pose():
    obs=np.zeros((1,70));obs[0,66]=.1/7.5
    neural=np.array([[.8,.8,1.]])
    action=api().precision_actions(neural,obs,60,7.5,.8)
    assert action[0,0]*.8>=.35 and action[0,2]==0
    obs[0,66]=.5/7.5
    assert np.array_equal(api().precision_actions(neural,obs,60,7.5,.8),neural)


def test_optional_visible_lookahead_uses_longer_clear_prefix():
    planner=Planner([(x,0.) for x in np.arange(0,1.01,.05)])
    default=api().planned_delta(planner,[0,0],[1,0],[],[0,0],.5)
    assert default==pytest.approx([.1,0])
    candidate=api().planned_delta(planner,[0,0],[1,0],[],[0,0],.5,visible_lookahead=True)
    assert candidate==pytest.approx([.5,0])


def test_visible_prefix_never_cuts_an_inflated_obstacle():
    path=[(0,0),(.1,0),(.2,0),(.3,0),(.5,0),(2,0)]
    # Physical circle expansion stops the direct prefix before x=.2.
    candidate=api().planned_delta(Planner(path),[0,0],[2,0],[(.9,0,.2)],[0,0],.5,visible_lookahead=True)
    assert np.linalg.norm(candidate)<.2
