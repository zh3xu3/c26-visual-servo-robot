"""CPU planning fixtures; these are not navigation qualification evidence."""
import importlib
import subprocess
import sys
import numpy as np
import pytest
from navigation_optimization.planner_guidance import PlannerBlocked,planned_delta


class Grid:
    resolution=.05
    origin=(-.5,-.5)
    grid_width=40
    grid_height=20
    def __init__(self):self.calls=[];self.obstacle_radius=.2
    def world_to_grid(self,x,y):return int(np.floor((x+.5)/.05)),int(np.floor((y+.5)/.05))
    def grid_to_world(self,x,y):return (-.5+(x+.5)*.05,-.5+(y+.5)*.05)
    def is_valid(self,x,y):
        return 0<=x<40 and 0<=y<20 and self.grid_to_world(x,y)[0]<.79
    def set_obstacles(self,obstacles):self.obstacles=obstacles
    def plan(self,start,target):self.calls.append((start,target));return [tuple(start),tuple(target)]


def api():return importlib.import_module('navigation_optimization.goal_region').region_path


def test_occupied_goal_can_use_existing_acceptance_region_without_clearing_map():
    planner=Grid()
    path=api()(planner,[0,0],[1,0],.25,lambda a,b:True)
    assert np.linalg.norm(np.asarray(path[-1])-[1,0])<.25
    assert planner.is_valid(*planner.world_to_grid(*path[-1]))
    assert not planner.is_valid(*planner.world_to_grid(1,0))
    assert np.asarray(path[-1])[0]==pytest.approx(.775)


def test_no_free_goal_region_is_reported_as_block_not_success():
    planner=Grid();planner.is_valid=lambda x,y:False
    with pytest.raises(PlannerBlocked):api()(planner,[0,0],[1,0],.25,lambda a,b:True)


def test_endpoint_free_but_continuous_path_blocked_is_rejected():
    with pytest.raises(PlannerBlocked):api()(Grid(),[0,0],[1,0],.25,lambda a,b:False)


def test_unreachable_candidate_is_rejected():
    planner=Grid();planner.plan=lambda a,b:None
    with pytest.raises(PlannerBlocked):api()(planner,[0,0],[1,0],.25,lambda a,b:True)


@pytest.mark.parametrize('radius',[0.,-.01,.251,float('nan'),float('inf'),10**1000])
def test_invalid_or_expanded_acceptance_region_is_rejected(radius):
    with pytest.raises(ValueError):api()(Grid(),[0,0],[1,0],radius,lambda a,b:True)


@pytest.mark.parametrize('position,goal',[([float('nan'),0],[1,0]),([0,0],[float('inf'),0])])
def test_nonfinite_geometry_rejected(position,goal):
    with pytest.raises(ValueError):api()(Grid(),position,goal,.25,lambda a,b:True)


def test_default_point_goal_policy_is_preserved_and_region_is_explicit():
    with pytest.raises(PlannerBlocked):planned_delta(Grid(),[0,0],[1,0],[],[0,0],.5)
    result=planned_delta(Grid(),[0,0],[1,0],[],[0,0],.5,goal_region_radius=.25)
    assert np.isfinite(result).all() and np.linalg.norm(result)<=.500001


def test_near_region_endpoint_does_not_command_occupied_goal_center():
    result=planned_delta(Grid(),[.74,0],[1,0],[],[0,0],.5,goal_region_radius=.25)
    assert np.linalg.norm(result)<.08 and result[0]==pytest.approx(.035)


def test_planner_contract_is_world_coordinates_in_and_world_waypoints_out():
    class WorldGrid(Grid):
        def plan(self,start,target):
            assert max(abs(v) for v in (*start,*target))<2, 'world positions required'
            return [tuple(start),tuple(target)]
    path=api()(WorldGrid(),[0,0],[1,0],.25,lambda a,b:True)
    assert np.linalg.norm(np.asarray(path[-1])-[1,0])<.25
    assert path[0]==pytest.approx([0,0])


def test_wrong_path_endpoint_outside_goal_region_is_never_accepted():
    planner=Grid();planner.plan=lambda a,b:[(0,0),(-.4,0)]
    with pytest.raises(PlannerBlocked):api()(planner,[0,0],[1,0],.25,lambda a,b:True)


def test_clipped_grid_conversion_never_accepts_a_goal_outside_map():
    class ClippedGrid(Grid):
        def world_to_grid(self,x,y):
            gx,gy=super().world_to_grid(x,y)
            return min(39,max(0,gx)),min(19,max(0,gy))
        def is_valid(self,x,y):return 0<=x<40 and 0<=y<20
    with pytest.raises(PlannerBlocked):api()(ClippedGrid(),[0,0],[1.51,0],.25,lambda a,b:True)


def test_default_final_goal_delta_keeps_original_goal_not_discretized_endpoint():
    class PointPlanner:
        def set_obstacles(self,obs):pass
        def plan(self,start,goal):return [(0.,0.),(.03,0.)]
    assert planned_delta(PointPlanner(),[0,0],[.02,0],[],[0,0],.5)==pytest.approx([.02,0])


def test_unreachable_free_point_tries_region_only_with_explicit_option():
    class DisconnectedPoint(Grid):
        def is_valid(self,x,y):return 0<=x<40 and 0<=y<20
        def plan(self,start,target):
            if np.allclose(target,[1.,0.]):return None
            return [tuple(start),tuple(target)]
    with pytest.raises(PlannerBlocked):planned_delta(DisconnectedPoint(),[0,0],[1,0],[],[0,0],.5)
    delta=planned_delta(DisconnectedPoint(),[0,0],[1,0],[],[0,0],.5,goal_region_radius=.25)
    assert np.isfinite(delta).all() and np.linalg.norm(delta)<=.500001


@pytest.mark.parametrize('module',['navigation_optimization.paired_evaluation','navigation_optimization.sensor_stress'])
def test_native_cli_exposes_explicit_region_option_without_starting_gpu(module):
    result=subprocess.run([sys.executable,'-B','-m',module,'--help'],text=True,capture_output=True,check=True)
    assert '--goal-region-radius' in result.stdout
