"""Candidate integration checks; fixture diagnostics are not physical qualification."""
import json
import numpy as np
import pytest
from navigation_optimization import coherent_benchmark as bench
from navigation_optimization.controller import PreviewController
from navigation_optimization.planner_guidance import PlannerBlocked
from navigation_optimization.tests.test_coherent_execution import package,fixture_worker


def actual_planner():
    from pathlib import Path
    return bench._planner_class(Path(__file__).resolve().parents[2]/'c26_isaac/navigation/astar_planner.py')(
        map_size=(10.,10.),resolution=.05)


def test_candidate_approaches_instead_of_nominal_uncertain_arrival():
    planner=actual_planner()
    result=bench.coherent_sample([2.,2.,0.],[.03,0.],0.,[0.,0.,0.],[2.26,2.],[5.]*360,
        1.,planner,policy=lambda obs:np.zeros(3),recovery_policy='bounded_approach')
    assert result['controller']['state']=='preview'
    assert result['controller']['phase']=='bounded_approach'
    assert 0<np.linalg.norm(result['controller']['candidate_twist'][:2])<=.030001
    assert result['controller']['actuator_twist']==[0,0,0]


def test_candidate_rejects_original_forbidden_start():
    layout=bench.make_layouts(20261043,1,1)[0]
    with pytest.raises(PlannerBlocked,match='invalid start'):
        bench.coherent_sample(layout['start'],[0.,0.],0.,[0.,0.,0.],layout['goal'],[5.]*360,
            0.,actual_planner(),obstacles=layout['obstacles'],recovery_policy='bounded_approach')


def test_swept_guard_accounts_for_error_bound_and_grid_occupancy():
    p=actual_planner();p.obstacle_radius=.45105;p.set_obstacles([])
    guard=bench._make_approach_guard(p,[])
    sample={'pose':[2.,2.,0.],'world_velocity':[0.,0.,0.]}
    assert guard(sample,[2.1,2.],.04) is True
    gx,gy=p.world_to_grid(2.075,2.025);p.grid[gy,gx]=1
    assert guard(sample,[2.1,2.],.04) is False


def test_swept_guard_rejects_inflated_circle_and_map_boundary():
    p=actual_planner();p.obstacle_radius=.45105;p.set_obstacles([])
    guard=bench._make_approach_guard(p,[(2.5,2.,.08)])
    assert guard({'pose':[2.,2.,0.],'world_velocity':[0.,0.,0.]},[2.1,2.],.04) is False
    assert bench._make_approach_guard(p,[])({'pose':[.02,.02,0.],'world_velocity':[0.,0.,0.]},[.1,.02],.04) is False


def test_candidate_report_freezes_mode_and_every_terminal(tmp_path,monkeypatch):
    root=package(tmp_path);fixture_worker(monkeypatch)
    monkeypatch.setattr(bench,'make_layouts',lambda *args:[{'layout_id':'legal-close','start':[2.,2.,0.],
        'goal':[2.26,2.],'obstacles':[]}])
    out=tmp_path/'candidate.json'
    result=bench.run(root,out,17,1,50,recovery_policy='bounded_approach')
    freeze=json.loads(out.with_suffix('.freeze.json').read_text())
    assert freeze['recovery_policy']=='bounded_approach'
    assert 'goal_region' in result['source_sha256'] and 'path_lookahead' in result['source_sha256']
    trace=[json.loads(line) for line in out.with_suffix('.trace.jsonl').read_text().splitlines()]
    assert sum(row['terminal'] for row in trace)==6
    assert any(row.get('controller_phase')=='bounded_approach' for row in trace)
    assert all(row['actuator_twist']==[0,0,0] for row in trace)
    assert not any(row['terminal_reason']=='pipeline_error' for row in result['results'])


def test_unknown_recovery_mode_rejected_before_package_load(tmp_path):
    with pytest.raises(ValueError,match='policy'):
        bench.run(tmp_path,tmp_path/'none.json',17,1,50,recovery_policy='guess')
