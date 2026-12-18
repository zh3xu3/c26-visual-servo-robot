import importlib
import numpy as np
import pytest


def api():return importlib.import_module('navigation_optimization.clearance_guard')


def test_closing_velocity_is_limited_but_tangential_progress_is_preserved():
    result=api().project_velocity([.4,0],[.8,.3],[(1.,0.,.1)],.2)
    assert 0<result[0]<.8
    assert result[1]==pytest.approx(.3)


def test_far_obstacle_does_not_slow_valid_command():
    assert api().project_velocity([0,0],[.8,.3],[(3.,0.,.1)],.2)==pytest.approx([.8,.3])


def test_zero_stop_is_never_overridden_with_escape_motion():
    assert api().project_velocity([.7,0],[0,0],[(1.,0.,.1)],.2)==pytest.approx([0,0])


def test_projected_velocity_satisfies_all_obstacle_constraints():
    position=np.array([0.,0.]);obstacles=[(.55,.2,.1),(.55,-.2,.1)]
    result=api().project_velocity(position,[.8,.5],obstacles,.2)
    for x,y,radius in obstacles:
        difference=position-[x,y];distance=np.linalg.norm(difference)
        clearance=distance-(np.hypot(.475,.37)/2+.05+np.sqrt(2)*radius)
        assert np.dot(difference/distance,result)>=-clearance/.2-1e-6


def test_unknown_or_nonfinite_geometry_is_rejected():
    with pytest.raises(ValueError):api().project_velocity([0,0],[.8,0],[(float('nan'),0,.1)],.2)
