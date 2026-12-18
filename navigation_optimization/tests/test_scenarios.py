import importlib
import numpy as np
import pytest


def api():return importlib.import_module('navigation_optimization.scenarios')


def test_near_path_obstacles_are_reproducible_and_clear_of_start_and_goal():
    obstacles=[(4.,5.,.15),(2.,3.,.1),(1.,1.,.12)]
    rows=api().near_path_layout(obstacles,[0.,0.],[3.,0.],np.random.default_rng(17))
    assert rows==api().near_path_layout(obstacles,[0.,0.],[3.,0.],np.random.default_rng(17))
    for x,y,radius in rows:
        assert np.hypot(x,y)-radius>.5
        assert np.hypot(x-3.,y)-radius>.4
        assert abs(y)<.26
    assert [r[2] for r in rows]==[r[2] for r in obstacles]


def test_layout_respects_translated_robot_origin():
    obstacles=[(4.,5.,.15)]
    a=api().near_path_layout(obstacles,[0.,0.],[3.,0.],np.random.default_rng(17))
    b=api().near_path_layout(obstacles,[15.,15.],[18.,15.],np.random.default_rng(17))
    assert np.array(b)[:,:2]==pytest.approx(np.array(a)[:,:2]+15.)


def test_empty_environment_is_preserved():
    assert api().near_path_layout([],[0.,0.],[3.,0.],np.random.default_rng(1))==[]


def test_unusable_short_goal_refuses_fixture():
    with pytest.raises(ValueError):api().near_path_layout([(0,0,.1)],[0,0],[.5,0],np.random.default_rng(1))
