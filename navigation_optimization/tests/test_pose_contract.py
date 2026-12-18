import importlib
import math
import numpy as np
import pytest


def api():return importlib.import_module('navigation_optimization.pose_contract')


def test_lidar_forward_uses_wxyz_and_matches_90_degree_observation():
    q=[math.sqrt(.5),0,0,math.sqrt(.5)]
    assert api().rpy_wxyz(q)==pytest.approx([0,0,math.pi/2])
    assert api().world_rays(q,[[1,0,0]])[0]==pytest.approx([0,1,0],abs=1e-6)


def test_negative_and_non_unit_quaternions_describe_same_rotation():
    q=np.array([math.sqrt(.5),0,0,math.sqrt(.5)])
    assert api().rpy_wxyz(q*2)==pytest.approx(api().rpy_wxyz(-q))


@pytest.mark.parametrize('q',[[0,0,0,0],[float('nan'),0,0,1]])
def test_invalid_pose_is_rejected(q):
    with pytest.raises(ValueError):api().rpy_wxyz(q)


def test_tipped_arrival_is_not_a_qualified_success():
    assert api().qualified_result('arrived',55.)=='unstable'
    assert api().qualified_result('arrived',3.)=='arrived'
    assert api().qualified_result('collision',55.)=='collision'


def test_pose_failure_is_included_in_comparison_failure_rate():
    from navigation_optimization.paired_evaluation import stats
    row=stats([{'result':'unstable'}])
    assert row['stalled_rate']==1.
