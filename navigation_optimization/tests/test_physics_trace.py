from types import SimpleNamespace
import numpy as np
from navigation_optimization.paired_evaluation import observed_frame
import json
import pytest


def test_trace_preserves_peak_even_with_stable_final_quaternion():
    raw=SimpleNamespace(robots=[SimpleNamespace(get_world_pose=lambda:(np.zeros(3),np.array([1,0,0,0])))],
                        _physics_substep_peaks=[35.])
    frame=observed_frame(raw)
    assert frame['tilt_degrees']==0.
    assert frame['max_substep_tilt_degrees']==35.


def test_unknown_substep_has_explicit_failure_instead_of_json_infinity():
    raw=SimpleNamespace(robots=[SimpleNamespace(get_world_pose=lambda:(np.zeros(3),np.array([1,0,0,0])))],
                        _physics_substep_peaks=[float('inf')])
    frame=observed_frame(raw)
    assert frame['invalid_substep_pose'] is True
    assert frame['max_substep_tilt_degrees'] is None


@pytest.mark.parametrize('position,q',[(np.zeros(3),np.zeros(4)),
    (np.array([float('inf'),0,0]),np.array([1,0,0,0])),
    (np.array([float('nan'),0,0]),np.array([1,0,0,0]))])
def test_invalid_final_pose_remains_failure_evidence_in_standard_json(position,q):
    raw=SimpleNamespace(robots=[SimpleNamespace(get_world_pose=lambda:(position,q))],_physics_substep_peaks=[float('inf')])
    frame=observed_frame(raw)
    assert frame['invalid_substep_pose'] is True
    assert frame['position'] is None and frame['quaternion_wxyz'] is None
    assert frame['max_substep_tilt_degrees'] is None
    json.dumps(frame,allow_nan=False)
