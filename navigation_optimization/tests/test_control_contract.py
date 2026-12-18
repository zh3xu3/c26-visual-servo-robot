import importlib
import math
import numpy as np
import pytest


def api():return importlib.import_module('navigation_optimization.control_contract')


def test_scan_front_uses_angle_metadata_and_explicit_mount_rotation():
    ranges=(np.arange(360,dtype=float)+1)/36
    a=api().scan_rays(ranges,-math.pi,math.pi/180,0.)
    b=api().scan_rays(ranges,-math.pi,math.pi/180,math.pi/2)
    assert a[0]==pytest.approx(ranges[180]) and a[-1]==pytest.approx(a[0])
    assert b[0]==pytest.approx(ranges[90])


def test_partial_scan_or_unknown_samples_are_not_assumed_free():
    with pytest.raises(ValueError):api().scan_rays(np.ones(360),-math.pi/2,math.pi/360,0.)
    bad=np.ones(360);bad[180]=float('nan')
    with pytest.raises(ValueError):api().scan_rays(bad,-math.pi,math.pi/180,0.)


def test_world_velocity_is_rotated_to_base_twist_at_90_degrees():
    result=api().base_twist([1,0,.5],math.pi/2,linear_scale=.8,angular_scale=.5)
    assert result==pytest.approx([0.,-.8,.25],abs=1e-6)


def test_observation_uses_measured_world_velocities_and_wrapped_heading():
    obs=api().observation(np.ones(60),[0,0,math.pi/2],[.4,0,.2],[1,0],calibrated=True)
    assert obs.shape==(70,)
    assert obs[63:66]==pytest.approx([.4,0,.2])
    assert obs[69]==pytest.approx(-math.pi/2)


def test_unverified_calibration_refuses_inference_observation():
    with pytest.raises(ValueError):api().observation(np.ones(60),[0,0,0],[0,0,0],[1,0],calibrated=False)
