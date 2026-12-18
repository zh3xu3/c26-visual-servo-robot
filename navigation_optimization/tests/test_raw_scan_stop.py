"""Model decimation cannot hide invalid measurements or raw near-contact returns."""
import math

import numpy as np
import pytest

from navigation_optimization.control_contract import scan_rays
from navigation_optimization.controller import PreviewController
from navigation_optimization.tests.test_controller import sample


@pytest.mark.parametrize('index',[1,2,3,359])
def test_unsampled_raw_near_obstacle_stops_before_policy(index):
    calls=[];controller=PreviewController(lambda obs:calls.append(obs) or np.ones(3))
    s=sample();s['scan'][index]=.04
    result=controller.step(s,10.1)
    assert result['state']=='stopped' and not calls
    assert result['candidate_twist']==result['actuator_twist']==[0.,0.,0.]
    assert result['motion_enabled'] is False


@pytest.mark.parametrize('value',[float('nan'),float('inf'),-1.])
def test_unsampled_invalid_scan_is_not_lost_during_decimation(value):
    ranges=np.full(360,5.);ranges[1]=value
    with pytest.raises(ValueError):scan_rays(ranges,0.,math.pi/180,0.)


@pytest.mark.parametrize('value',[float('nan'),float('inf'),-1.])
def test_unsampled_invalid_scan_clears_old_preview(value):
    c=PreviewController(lambda obs:np.ones(3))
    assert c.step(sample(),10.1)['state']=='preview'
    s=sample();s['scan'][1]=value
    result=c.step(s,10.2)
    assert result['state']=='stopped' and result['candidate_twist']==[0.,0.,0.]
    assert result['actuator_twist']==[0.,0.,0.]


@pytest.mark.parametrize('increment,mount',[(math.pi/180,math.pi/2),(-math.pi/180,0.)])
def test_raw_contact_stop_does_not_depend_on_mount_or_scan_direction(increment,mount):
    s=sample();s.update(angle_increment=increment,mount_yaw=mount);s['scan'][1]=.04
    assert PreviewController(lambda obs:np.ones(3)).step(s,10.1)['state']=='stopped'


def test_minimum_guard_uses_raw_precision_not_model_float32():
    s=sample();s['scan'][1]=.079999999
    assert PreviewController(lambda obs:np.ones(3)).step(s,10.1)['state']=='stopped'


def test_raw_contact_preempts_nominal_global_arrival():
    s=sample();s['goal']=[.1,0.];s['scan'][1]=.04
    assert PreviewController(lambda obs:np.ones(3)).step(s,10.1)['state']=='stopped'


def test_exact_existing_threshold_does_not_raise_stop_threshold():
    s=sample();s['scan'][1]=.08
    assert PreviewController(lambda obs:np.ones(3)).step(s,10.1)['state']=='preview'


def test_valid_model_ray_mapping_and_dtype_are_unchanged():
    ranges=(np.arange(360,dtype=float)+1)/36
    rays=scan_rays(ranges,-math.pi,math.pi/180,0.)
    assert rays.shape==(60,) and rays.dtype==np.float32
    assert rays[0]==pytest.approx(ranges[180]) and rays[-1]==pytest.approx(rays[0])
