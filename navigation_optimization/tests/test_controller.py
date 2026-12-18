import copy
import math
import numpy as np
import pytest

from navigation_optimization.controller import PreviewController


def sample():
    return dict(stamp=10., scan_stamp=10., goal_stamp=10., scan=list(np.full(360,5.)),
                angle_min=0.,angle_increment=math.pi/180,mount_yaw=0.,pose=[0.,0.,math.pi/2],
                world_velocity=[0.,0.,0.],goal=[2.,0.],subgoal=[.5,0.],calibrated=True,
                localization_valid=True,map_valid=True,route_valid=True,frame='map',tilt_degrees=0.)


def controller(policy=lambda obs:np.array([.5,0.,0.])):
    return PreviewController(policy,max_linear=.1,max_angular=.1)


def test_world_policy_to_body_preview_is_bounded_and_never_authorized():
    c=controller();r=c.step(sample(),10.1)
    assert r['state']=='preview'
    assert np.allclose(r['candidate_twist'],[0.,-.1,0.],atol=1e-6)
    assert r['motion_enabled'] is False and r['actuator_twist']==[0.,0.,0.]


@pytest.mark.parametrize('field,value', [('stamp',9.),('scan_stamp',9.),('goal_stamp',9.),
    ('stamp',11.),('localization_valid',False),('map_valid',False),('route_valid',False),
    ('calibrated',False),('frame','odom'),('tilt_degrees',9.),('pose',[0,0,float('nan')]),
    ('scan',[]),('angle_increment',0.),('goal',[float('inf'),0.])])
def test_bad_sensor_never_calls_policy_or_returns_motion(field,value):
    calls=[];c=controller(lambda obs:calls.append(obs) or np.ones(3));s=sample();s[field]=value
    r=c.step(s,10.1)
    assert r['state']=='stopped' and r['candidate_twist']==[0.,0.,0.] and not calls


def test_stop_and_tick_expiry_clear_old_command():
    c=controller();c.step(sample(),10.1)
    assert c.tick(11.)['candidate_twist']==[0.,0.,0.]
    s=sample();s['stop']=True
    assert c.step(s,10.1)['reason']=='stop requested'


@pytest.mark.parametrize('action',[np.array([np.nan,0,0]),np.ones(2),None])
def test_policy_bad_result_stops(action):
    assert controller(lambda obs:action).step(sample(),10.1)['state']=='stopped'


def test_policy_exception_stops_without_leaking_error():
    def fail(obs):raise RuntimeError('private detail')
    assert controller(fail).step(sample(),10.1)['reason']=='policy unavailable'


def test_arrival_and_near_obstacle_preempt_policy():
    s=sample();s['goal']=[.1,0.]
    assert controller().step(s,10.1)['state']=='arrived'
    s=sample();s['scan'][0]=.05
    assert controller().step(s,10.1)['state']=='stopped'


def test_invalid_now_and_constructor_limits():
    assert controller().step(sample(),float('nan'))['state']=='stopped'
    with pytest.raises(ValueError):PreviewController(lambda x:np.zeros(3),max_linear=0.)


def test_global_goal_is_not_fed_to_local_worker():
    observed=[];c=controller(lambda obs:observed.append(obs.copy()) or np.zeros(3))
    assert c.step(sample(),10.1)['state']=='preview'
    assert np.allclose(observed[0][66:68],[.5,0.])


def test_unbounded_or_missing_planned_subgoal_stops():
    s=sample();s['subgoal']=[2.,0.]
    assert controller().step(s,10.1)['state']=='stopped'
    del s['subgoal'];assert controller().step(s,10.1)['state']=='stopped'


def test_clock_rollback_does_not_revalidate_old_command():
    c=controller();c.step(sample(),10.1)
    assert c.tick(9.)['state']=='stopped'


@pytest.mark.parametrize('bad',[None,[],12,'sample'])
def test_non_object_sample_clears_previous_preview(bad):
    c=controller();c.step(sample(),10.1)
    assert c.step(bad,10.2)['state']=='stopped' and c.last['candidate_twist']==[0.,0.,0.]


def test_expired_tick_advances_clock_watermark():
    c=controller();c.step(sample(),10.1);c.tick(20.)
    s=sample();s.update(stamp=10.2,scan_stamp=10.2,goal_stamp=10.2)
    assert c.step(s,10.2)['state']=='stopped'


@pytest.mark.parametrize('bad_clock',[None,'invalid',10**400,float('nan')])
def test_invalid_watchdog_clock_safely_clears_preview(bad_clock):
    c=controller();c.step(sample(),10.1)
    assert c.tick(bad_clock)['state']=='stopped'
