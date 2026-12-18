import math
import numpy as np
import pytest

from navigation_optimization.controller import PreviewController


def sample(now=10.):
    return dict(stamp=now, scan_stamp=now, goal_stamp=now, map_stamp=now,
                scan=list(np.full(360, 5.)), angle_min=0.,
                angle_increment=math.pi/180, mount_yaw=0.,
                pose=[0., 0., math.pi/2], world_velocity=[0., 0., 0.],
                goal=[.3, 0.], subgoal=[.5, 0.], position_error_bound_m=.05,
                calibrated=True, localization_valid=True, map_valid=True,
                route_valid=True, frame='map', tilt_degrees=0.)


def ctrl(**kw):
    return PreviewController(lambda obs: np.zeros(3), arrival_policy='bounded_approach',
                             approach_guard=lambda *_: True, **kw)


def test_default_uncertain_still_stops_and_opt_in_approaches_in_body_frame():
    s=sample(); s['goal']=[.2,0.]
    legacy=PreviewController(lambda _:np.zeros(3)).step(s,10.1)
    assert legacy['state']=='stopped'
    seen=[]; c=PreviewController(lambda _:np.zeros(3),arrival_policy='bounded_approach',
        approach_guard=lambda sample, endpoint, bound: seen.append((sample,endpoint,bound)) or True)
    r=c.step(s,10.1)
    assert r['state']=='preview' and r['phase']=='bounded_approach'
    assert np.allclose(r['candidate_twist'][:2],[0.,-.005])
    assert seen and seen[0][2]==.05 and r['actuator_twist']==[0.,0.,0.] and not r['motion_enabled']


def test_arrival_requires_strict_bound_and_approach_progress_then_arrival():
    c=ctrl(); s=sample(); s['goal']=[.2,0.]
    assert c.step(s,10.1)['phase']=='bounded_approach'
    s=sample(10.2); s['pose']=[.02,0.,math.pi/2]; s['goal']=[.2,0.]
    assert c.step(s,10.2)['state']=='arrived'


@pytest.mark.parametrize('guard',[lambda *_:False, lambda *_:(_ for _ in ()).throw(RuntimeError())])
def test_guard_rejection_or_error_stops(guard):
    s=sample();s['goal']=[.2,0.]
    r=PreviewController(lambda _:np.zeros(3),arrival_policy='bounded_approach',approach_guard=guard).step(s,10.1)
    assert r['state']=='stopped' and r['candidate_twist']==[0.,0.,0.]


@pytest.mark.parametrize('field,value', [('map_stamp',None),('map_stamp',9.),('position_error_bound_m',True),
 ('position_error_bound_m',.10001),('position_error_bound_m',float('nan')),('position_error_bound_m',None),
 ('position_error_bound_m',10**400),('subgoal',None),('subgoal',[.6,0.])])
def test_invalid_map_bound_or_subgoal_stops(field,value):
    s=sample();s[field]=value
    assert ctrl().step(s,10.1)['state']=='stopped'


def test_map_freshness_is_required_and_guard_sees_world_endpoint():
    seen=[];s=sample();s['goal']=[.2,0.]
    c=PreviewController(lambda _:np.zeros(3),arrival_policy='bounded_approach',
                        approach_guard=lambda a,b,d: seen.append(b.copy()) or True)
    r=c.step(s,10.1)
    assert r['state']=='preview' and np.asarray(seen[0]).shape==(2,)
    s=sample(10.2);s['map_stamp']=9.
    assert c.step(s,10.2)['state']=='stopped'


def test_active_bound_change_and_latches_require_new_instance():
    c=ctrl();s=sample();s['goal']=[.2,0.];assert c.step(s,10.1)['state']=='preview'
    s=sample(10.2);s['position_error_bound_m']=.04
    assert c.step(s,10.2)['state']=='stopped'
    s=sample(10.3);s['goal']=[.2,0.]
    assert c.step(s,10.3)['state']=='stopped'
    assert ctrl().step(s,10.3)['state']=='preview'


def test_deadline_no_progress_gap_expiry_and_near_obstacle_latch():
    c=ctrl();s=sample();s['goal']=[.2,0.];assert c.step(s,10.1)['state']=='preview'
    for i in range(1,52):
        s=sample(10.+i*.1);s['goal']=[.2,0.]
        r=c.step(s,10.+i*.1)
        if i<20: assert r['state']=='preview'
    assert r['state']=='stopped'
    s=sample(10.0);assert ctrl().step(s,10.1)['state']=='preview'
    c=ctrl();assert c.step(sample(),10.1)['state']=='preview'
    assert c.tick(11.)['state']=='stopped'
    s=sample(11.1);assert c.step(s,11.1)['state']=='stopped'
    s=sample();s['goal']=[.2,0.];s['scan'][33]=.05
    assert ctrl().step(s,10.1)['state']=='stopped'


def test_five_second_deadline_with_fresh_progress_samples():
    c=ctrl();s=sample();s['goal']=[.3,0.];s['pose']=[.06,0.,0.]
    assert c.step(s,10.1)['state']=='preview'
    result=None
    for i in range(1,52):
        now=10.+i*.1
        # Reduce measured global distance by 1 cm in each two-second window.
        moved=.01*(i//20)
        s=sample(now);s['goal']=[.3,0.];s['pose']=[.06+moved,0.,0.]
        result=c.step(s,now)
        if i<51: assert result['state']=='preview'
    assert result['state']=='stopped'


def test_watchdog_expires_at_valid_until_and_latches():
    c=ctrl();r=c.step(sample(),10.1)
    assert c.tick(r['valid_until'])['state']=='stopped'
    s=sample(10.2)
    assert c.step(s,10.2)['state']=='stopped'

