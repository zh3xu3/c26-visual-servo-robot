from types import SimpleNamespace
import math
import numpy as np
import pytest
from navigation_optimization.physics_substeps import install_physics_substeps


def raw():
    class World:
        def __init__(self):self.ticks=0;self.elapsed=0.;self.physics_dt=.05
        def set_simulation_dt(self,physics_dt,rendering_dt):self.physics_dt=physics_dt;self.rendering_dt=rendering_dt
        def step(self,render=True):
            self.ticks+=1;self.elapsed+=self.physics_dt;return self.ticks
    world=World()
    def pose():
        roll=.6 if world.ticks==2 else 0.
        return np.zeros(3),np.array([math.cos(roll/2),math.sin(roll/2),0.,0.])
    return SimpleNamespace(dt=.05,world=world,robots=[SimpleNamespace(get_world_pose=pose)])


def test_substeps_preserve_control_period_and_capture_intermediate_peak():
    env=raw();install_physics_substeps(env,5)
    assert env.world.step(render=False)==5
    assert env.world.elapsed==pytest.approx(.05)
    assert env.world.physics_dt==pytest.approx(.01)
    assert len(env._last_substep_frames)==5
    assert env._physics_substep_peaks[0]==pytest.approx(math.degrees(.6))
    assert env._last_substep_frames[-1][0]['tilt_degrees']==pytest.approx(0.)


def test_next_control_step_clears_previous_peak_and_no_pose_setter_required():
    env=raw();install_physics_substeps(env,5);env.world.step(render=False);env.world.step(render=False)
    assert env._physics_substep_peaks==[0.]
    assert env.world.elapsed==pytest.approx(.1)


@pytest.mark.parametrize('count',[0,1,11,True,2.5])
def test_invalid_substep_count_rejected_before_world_mutation(count):
    env=raw()
    with pytest.raises(ValueError):install_physics_substeps(env,count)
    assert env.world.physics_dt==.05


def test_duplicate_and_rendered_steps_rejected():
    env=raw();install_physics_substeps(env,5)
    with pytest.raises(ValueError):install_physics_substeps(env,5)
    with pytest.raises(ValueError):env.world.step(render=True)
    assert env.world.ticks==0


def test_unknown_pose_is_a_failure_peak_not_zero_tilt():
    env=raw();env.robots[0].get_world_pose=lambda:(np.zeros(3),np.zeros(4))
    install_physics_substeps(env,5);env.world.step(render=False)
    assert math.isinf(env._physics_substep_peaks[0])
    assert env._last_substep_frames[0][0]['tilt_degrees'] is None
