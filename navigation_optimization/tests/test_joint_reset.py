from types import SimpleNamespace
import importlib
import numpy as np


def api():return importlib.import_module('navigation_optimization.joint_reset')


def test_automatic_reset_restores_authored_joint_positions_and_velocities_before_physics():
    state={'positions':np.array([5.,7.]),'velocities':np.array([19.,23.])}
    robot=SimpleNamespace(get_joints_default_state=lambda:SimpleNamespace(positions=np.array([0.,.03]),velocities=np.zeros(2)),
        set_joint_positions=lambda value:state.update(positions=value.copy()),
        set_joint_velocities=lambda value:state.update(velocities=value.copy()))
    seen=[]
    raw=SimpleNamespace(robots=[robot],_reset_env=lambda index:seen.append((state['positions'].copy(),state['velocities'].copy())))
    api().install_joint_reset(raw)
    raw._reset_env(0)
    assert np.allclose(seen[0][0],[0.,.03]) and np.array_equal(seen[0][1],[0.,0.])
    state.update(positions=np.array([9.,9.]),velocities=np.array([9.,9.]))
    raw._reset_env(0)
    assert np.allclose(seen[1][0],[0.,.03])


def test_reset_adapter_does_not_lock_joints_during_ordinary_steps():
    calls=[]
    robot=SimpleNamespace(get_joints_default_state=lambda:SimpleNamespace(positions=np.array([0.]),velocities=np.zeros(1)),
        set_joint_positions=lambda value:calls.append('reset pose'),set_joint_velocities=lambda value:calls.append('reset velocity'))
    raw=SimpleNamespace(robots=[robot],_reset_env=lambda index:None,step=lambda actions:calls.append('physics step'))
    api().install_joint_reset(raw)
    raw.step([1.]);assert calls==['physics step']
