import importlib
from types import SimpleNamespace
import numpy as np
import pytest


def api():return importlib.import_module('navigation_optimization.slew_limit')


def raw():
    calls=[]
    env=SimpleNamespace(num_envs=2,step=lambda actions,**kwargs:calls.append(np.asarray(actions).copy()),_reset_env=lambda index:None)
    return env,calls


def test_velocity_command_changes_are_bounded_on_reversal():
    env,calls=raw();api().install_slew_limit(env,.15)
    for _ in range(10):env.step(np.ones((2,3)))
    env.step(-np.ones((2,3)))
    rows=np.array(calls)
    assert np.max(np.abs(np.diff(rows,axis=0)))<=.150001


def test_frozen_environment_receives_immediate_zero_command():
    env,calls=raw();api().install_slew_limit(env,.15)
    env.step(np.ones((2,3)));env.step(np.ones((2,3)),active_mask=[False,True])
    assert calls[-1][0]==pytest.approx([0,0,0])
    assert calls[-1][1]==pytest.approx([.3,.3,.3])


def test_automatic_episode_reset_clears_command_history():
    env,calls=raw();api().install_slew_limit(env,.15)
    for _ in range(10):env.step(np.ones((2,3)))
    env._reset_env(0);env.step(np.ones((2,3)))
    assert calls[-1][0]==pytest.approx([.15,.15,.15])


def test_nonfinite_action_is_rejected_before_dispatch():
    env,calls=raw();api().install_slew_limit(env,.15)
    with pytest.raises(ValueError):env.step(np.full((2,3),float('nan')))
    assert not calls
