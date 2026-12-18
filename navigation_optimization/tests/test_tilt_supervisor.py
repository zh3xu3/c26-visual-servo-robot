from types import SimpleNamespace
import importlib
import math
import numpy as np


def api():return importlib.import_module('navigation_optimization.tilt_supervisor')


def test_tilt_stop_zeroes_velocity_without_overwriting_pose_and_recovers():
    calls=[];state={'q':[1.,0,0,0]}
    robot=SimpleNamespace(get_world_pose=lambda:([0,0,.06],state['q']),
        set_linear_velocity=lambda value:calls.append(('linear',np.array(value))),
        set_angular_velocity=lambda value:calls.append(('angular',np.array(value))))
    raw=SimpleNamespace(robots=[robot],_reset_env=lambda index:None)
    api().install_tilt_supervisor(raw)
    angle=math.radians(12);state['q']=[math.cos(angle/2),math.sin(angle/2),0,0]
    robot.set_linear_velocity([.8,0,0]);robot.set_angular_velocity([0,0,.5])
    assert np.array_equal(calls[-2][1],[0,0,0]) and np.array_equal(calls[-1][1],[0,0,0])
    state['q']=[1.,0,0,0];robot.set_linear_velocity([.8,0,0])
    assert calls[-1][1][0]==.8


def test_unknown_attitude_refuses_motion():
    calls=[]
    robot=SimpleNamespace(get_world_pose=lambda:([0,0,.06],[float('nan'),0,0,1]),
        set_linear_velocity=lambda value:calls.append(np.array(value)),set_angular_velocity=lambda value:None)
    raw=SimpleNamespace(robots=[robot],_reset_env=lambda index:None)
    api().install_tilt_supervisor(raw);robot.set_linear_velocity([.8,0,0])
    assert np.array_equal(calls[-1],[0,0,0])
