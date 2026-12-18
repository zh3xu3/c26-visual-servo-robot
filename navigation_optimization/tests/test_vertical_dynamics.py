import numpy as np
import pytest
from navigation_optimization.vertical_dynamics import install_vertical_dynamics


class Robot:
    def __init__(self):self.value=np.array([0.,0.,-.3])
    def get_linear_velocity(self):return self.value.copy()
    def set_linear_velocity(self,value):self.value=np.array(value,copy=True)
    def get_angular_velocity(self):return np.array([.2,-.4,.1])
    def set_angular_velocity(self,value):self.angular=np.array(value,copy=True)


class Raw:
    def __init__(self):self.robots=[Robot()]
    def _reset_env(self,index):self.robots[index].set_linear_velocity(np.zeros(3));return 'reset'


def test_planar_drive_preserves_contact_normal_velocity():
    raw=Raw();install_vertical_dynamics(raw);request=np.array([.2,.1,0.])
    raw.robots[0].set_linear_velocity(request)
    assert np.allclose(raw.robots[0].value,[.2,.1,-.3])
    assert request[2]==0.


def test_stop_removes_planar_drive_without_erasing_physics_vertical():
    raw=Raw();install_vertical_dynamics(raw);raw.robots[0].set_linear_velocity(np.zeros(3))
    assert np.allclose(raw.robots[0].value,[0,0,-.3])


def test_episode_initialization_still_resets_all_velocity():
    raw=Raw();install_vertical_dynamics(raw)
    assert raw._reset_env(0)=='reset'
    assert np.allclose(raw.robots[0].value,0.)
    raw.robots[0].value[2]=.4;raw.robots[0].set_linear_velocity(np.zeros(3))
    assert raw.robots[0].value[2]==.4


def test_duplicate_install_rejected():
    raw=Raw();install_vertical_dynamics(raw)
    with pytest.raises(ValueError):install_vertical_dynamics(raw)


def test_optional_natural_roll_pitch_response_is_preserved_without_pose_writes():
    raw=Raw();install_vertical_dynamics(raw,preserve_roll_pitch=True)
    raw.robots[0].set_angular_velocity(np.array([0,0,.3]))
    assert np.allclose(raw.robots[0].angular,[.2,-.4,.3])
