"""Planar velocity commands must not erase gravity/contact normal velocity."""
import numpy as np


def install_vertical_dynamics(raw,preserve_roll_pitch=False):
    if getattr(raw,'_vertical_dynamics_installed',False):raise ValueError('vertical dynamics already installed')
    resetting=[False]
    for robot in raw.robots:
        original=robot.set_linear_velocity
        def velocity(value,robot=robot,original=original):
            value=np.array(value,dtype=float,copy=True)
            if not resetting[0]:value[2]=robot.get_linear_velocity()[2]
            return original(value)
        robot.set_linear_velocity=velocity
        if preserve_roll_pitch:
            angular=robot.set_angular_velocity
            def rotation(value,robot=robot,angular=angular):
                value=np.array(value,dtype=float,copy=True)
                if not resetting[0]:value[:2]=robot.get_angular_velocity()[:2]
                return angular(value)
            robot.set_angular_velocity=rotation
    reset=raw._reset_env
    def initialize(index):
        previous=resetting[0];resetting[0]=True
        try:return reset(index)
        finally:resetting[0]=previous
    raw._reset_env=initialize;raw._vertical_dynamics_installed=True
    raw._roll_pitch_dynamics_installed=bool(preserve_roll_pitch)
