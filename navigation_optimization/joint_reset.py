"""Restore authored articulation defaults only at episode initialization."""
import numpy as np


def install_joint_reset(raw):
    if getattr(raw,'_joint_reset_installed',False):raise ValueError('joint reset already installed')
    original=raw._reset_env;defaults={}
    def reset(index):
        robot=raw.robots[index]
        if index not in defaults:
            state=robot.get_joints_default_state()
            if state.positions is None:raise ValueError('authored joint default positions required')
            positions=np.array(state.positions,dtype=np.float32,copy=True)
            velocities=np.zeros_like(positions) if state.velocities is None else np.array(state.velocities,dtype=np.float32,copy=True)
            defaults[index]=(positions,velocities)
        positions,velocities=defaults[index]
        robot.set_joint_positions(positions);robot.set_joint_velocities(velocities)
        return original(index)
    raw._reset_env=reset;raw._joint_reset_installed=True
