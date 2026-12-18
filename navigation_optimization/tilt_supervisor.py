"""Temporary velocity stop on measured tilt; never writes orientation or pose."""
import numpy as np
from navigation_optimization.pose_contract import rpy_wxyz


def install_tilt_supervisor(raw):
    if getattr(raw,'_tilt_supervisor_installed',False):raise ValueError('tilt supervisor already installed')
    blocked=np.zeros(len(raw.robots),dtype=bool);stats={'stop_frames':0,'recoveries':0}
    for index,robot in enumerate(raw.robots):
        linear=robot.set_linear_velocity;angular=robot.set_angular_velocity
        def velocity(value,index=index,robot=robot,linear=linear):
            try:tilt=float(np.max(np.abs(rpy_wxyz(robot.get_world_pose()[1])[:2]))*180/np.pi)
            except ValueError:tilt=float('inf')
            if tilt>8.:blocked[index]=True
            elif blocked[index] and tilt<3.:blocked[index]=False;stats['recoveries']+=1
            if blocked[index]:stats['stop_frames']+=1
            return linear(np.zeros(3) if blocked[index] else value)
        def rotation(value,index=index,angular=angular):return angular(np.zeros(3) if blocked[index] else value)
        robot.set_linear_velocity=velocity;robot.set_angular_velocity=rotation
    original=raw._reset_env
    def reset(index):
        blocked[index]=False;return original(index)
    raw._reset_env=reset;raw._tilt_supervisor_installed=True;raw._tilt_supervisor_stats=stats
