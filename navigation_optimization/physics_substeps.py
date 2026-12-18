"""Headless physics substeps with immutable pose snapshots."""
import copy
import math

import numpy as np

from navigation_optimization.pose_contract import rpy_wxyz


def install_physics_substeps(raw, substeps=5):
    if isinstance(substeps, bool) or not isinstance(substeps, int) or not 2 <= substeps <= 10:
        raise ValueError('substeps must be an integer from 2 through 10')
    if getattr(raw, '_physics_substeps_installed', False):
        raise ValueError('physics substeps already installed')

    world = raw.world
    original_step = world.step
    raw_dt = raw.dt
    world.set_simulation_dt(physics_dt=raw_dt / substeps, rendering_dt=raw_dt)

    def step(*args, **kwargs):
        render = kwargs.get('render', args[0] if args else True)
        if render is not False:
            raise ValueError('physics substeps support headless render=False only')

        frames = []
        peaks = [0.0 for _ in raw.robots]
        raw._last_substep_frames = []
        raw._physics_substep_peaks = peaks
        result = None
        for _ in range(substeps):
            result = original_step(*args, **kwargs)
            frame = []
            for index, robot in enumerate(raw.robots):
                try:
                    position, quaternion = robot.get_world_pose()
                    position = np.asarray(position, dtype=float)
                    quaternion = np.asarray(quaternion, dtype=float)
                    if position.shape != (3,) or not np.isfinite(position).all():
                        raise ValueError('invalid position')
                    tilt = float(np.max(np.abs(rpy_wxyz(quaternion)[:2])) * 180.0 / math.pi)
                    if not math.isfinite(tilt):
                        raise ValueError('invalid tilt')
                    pose = {
                        'position': position.tolist(),
                        'quaternion_wxyz': quaternion.tolist(),
                        'tilt_degrees': tilt,
                    }
                    peaks[index] = max(peaks[index], tilt)
                except (ValueError, TypeError, OverflowError):
                    pose = {'position': None, 'quaternion_wxyz': None, 'tilt_degrees': None}
                    peaks[index] = math.inf
                frame.append(pose)
            frames.append(frame)
        raw._last_substep_frames = copy.deepcopy(frames)
        raw._physics_substep_peaks = list(peaks)
        return result

    world.step = step
    raw._physics_substeps_installed = True
