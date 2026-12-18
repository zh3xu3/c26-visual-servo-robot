"""Reference simulator pose/sensor contract; no control or pose locking."""
import math
import numpy as np


def rpy_wxyz(quaternion):
    q=np.asarray(quaternion,dtype=float)
    if q.shape!=(4,) or not np.isfinite(q).all() or np.linalg.norm(q)<1e-9:
        raise ValueError('finite nonzero wxyz quaternion required')
    w,x,y,z=q/np.linalg.norm(q)
    return np.array([math.atan2(2*(w*x+y*z),1-2*(x*x+y*y)),
                     math.asin(float(np.clip(2*(w*y-z*x),-1,1))),
                     math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))])


def world_rays(quaternion,body_rays):
    yaw=rpy_wxyz(quaternion)[2];c,s=math.cos(yaw),math.sin(yaw)
    return np.asarray(body_rays) @ np.array([[c,s,0],[-s,c,0],[0,0,1]])


def qualified_result(result,max_tilt_degrees,limit=20.):
    if not np.isfinite(max_tilt_degrees):return 'invalid'
    if result=='collision':return result
    return 'unstable' if max_tilt_degrees>limit else result


def install_pose_contract(raw):
    if getattr(raw,'_pose_contract_installed',False):raise ValueError('pose contract already installed')
    original_cpu=raw._get_obs_batch_cpu
    def lidar():
        from omni.physx import get_physx_scene_query_interface
        query=get_physx_scene_query_interface()
        rays=raw._ray_dirs_base
        if hasattr(rays,'detach'):rays=rays.detach().cpu().numpy()
        scans=np.full((raw.num_envs,raw.num_rays),raw.max_range,dtype=np.float32)
        for index,robot in enumerate(raw.robots):
            position,quaternion=robot.get_world_pose()
            origin=(np.asarray(position)+[0.,0.,.1]).tolist()
            for ray,direction in enumerate(world_rays(quaternion,rays)):
                hit=query.raycast_closest(origin,direction.tolist(),raw.max_range)
                if hit and hit['hit']:scans[index,ray]=hit['distance']
        return scans
    def cpu_observation():
        obs=original_cpu()
        for index,robot in enumerate(raw.robots):
            yaw=rpy_wxyz(robot.get_world_pose()[1])[2]
            obs[index,raw.num_rays+2]=yaw
            dx,dy=[float(v) for v in obs[index,raw.num_rays+6:raw.num_rays+8]]
            delta=math.atan2(dy,dx)-yaw
            obs[index,raw.num_rays+9]=math.atan2(math.sin(delta),math.cos(delta))
        return obs
    raw._get_lidar_batch_cpu=lidar
    raw._get_obs_batch_cpu=cpu_observation
    raw._pose_contract_installed=True
