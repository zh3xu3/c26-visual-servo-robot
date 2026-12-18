"""Pure real-sensor interface contract. Produces arrays, never publishes motion."""
import math
import numpy as np


def scan_rays(ranges,angle_min,angle_increment,mount_yaw):
    ranges=np.asarray(ranges,dtype=float)
    if len(ranges)<60 or not np.isfinite([angle_min,angle_increment,mount_yaw]).all() or angle_increment==0:
        raise ValueError('explicit complete scan geometry required')
    if not np.isfinite(ranges).all() or np.any(ranges<0):raise ValueError('unknown scan samples cannot be treated as free space')
    if abs(angle_increment)*len(ranges)<2*math.pi-abs(angle_increment)*1.1:
        raise ValueError('partial field of view is not a 360-degree model scan')
    angles=angle_min+np.arange(len(ranges))*angle_increment+mount_yaw
    target=np.linspace(0,2*math.pi,60)
    errors=np.abs(np.arctan2(np.sin(target[:,None]-angles),np.cos(target[:,None]-angles)))
    selected=ranges[np.argmin(errors,axis=1)]
    return np.clip(selected,0.,10.).astype(np.float32)


def base_twist(action,yaw,linear_scale=.8,angular_scale=.5):
    action=np.asarray(action,dtype=float)
    if action.shape!=(3,) or not np.isfinite(action).all() or not np.isfinite(yaw):raise ValueError('finite action and measured yaw required')
    vx,vy=np.clip(action[:2],-1,1)*linear_scale;c,s=math.cos(yaw),math.sin(yaw)
    return np.array([c*vx+s*vy,-s*vx+c*vy,float(np.clip(action[2],-1,1))*angular_scale])


def observation(rays,pose,world_velocity,goal,calibrated=False):
    if not calibrated:raise ValueError('sensor/odometry calibration not verified')
    rays=np.asarray(rays,dtype=float);pose=np.asarray(pose,dtype=float);world_velocity=np.asarray(world_velocity,dtype=float)
    goal=np.asarray(goal,dtype=float)
    if rays.shape!=(60,) or pose.shape!=(3,) or world_velocity.shape!=(3,) or goal.shape!=(2,):raise ValueError('70D observation fields required')
    delta=goal-pose[:2];distance=float(np.linalg.norm(delta));heading=math.atan2(delta[1],delta[0])-pose[2]
    obs=np.concatenate([rays,[0.,0.,pose[2]],world_velocity,delta,[distance,math.atan2(math.sin(heading),math.cos(heading))]])
    if not np.isfinite(obs).all():raise ValueError('unknown observation')
    return obs.astype(np.float32)
