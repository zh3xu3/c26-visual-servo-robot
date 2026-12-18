"""Simulation-only failure termination and reward gate for tipped poses."""
import numpy as np
from navigation_optimization.pose_contract import rpy_wxyz


def install_attitude_gate(raw,limit_degrees=20.):
    import torch
    if getattr(raw,'_attitude_gate_installed',False):raise ValueError('attitude gate already installed')
    original_reward=raw._get_reward_batch;original_done=raw._get_dones_batch
    def mask():
        values=[]
        peaks=getattr(raw,'_physics_substep_peaks',None)
        for index,robot in enumerate(raw.robots):
            try:
                current=np.max(np.abs(rpy_wxyz(robot.get_world_pose()[1])[:2]))*180/np.pi
                peak=peaks[index] if peaks is not None and index<len(peaks) else 0.
                values.append(max(current,peak)>limit_degrees)
            except (ValueError,TypeError,IndexError):values.append(True)
        return torch.as_tensor(values,device=raw.device,dtype=torch.bool)
    def reward(obs,actions):
        result=original_reward(obs,actions);bad=mask()
        at_goal=obs[:,raw.num_rays+8]<raw.reward_coeff['arrival_threshold']
        return result-bad.float()*(3.+at_goal.float()*raw.reward_coeff['arrival_bonus'])
    def done(obs):
        terminated,truncated,arrived=original_done(obs);bad=mask()
        new_done=bad&~((terminated+truncated)>0)
        raw._done_stats['total']+=int(new_done.sum().item())
        raw._done_stats['arrived']-=int(arrived[bad].sum().item())
        raw._done_stats['unstable']=raw._done_stats.get('unstable',0)+int(bad.sum().item())
        terminated=terminated.clone();arrived=arrived.clone()
        terminated[bad]=1.;arrived[bad]=0.
        return terminated,truncated,arrived
    raw._get_reward_batch=reward;raw._get_dones_batch=done;raw._attitude_gate_installed=True
