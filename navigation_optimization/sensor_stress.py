"""Controlled policy-observation stress; physical success still uses true pose."""
import argparse
import json
import math
from pathlib import Path
import numpy as np


def perturb_worker(observation,rng,lidar_std_m,position_bias_m,yaw_bias_rad):
    bias=np.asarray(position_bias_m,dtype=float)
    if bias.shape!=(2,) or not np.isfinite([lidar_std_m,yaw_bias_rad,*bias]).all() or not 0<=lidar_std_m<=.2 or np.linalg.norm(bias)>.2 or abs(yaw_bias_rad)>.2:
        raise ValueError('bounded finite sensor perturbation required')
    result=np.array(observation,dtype=np.float32,copy=True)
    if result.ndim!=2 or result.shape[1]!=70 or not np.isfinite(result).all():raise ValueError('finite normalized Worker observations required')
    result[:,:60]=np.clip(result[:,:60]+rng.normal(0,lidar_std_m/10.,result[:,:60].shape),0.,1.)
    yaw=result[:,62]*math.pi+yaw_bias_rad;yaw=np.arctan2(np.sin(yaw),np.cos(yaw))
    delta=result[:,66:68]*7.5-bias
    result[:,62]=yaw/math.pi;result[:,66:68]=delta/7.5;result[:,68]=np.linalg.norm(delta,axis=1)/7.5
    heading=np.arctan2(delta[:,1],delta[:,0])-yaw;result[:,69]=np.arctan2(np.sin(heading),np.cos(heading))
    return result


def run_stress(project,worker,output,seed,episodes=8,suite='near-path',physics_substeps=1,normal_dynamics=False,visible_lookahead=False,single_physics_scene=False,goal_region_radius=0.0):
    from navigation_optimization import paired_evaluation,planner_guidance,runtime
    output=Path(output)
    if output.exists():raise FileExistsError(output)
    original=planner_guidance.install_planner_guidance;original_runtime=runtime.install_runtime
    counters={'worker_observations':0,'planner_updates':0}
    rng=np.random.default_rng(seed+1)
    def install(raw,*args,**kwargs):
        if normal_dynamics:kwargs.update(preserve_vertical=True,preserve_roll_pitch=True)
        result=original_runtime(raw,*args,**kwargs);raw.cmd_delay_max_steps=4;return result
    def guidance(env,**options):
        original(env,**options);worker_call=env._run_worker;subgoal=env._compute_subgoal_delta
        def worker_obs(obs):
            noisy=perturb_worker(obs.detach().cpu().numpy(),rng,.03,[.03,-.03],.03)
            counters['worker_observations']+=len(noisy)
            return worker_call(obs.new_tensor(noisy))
        def planned(position,*args,**kwargs):
            counters['planner_updates']+=1
            return subgoal(np.asarray(position)+[.03,-.03],*args,**kwargs)
        env._run_worker=worker_obs;env._compute_subgoal_delta=planned
    runtime.install_runtime=install;planner_guidance.install_planner_guidance=guidance
    try:
        paired_evaluation.run(project,output,seed,episodes,.5,True,True,suite=suite,worker_onnx=worker,
            strict_attitude=True,planner_guidance=True,angular_scale=.5,clearance_guard=True,
            physics_substeps=physics_substeps,visible_lookahead=visible_lookahead,single_physics_scene=single_physics_scene,
            goal_region_radius=goal_region_radius)
    finally:runtime.install_runtime=original_runtime;planner_guidance.install_planner_guidance=original
    report=json.loads(output.read_text(encoding='utf-8'))
    report['stress']={'lidar_std_m':.03,'position_bias_m':[.03,-.03],'yaw_bias_rad':.03,
        'command_delay_max_steps':4,'counters':counters,
        'noise_seed_policy':'one shared RNG stream; different episode lengths change later noise sequences; not paired noise trajectories',
        'scope':'planner start and local Worker measured-input perturbations; terminal success and known-map clearance guard retain true pose; not full uncertain localization simulation'}
    output.write_text(json.dumps(report,indent=2),encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root',required=True);parser.add_argument('--worker',required=True)
    parser.add_argument('--output',required=True);parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--episodes',type=int,default=8);parser.add_argument('--suite',choices=['full','near-path'],default='near-path')
    parser.add_argument('--physics-substeps',type=int,default=1);parser.add_argument('--normal-dynamics',action='store_true')
    parser.add_argument('--visible-lookahead',action='store_true')
    parser.add_argument('--single-physics-scene',action='store_true')
    parser.add_argument('--goal-region-radius',type=float,default=0.0)
    args=parser.parse_args();run_stress(args.project_root,args.worker,args.output,args.seed,args.episodes,args.suite,args.physics_substeps,args.normal_dynamics,args.visible_lookahead,args.single_physics_scene,args.goal_region_radius)


if __name__=='__main__':main()
