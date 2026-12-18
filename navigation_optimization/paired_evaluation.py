"""Single-env, episode-seeded Isaac navigation A/B evaluation. No robot transport."""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np


def episode_seed(seed,stage,episode):
    return int(np.random.SeedSequence([seed,stage,episode]).generate_state(1)[0])


def terminal_reason(flags):
    for key in ['collision','unstable','arrived','stuck','timeout']:
        if flags.get(key,0):return key
    return 'invalid'


def action_values(action):
    if hasattr(action,'detach'):action=action.detach().cpu().numpy()
    return np.asarray(action)[0].tolist()


def reset_episode(raw,env,seed,mass_attribute,nominal_mass):
    raw._rng=np.random.default_rng(seed)
    if nominal_mass is not None:mass_attribute.Set(nominal_mass)
    return env.reset()


def stats(rows):
    if not rows:raise ValueError('nonempty cases required')
    counts=Counter(r['result'] for r in rows)
    return dict(counts,total=len(rows),arrival_rate=counts['arrived']/len(rows),
                collision_rate=counts['collision']/len(rows),
                stalled_rate=(counts['timeout']+counts['stuck']+counts['invalid']+counts['unstable']+counts['planner_blocked'])/len(rows))


def observed_frame(raw,index=0):
    from navigation_optimization.pose_contract import rpy_wxyz
    try:
        position,q=raw.robots[index].get_world_pose()
        position=np.asarray(position,dtype=float);q=np.asarray(q,dtype=float)
        if position.shape!=(3,) or not np.isfinite(position).all():raise ValueError('invalid physical position')
        rpy=rpy_wxyz(q);tilt=float(np.max(np.abs(rpy[:2]))*180/np.pi)
    except (ValueError,TypeError,OverflowError):
        return {'position':None,'quaternion_wxyz':None,'tilt_degrees':None,
                'max_substep_tilt_degrees':None,'invalid_substep_pose':True}
    peaks=getattr(raw,'_physics_substep_peaks',None)
    peak=float(peaks[index]) if peaks is not None else tilt
    valid=bool(np.isfinite(peak) and peak>=0.)
    return {'position':np.asarray(position).tolist(),'quaternion_wxyz':np.asarray(q).tolist(),
            'tilt_degrees':tilt,'max_substep_tilt_degrees':max(tilt,peak) if valid else None,
            'invalid_substep_pose':not valid}


def compare(baseline,candidate):
    left={r['case_id']:r for r in baseline};right={r['case_id']:r for r in candidate}
    if len(left)!=len(baseline) or len(right)!=len(candidate) or set(left)!=set(right):
        raise ValueError('matching unique case ids required')
    for case in left:
        if left[case]['scenario_sha256']!=right[case]['scenario_sha256']:
            raise ValueError('scenario mismatch: '+case)
    a,b=stats(baseline),stats(candidate)
    reduction=(a['collision_rate']-b['collision_rate'])/a['collision_rate'] if a['collision_rate'] else 0.
    stages={r.get('stage','all') for r in baseline}
    per_stage={s:{'baseline':stats([r for r in baseline if r.get('stage','all')==s]),
                  'candidate':stats([r for r in candidate if r.get('stage','all')==s])} for s in stages}
    regressions=[s for s,v in per_stage.items() if v['candidate']['arrival_rate']<v['baseline']['arrival_rate']-.10-1e-9
                 or v['candidate']['collision_rate']>v['baseline']['collision_rate']+.10+1e-9]
    accepted=(reduction>=.25-1e-9 and b['arrival_rate']>=a['arrival_rate']-.02-1e-9
              and b['stalled_rate']<=a['stalled_rate']+.02+1e-9 and not regressions)
    return {'baseline':a,'candidate':b,'collision_relative_reduction':reduction,
            'candidate_accepted':accepted,'per_stage':per_stage,'regressed_stages':regressions,
            'changed_cases':[{'case_id':i,'baseline':left[i]['result'],'candidate':right[i]['result']}
                             for i in left if left[i]['result']!=right[i]['result']],
            'scope':'matched simulation cases, not real robot safety acceptance'}


def run(project,output,seed,episodes,cap,filter_self=False,correct_pose=False,suite='full',slew_delta=None,worker_onnx=None,strict_attitude=False,planner_guidance=False,angular_scale=2.,clearance_guard=False,preserve_vertical=False,preserve_roll_pitch=False,physics_substeps=1,visible_lookahead=False,single_physics_scene=False,goal_region_radius=0.0):
    output=Path(output)
    trace_path=output.with_suffix('.trace.jsonl')
    if output.exists() or trace_path.exists():raise FileExistsError(output)
    if not 1<=episodes<=100 or (cap is not None and not .35<=cap<=.8):
        raise ValueError('bounded episode count and .35..0.8 cap required')
    try:goal_region_radius=float(goal_region_radius)
    except (TypeError,ValueError,OverflowError) as exc:raise ValueError('goal region radius must be in [0,.25]') from exc
    if not np.isfinite(goal_region_radius) or not 0<=goal_region_radius<=.25:raise ValueError('goal region radius must be in [0,.25]')
    if not .1<=angular_scale<=2.:raise ValueError('angular scale must be .1..2 rad/s')
    if preserve_roll_pitch and not preserve_vertical:raise ValueError('angular experiment requires --preserve-vertical')
    if isinstance(physics_substeps,bool) or not isinstance(physics_substeps,int) or not 1<=physics_substeps<=10:
        raise ValueError('bounded 1..10 physics substeps required')
    project=Path(project).resolve(strict=True);sys.path.insert(0,str(project))
    worker_path=Path(worker_onnx).resolve(strict=True) if worker_onnx else project/'checkpoints_isaac/c26_ppo_final.onnx'
    spec=importlib.util.spec_from_file_location('c26_eval_reference',project/'eval_hier.py')
    reference=importlib.util.module_from_spec(spec);spec.loader.exec_module(reference)
    import torch
    from env.parallel_nav_env import ParallelNavEnv
    from env.hierarchical_nav_env import HierarchicalNavEnv
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);torch.set_num_threads(2)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    raw=ParallelNavEnv(num_envs=1,num_rays=60,max_range=10.,dt=.05,max_steps=750,
                       goal_range=.5,difficulty=0.,env_spacing=15.,headless=True,
                       angular_scale=angular_scale,
                       collision_done_dist=.08,collision_penalty_dist=.25,
                       cmd_delay_max_steps=2,vel_noise_scale=.05)
    raw._obs_norm['pos']=5.;raw._obs_norm['goal']=5.
    raw._done_stats={'arrived':0,'collision':0,'stuck':0,'timeout':0,'total':0}
    if correct_pose and filter_self:
        from navigation_optimization.runtime import install_runtime
        install_runtime(raw,correct_pose=True,strict_attitude=strict_attitude,slew_delta=slew_delta,preserve_vertical=preserve_vertical,preserve_roll_pitch=preserve_roll_pitch,physics_substeps=physics_substeps,single_physics_scene=single_physics_scene)
    else:
        if single_physics_scene:
            from navigation_optimization.single_scene import install_single_scene
            install_single_scene(raw)
        if physics_substeps>1:
            from navigation_optimization.physics_substeps import install_physics_substeps
            install_physics_substeps(raw,physics_substeps)
        if preserve_vertical:
            from navigation_optimization.vertical_dynamics import install_vertical_dynamics
            install_vertical_dynamics(raw,preserve_roll_pitch=preserve_roll_pitch)
        from navigation_optimization.domain_randomization import install_stable_mass
        from navigation_optimization.joint_reset import install_joint_reset
        install_stable_mass(raw);install_joint_reset(raw)
    if clearance_guard:
        from navigation_optimization.clearance_guard import install_clearance_guard
        from navigation_optimization.tilt_supervisor import install_tilt_supervisor
        install_clearance_guard(raw)
        install_tilt_supervisor(raw)
    if suite=='near-path':
        from navigation_optimization.scenarios import install_near_path_layout
        install_near_path_layout(raw)
    elif suite!='full':raise ValueError('unknown scenario suite')
    if correct_pose and not filter_self:
        from navigation_optimization.pose_contract import install_pose_contract
        install_pose_contract(raw)
    if filter_self and not correct_pose:
        from navigation_optimization.lidar_self_filter import install_self_filtered_lidar
        install_self_filtered_lidar(raw)
    if slew_delta is not None and not (correct_pose and filter_self):
        from navigation_optimization.slew_limit import install_slew_limit
        install_slew_limit(raw,slew_delta)
    if strict_attitude and not (correct_pose and filter_self):
        from navigation_optimization.attitude_gate import install_attitude_gate
        install_attitude_gate(raw)
    env=HierarchicalNavEnv(base_env=raw,worker_ckpt_path=str(project/'checkpoints_isaac/c26_ppo_v2_curriculum.pt'),
                           subgoal_interval=45,subgoal_scale=.4,device=device,
                           max_reliable_subgoal_distance=cap,mid_subgoal_k_max=40,
                           worker_recenter_observation=True)
    env.worker=reference.OnnxWorker(str(worker_path),device)
    from navigation_optimization.planner_guidance import PlannerBlocked
    if planner_guidance:
        from navigation_optimization.planner_guidance import install_planner_guidance
        install_planner_guidance(env,visible_lookahead=visible_lookahead,goal_region_radius=goal_region_radius)
    manager=reference.OnnxManager(str(project/'checkpoints_isaac/manager_ppo_actor.onnx'),device)
    # Avoid default ORT core oversubscription; inference outputs are unchanged.
    import onnxruntime as ort
    options=ort.SessionOptions();options.intra_op_num_threads=2;options.inter_op_num_threads=1
    env.worker.sess=ort.InferenceSession(str(worker_path),sess_options=options,providers=['CPUExecutionProvider'])
    manager.sess=ort.InferenceSession(str(project/'checkpoints_isaac/manager_ppo_actor.onnx'),sess_options=options,providers=['CPUExecutionProvider'])
    mass_attribute=raw.robots[0].prim.GetAttribute('physics:mass')
    nominal_mass=mass_attribute.Get() if mass_attribute and mass_attribute.HasValue() else None
    output.parent.mkdir(parents=True,exist_ok=True)
    records=[];tracking={'case_id':None,'steps':0,'active':False,'max_tilt':0.};base_step=raw.step
    from navigation_optimization.pose_contract import rpy_wxyz,qualified_result
    world_step=raw.world.step;frames=[]
    def physics_step(*args,**kwargs):
        result=world_step(*args,**kwargs)
        if tracking['active']:
            frames.append(observed_frame(raw))
        return result
    raw.world.step=physics_step
    with trace_path.open('x',encoding='utf-8') as trace:
        def step(action,**kwargs):
            frames.clear()
            result=base_step(action,**kwargs);tracking['steps']+=1
            frame=frames[0] if frames else None
            if frame:tracking['max_tilt']=max(tracking['max_tilt'],float('inf') if frame['invalid_substep_pose'] else frame['max_substep_tilt_degrees'])
            observation=result[4]['terminal_observation'][0].detach().cpu().numpy()
            done=bool((result[2]+result[3]).any().item())
            if tracking['steps']%5==0 or done:
                row={'case_id':tracking['case_id'],'step':tracking['steps'],
                     'pose':observation[60:63].tolist(),'minimum_ray_m':float(observation[:60].min()),
                     'action':action_values(action),'done':done,'physical_pose':frame}
                trace.write(json.dumps(row)+'\n')
            return result
        raw.step=step
        for stage_index,(difficulty,gmin,gmax,label) in enumerate(reference.evaluation_configs('full')):
            raw.difficulty=difficulty;raw.set_goal_range(gmin,gmax)
            for index in range(episodes):
                case_id=f'{seed}:{stage_index}:{index}'
                tracking.update(case_id=case_id,steps=0,active=False,max_tilt=0.)
                obs,_=reset_episode(raw,env,episode_seed(seed,stage_index,index),mass_attribute,nominal_mass)
                manager.reset_hidden()
                scenario={'episode_seed':episode_seed(seed,stage_index,index),'difficulty':difficulty,
                          'suite':suite,
                          'goal_range_m':[gmin,gmax],'goal':raw.goals.detach().cpu().numpy()[0].tolist(),
                          'obstacles':[[float(v) for v in obstacle] for obstacle in raw.obstacles[0]],
                          'command_delay_steps':int(raw._cmd_delay_len[0]),
                          'nominal_mass_kg':nominal_mass,
                          'episode_mass_kg':mass_attribute.Get() if nominal_mass is not None else None}
                scenario_hash=hashlib.sha256(json.dumps(scenario,sort_keys=True).encode()).hexdigest()
                before=dict(raw._done_stats);done=False;blocked=False
                tracking['active']=True
                with torch.no_grad():
                    for _ in range(1000):
                        action=manager(obs.to(device))
                        try:obs,_,term,trunc,_=env.step(action)
                        except PlannerBlocked:blocked=True;break
                        if (term+trunc).any().item():done=True;break
                after=raw._done_stats;flags={k:int(after.get(k,0)-before.get(k,0)) for k in ['arrived','collision','stuck','timeout','unstable']}
                result='planner_blocked' if blocked else terminal_reason(flags) if done else 'timeout'
                raw_result=result;result=qualified_result(result,tracking['max_tilt'])
                record={'case_id':case_id,'stage':label,'scenario_sha256':scenario_hash,'scenario':scenario,
                        'result':result,'raw_result':raw_result,'max_tilt_degrees':tracking['max_tilt'] if np.isfinite(tracking['max_tilt']) else None,
                        'invalid_physics_pose':not bool(np.isfinite(tracking['max_tilt'])),
                        'raw_terminal_flags':flags,'physical_steps':tracking['steps']}
                records.append(record)
                print(f'{label} case={index+1}/{episodes} result={result} steps={tracking["steps"]}',flush=True)
    env.close()
    report={'seed':seed,'subgoal_cap_m':cap,'goal_region_radius_m':goal_region_radius,'num_envs':1,'episodes_per_stage':episodes,
            'correct_pose':correct_pose,'attitude_qualification_limit_degrees':20.,
            'suite':suite,
            'slew_delta':slew_delta,
            'strict_attitude':strict_attitude,'worker_model_path':str(worker_path),
            'authored_joint_reset':True,
            'planner_guidance':planner_guidance,
            'visible_lookahead':visible_lookahead,
            'angular_scale':angular_scale,
            'vertical_dynamics':getattr(raw,'_vertical_dynamics_installed',False),
            'roll_pitch_dynamics':getattr(raw,'_roll_pitch_dynamics_installed',False),
            'physics_substeps':physics_substeps,'physics_dt_seconds':raw.dt/physics_substeps,
            'single_physics_scene':getattr(raw,'_single_scene_installed',False),'physics_scene_stats':getattr(raw,'_single_scene_stats',None),
            'clearance_guard':clearance_guard,'clearance_guard_stats':getattr(raw,'_clearance_guard_stats',None),
            'tilt_supervisor_stats':getattr(raw,'_tilt_supervisor_stats',None),
            'lidar_self_filter':filter_self,'lidar_filter_stats':getattr(raw,'_lidar_filter_stats',None),
            'models':{path.name:hashlib.sha256(path.read_bytes()).hexdigest()
                      for path in [worker_path,project/'checkpoints_isaac/manager_ppo_actor.onnx']},
            'summary':stats(records),'cases':records,'scope':'episode-seeded single-env Isaac simulation only'}
    output.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report['summary']),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--project-root',required=True)
    parser.add_argument('--output',required=True);parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--episodes',type=int,default=16);parser.add_argument('--subgoal-cap',type=float)
    parser.add_argument('--filter-self',action='store_true')
    parser.add_argument('--correct-pose',action='store_true')
    parser.add_argument('--suite',choices=['full','near-path'],default='full')
    parser.add_argument('--slew-delta',type=float)
    parser.add_argument('--worker-onnx');parser.add_argument('--strict-attitude',action='store_true')
    parser.add_argument('--planner-guidance',action='store_true')
    parser.add_argument('--angular-scale',type=float,default=2.)
    parser.add_argument('--clearance-guard',action='store_true')
    parser.add_argument('--preserve-vertical',action='store_true',help='experimental physics ablation; not accepted default')
    parser.add_argument('--preserve-roll-pitch',action='store_true',help='experimental natural angular response, requires --preserve-vertical')
    parser.add_argument('--physics-substeps',type=int,default=1,help='experimental headless physics resolution, preserves control period')
    parser.add_argument('--visible-lookahead',action='store_true',help='experimental longest visible safe path prefix')
    parser.add_argument('--goal-region-radius',type=float,default=0.0)
    parser.add_argument('--single-physics-scene',action='store_true',help='session-only inactive empty unreferenced duplicate scenes')
    args=parser.parse_args();run(args.project_root,args.output,args.seed,args.episodes,args.subgoal_cap,args.filter_self,args.correct_pose,args.suite,args.slew_delta,args.worker_onnx,args.strict_attitude,args.planner_guidance,args.angular_scale,args.clearance_guard,args.preserve_vertical,args.preserve_roll_pitch,args.physics_substeps,args.visible_lookahead,args.single_physics_scene,args.goal_region_radius)


if __name__=='__main__':main()
