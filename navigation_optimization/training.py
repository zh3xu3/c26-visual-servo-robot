"""Bounded PPO trial on corrected simulation, exported without replacing source weights."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np


def validate_budget(steps,rollout):
    if not 1<=rollout<=512 or not rollout<=steps<=4096 or steps%rollout:
        raise ValueError('bounded complete rollouts required')
    return steps//rollout


def prepare_output(path):
    path=Path(path)
    if path.exists():raise FileExistsError(path)
    path.mkdir(parents=True)
    return path


def transition_columns(values,num_envs):
    if any(value.numel()!=num_envs for value in values):raise ValueError('one scalar per environment required')
    return [value.reshape(num_envs,1) for value in values]


def run(project,output,steps=1024,rollout=128,seed=20261020):
    updates=validate_budget(steps,rollout);output=prepare_output(output)
    project=Path(project).resolve(strict=True);sys.path.insert(0,str(project))
    import torch
    torch.set_num_threads(2);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    from navigation_optimization.runtime import make_environment
    from models.lidar_nav_models import LidarNavActor,LidarNavVCritic
    from skrl.agents.torch.ppo import PPO,PPO_CFG
    from skrl.memories.torch import RandomMemory
    raw=make_environment(project,num_envs=4,max_steps=250,strict_attitude=True)
    raw._rng=np.random.default_rng(seed);raw.difficulty=.4;raw.set_goal_range(.35,1.)
    device=raw.device
    actor=LidarNavActor(raw.single_observation_space,raw.single_action_space,device=device,num_rays=60,proprio_dim=10).to(device)
    critic=LidarNavVCritic(raw.single_observation_space,raw.single_action_space,device=device,num_rays=60,proprio_dim=10).to(device)
    source=project/'checkpoints_isaac/c26_ppo_v2_curriculum.pt'
    checkpoint=torch.load(source,map_location=device,weights_only=True)
    actor.load_state_dict(checkpoint['policy'],strict=True);critic.load_state_dict(checkpoint['value'],strict=True)
    with torch.no_grad():actor.log_std_parameter.fill_(float(np.log(.2)))
    actor.log_std_parameter.requires_grad_(False)
    before={name:value.detach().cpu().clone() for name,value in actor.state_dict().items() if name!='log_std_parameter'}
    cfg=PPO_CFG(rollouts=rollout,learning_epochs=2,mini_batches=2,learning_rate=1e-5,
        entropy_loss_scale=.005,value_loss_scale=.5,value_clip=.2,
        experiment={'directory':str(output/'logs'),'write_interval':0,'checkpoint_interval':0,'wandb':False})
    memory=RandomMemory(memory_size=rollout,num_envs=4,device=device)
    agent=PPO(models={'policy':actor,'value':critic},memory=memory,cfg=cfg,
        observation_space=raw.single_observation_space,action_space=raw.single_action_space,device=device)
    agent.init();agent.enable_training_mode(True)
    actual_updates=[0];original_update=agent.update
    def update(*args,**kwargs):
        result=original_update(*args,**kwargs);actual_updates[0]+=1;return result
    agent.update=update
    obs,_=raw.reset();real_samples=[]
    for step in range(steps):
        agent.pre_interaction(timestep=step,timesteps=steps)
        with torch.no_grad():
            actions,_=agent.act(obs,states=obs,timestep=step,timesteps=steps)
            next_obs,rewards,terminated,truncated,info=raw.step(actions)
            if len(real_samples)<16:real_samples.append(info['terminal_observation'].detach().cpu().numpy())
            if not torch.isfinite(next_obs).all() or not torch.isfinite(rewards).all():raise ValueError('nonfinite training transition')
            rewards,terminated,truncated=transition_columns([rewards,terminated,truncated],4)
            agent.record_transition(observations=obs,states=obs,actions=actions,rewards=rewards,
                next_observations=next_obs,next_states=next_obs,terminated=terminated,truncated=truncated,
                infos=info,timestep=step,timesteps=steps)
        agent.post_interaction(timestep=step,timesteps=steps);obs=next_obs
        if (step+1)%rollout==0:print(f'PPO update {(step+1)//rollout}/{updates}',flush=True)
    delta=max(float((value.detach().cpu()-before[name]).abs().max()) for name,value in actor.state_dict().items() if name in before)
    if actual_updates[0]!=updates or not delta>0 or not all(torch.isfinite(p).all() for p in actor.parameters()):raise ValueError('no complete finite policy update')
    checkpoint_path=output/'worker-trial.pt'
    torch.save({'policy':actor.state_dict(),'value':critic.state_dict(),'metadata':{'steps':steps,'seed':seed,'correct_pose':True,'pos_scale':5.,'goal_scale':5.}},checkpoint_path)
    import export_onnx
    export_onnx.POS_SCALE=5.;export_onnx.GOAL_SCALE=5.
    wrapper=export_onnx.ActorWrapperWithNorm(actor.to('cpu').eval()).eval()
    model_path=output/'worker-trial.onnx'
    torch.onnx.export(wrapper,torch.zeros((1,70)),str(model_path),input_names=['observation'],output_names=['action'],
        dynamic_axes={'observation':{0:'batch'},'action':{0:'batch'}},opset_version=17,dynamo=False)
    import onnx,onnxruntime as ort
    onnx.checker.check_model(onnx.load(str(model_path)))
    options=ort.SessionOptions();options.intra_op_num_threads=2
    session=ort.InferenceSession(str(model_path),sess_options=options,providers=['CPUExecutionProvider'])
    samples=np.concatenate(real_samples).astype(np.float32)
    with torch.no_grad():expected=wrapper(torch.from_numpy(samples)).numpy()
    actual=session.run(None,{'observation':samples})[0];error=float(np.max(np.abs(expected-actual)))
    if not np.isfinite(actual).all() or error>1e-5:raise ValueError('export parity failed')
    report={'steps':steps,'transitions':steps*4,'ppo_updates':actual_updates[0],'seed':seed,'learning_rate':1e-5,
        'policy_max_parameter_delta':delta,'real_parity_samples':len(samples),'onnx_max_error':error,
        'source_checkpoint_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
        'trial_sha256':hashlib.sha256(model_path.read_bytes()).hexdigest(),'terminal_counters':raw._done_stats,
        'scope':'bounded trial, not accepted model; must pass paired closed-loop evaluation'}
    (output/'training-report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report),flush=True);raw.close()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project-root',required=True);p.add_argument('--output',required=True)
    p.add_argument('--steps',type=int,default=1024);p.add_argument('--rollout',type=int,default=128);p.add_argument('--seed',type=int,default=20261020)
    a=p.parse_args();run(a.project_root,a.output,a.steps,a.rollout,a.seed)


if __name__=='__main__':main()
