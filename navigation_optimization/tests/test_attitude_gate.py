from types import SimpleNamespace
import importlib
import torch


def api():return importlib.import_module('navigation_optimization.attitude_gate')


def raw(quaternion,arrived):
    env=SimpleNamespace(robots=[SimpleNamespace(get_world_pose=lambda:([0,0,.06],quaternion))],
        device=torch.device('cpu'),num_rays=60,reward_coeff={'arrival_threshold':.25,'arrival_bonus':200.},
        _done_stats={'arrived':0,'collision':0,'stuck':0,'timeout':0,'total':0})
    def done(obs):
        env._done_stats['arrived']+=int(arrived);env._done_stats['total']+=int(arrived)
        return torch.tensor([float(arrived)]),torch.zeros(1),torch.tensor([float(arrived)])
    env._get_dones_batch=done;env._get_reward_batch=lambda obs,actions:torch.tensor([200.])
    return env


def test_tipped_goal_cannot_receive_arrival_bonus_or_success_flag():
    env=raw([0,1,0,0],True);api().install_attitude_gate(env)
    obs=torch.zeros((1,70));obs[0,68]=.1
    assert env._get_reward_batch(obs,None).item()<0
    term,trunc,arrived=env._get_dones_batch(obs)
    assert term.item()==1 and arrived.item()==0
    assert env._done_stats['arrived']==0 and env._done_stats['total']==1
    assert env._done_stats['unstable']==1


def test_tipping_before_goal_terminates_once_as_failure():
    env=raw([0,1,0,0],False);api().install_attitude_gate(env)
    term,_,_=env._get_dones_batch(torch.zeros((1,70)))
    assert term.item()==1 and env._done_stats['total']==1


def test_stable_goal_keeps_original_success_reward():
    env=raw([1,0,0,0],True);api().install_attitude_gate(env)
    obs=torch.zeros((1,70))
    assert env._get_reward_batch(obs,None).item()==200
    assert env._get_dones_batch(obs)[2].item()==1


def test_intermediate_substep_tipping_rejects_stable_final_pose_goal():
    env=raw([1,0,0,0],True);env._physics_substep_peaks=[35.]
    api().install_attitude_gate(env);obs=torch.zeros((1,70));obs[0,68]=.1
    assert env._get_reward_batch(obs,None).item()<0
    assert env._get_dones_batch(obs)[2].item()==0
