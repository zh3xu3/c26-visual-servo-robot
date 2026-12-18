"""Explicit integration shared by offline training and evaluation."""
from pathlib import Path
import sys


def install_runtime(raw,correct_pose=True,strict_attitude=False,slew_delta=None,preserve_vertical=False,preserve_roll_pitch=False,physics_substeps=1,single_physics_scene=False):
    if preserve_roll_pitch and not preserve_vertical:raise ValueError('angular experiment requires preserved vertical dynamics')
    if isinstance(physics_substeps,bool) or not isinstance(physics_substeps,int) or not 1<=physics_substeps<=10:
        raise ValueError('physics substeps must be an integer from 1 through 10')
    if raw.num_rays!=60 or raw.max_range!=10.:raise ValueError('current worker requires 60 rays, 10m range')
    from navigation_optimization.domain_randomization import install_stable_mass
    from navigation_optimization.pose_contract import install_pose_contract
    from navigation_optimization.lidar_self_filter import install_self_filtered_lidar
    from navigation_optimization.joint_reset import install_joint_reset
    raw._obs_norm['pos']=5.;raw._obs_norm['goal']=5.
    if single_physics_scene:
        from navigation_optimization.single_scene import install_single_scene
        install_single_scene(raw)
    if physics_substeps>1:
        from navigation_optimization.physics_substeps import install_physics_substeps
        install_physics_substeps(raw,physics_substeps)
    if preserve_vertical:
        from navigation_optimization.vertical_dynamics import install_vertical_dynamics
        if preserve_roll_pitch:install_vertical_dynamics(raw,preserve_roll_pitch=True)
        else:install_vertical_dynamics(raw)
    install_stable_mass(raw)
    install_joint_reset(raw)
    if correct_pose:install_pose_contract(raw)
    install_self_filtered_lidar(raw)
    if slew_delta is not None:
        from navigation_optimization.slew_limit import install_slew_limit
        install_slew_limit(raw,slew_delta)
    if strict_attitude:
        from navigation_optimization.attitude_gate import install_attitude_gate
        install_attitude_gate(raw)
    return raw


def make_environment(project,num_envs=1,max_steps=750,strict_attitude=False):
    project=Path(project).resolve(strict=True);sys.path.insert(0,str(project))
    from env.parallel_nav_env import ParallelNavEnv
    import inspect
    if Path(inspect.getfile(ParallelNavEnv)).resolve()!=project/'env/parallel_nav_env.py':
        raise ValueError('wrong source environment imported')
    raw=ParallelNavEnv(num_envs=num_envs,num_rays=60,max_range=10.,dt=.05,max_steps=max_steps,
        goal_range=.5,difficulty=0.,env_spacing=15.,headless=True,
        collision_done_dist=.08,collision_penalty_dist=.25,cmd_delay_max_steps=2,vel_noise_scale=.05)
    return install_runtime(raw,strict_attitude=strict_attitude)
