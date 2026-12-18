from navigation_optimization.runtime import install_runtime
import pytest


def test_experimental_vertical_fix_requires_explicit_opt_in(monkeypatch):
    calls=[]
    modules=['domain_randomization','joint_reset','pose_contract','lidar_self_filter','vertical_dynamics']
    names=['install_stable_mass','install_joint_reset','install_pose_contract','install_self_filtered_lidar','install_vertical_dynamics']
    import importlib
    for module,name in zip(modules,names):
        monkeypatch.setattr(importlib.import_module('navigation_optimization.'+module),name,lambda raw,name=name:calls.append(name))
    class Raw:num_rays=60;max_range=10.;_obs_norm={}
    install_runtime(Raw())
    assert 'install_vertical_dynamics' not in calls
    calls.clear();install_runtime(Raw(),preserve_vertical=True)
    assert 'install_vertical_dynamics' in calls


def test_angular_experiment_cannot_be_silently_ignored_without_vertical():
    class Raw:num_rays=60;max_range=10.;_obs_norm={}
    with pytest.raises(ValueError):install_runtime(Raw(),preserve_roll_pitch=True)


def test_substeps_are_explicit_and_bad_counts_do_not_enter_runtime(monkeypatch):
    import importlib
    calls=[]
    names={'domain_randomization':'install_stable_mass','joint_reset':'install_joint_reset',
           'pose_contract':'install_pose_contract','lidar_self_filter':'install_self_filtered_lidar'}
    for module,name in names.items():monkeypatch.setattr(importlib.import_module('navigation_optimization.'+module),name,lambda env:None)
    monkeypatch.setattr(importlib.import_module('navigation_optimization.physics_substeps'),'install_physics_substeps',lambda env,count:calls.append(count))
    class Raw:num_rays=60;max_range=10.;_obs_norm={}
    install_runtime(Raw());assert calls==[]
    install_runtime(Raw(),physics_substeps=5);assert calls==[5]
    with pytest.raises(ValueError):install_runtime(Raw(),physics_substeps=0)


def test_single_scene_normalization_is_opt_in_and_precedes_substeps(monkeypatch):
    import importlib
    calls=[]
    for module,name in {'domain_randomization':'install_stable_mass','joint_reset':'install_joint_reset',
                        'pose_contract':'install_pose_contract','lidar_self_filter':'install_self_filtered_lidar'}.items():
        monkeypatch.setattr(importlib.import_module('navigation_optimization.'+module),name,lambda env:None)
    monkeypatch.setattr(importlib.import_module('navigation_optimization.single_scene'),'install_single_scene',lambda env:calls.append('scene'))
    monkeypatch.setattr(importlib.import_module('navigation_optimization.physics_substeps'),'install_physics_substeps',lambda env,count:calls.append('substeps'))
    class Raw:num_rays=60;max_range=10.;_obs_norm={}
    install_runtime(Raw());assert calls==[]
    install_runtime(Raw(),single_physics_scene=True,physics_substeps=5)
    assert calls==['scene','substeps']
