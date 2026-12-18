"""归一化一致性验证: obs_definition vs parallel_nav_env (训练真相源)。

运行: python tests_obs_consistency.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'env'))

import numpy as np
import obs_definition as obsdef

# 模拟 parallel_nav_env._normalize_obs 的参考实现
def env_normalize_obs(obs, num_rays=60, env_spacing=15.0, max_range=10.0):
    norm = {
        'lidar': max_range,
        'pos': env_spacing * 0.5,
        'yaw': np.pi,
        'vel': 1.5,
        'ang_vel': 3.0,
        'goal': env_spacing * 0.5,
    }
    obs_norm = obs.copy()
    obs_norm[:, :num_rays] = obs[:, :num_rays] / norm['lidar'] * 2.0 - 1.0
    obs_norm[:, num_rays:num_rays+2] = obs[:, num_rays:num_rays+2] / norm['pos']
    obs_norm[:, num_rays+2] = obs[:, num_rays+2] / norm['yaw']
    obs_norm[:, num_rays+3:num_rays+5] = obs[:, num_rays+3:num_rays+5] / norm['vel']
    obs_norm[:, num_rays+5] = obs[:, num_rays+5] / norm['ang_vel']
    obs_norm[:, num_rays+6:num_rays+9] = obs[:, num_rays+6:num_rays+9] / norm['goal']
    return obs_norm

# 随机原始 obs (N, 70): lidar [0,10], pos [-7,7], yaw [-pi,pi], vel [-1.5,1.5],
# wz [-3,3], goal [-7,7], heading [-pi,pi]
rng = np.random.default_rng(42)
obs = np.zeros((8, 70), dtype=np.float32)
obs[:, 0:60] = rng.uniform(0, 10, (8, 60)).astype(np.float32)
obs[:, 60:62] = rng.uniform(-7, 7, (8, 2)).astype(np.float32)
obs[:, 62] = rng.uniform(-np.pi, np.pi, 8).astype(np.float32)
obs[:, 63:65] = rng.uniform(-1.5, 1.5, (8, 2)).astype(np.float32)
obs[:, 65] = rng.uniform(-3, 3, 8).astype(np.float32)
obs[:, 66:69] = rng.uniform(-7, 7, (8, 3)).astype(np.float32)
obs[:, 69] = rng.uniform(-np.pi, np.pi, 8).astype(np.float32)

ref = env_normalize_obs(obs)
got = obsdef.normalize_obs(obs)
err = np.abs(ref - got).max()
print(f'[normalize_obs] max_err = {err:.2e}')
assert err < 1e-6, f'FAIL: {err}'
print('[normalize_obs] PASS — 与训练 env 一致')

# 检查 heading_err 不归一化
assert np.allclose(got[:, 69], obs[:, 69]), 'heading_err 应不归一化'
print('[heading_err] PASS — 原始 rad 未被归一化')

# Manager obs 与 ros2_hierarchical_nav._build_manager_obs 参考实现对比
def ros2_build_manager_obs(lidar, goal_rel, x, y, yaw, vx, vy, wz,
                           subgoal_abs=None, s=5.0):
    gdist = float(np.linalg.norm(goal_rel))
    if gdist < 1e-6:
        goal_dir = np.array([1.0, 0.0], dtype=np.float32)
    else:
        goal_dir = (goal_rel / gdist).astype(np.float32)
    if subgoal_abs is not None:
        subgoal_rel = subgoal_abs - np.array([x, y])
        subgoal_dist = float(np.linalg.norm(subgoal_rel))
        if subgoal_dist < 1e-6:
            subgoal_dir = goal_dir.copy()
        else:
            subgoal_dir = (subgoal_rel / subgoal_dist).astype(np.float32)
    else:
        subgoal_rel = goal_rel.copy()
        subgoal_dist = gdist
        subgoal_dir = goal_dir.copy()
    goal_yaw = np.arctan2(goal_rel[1], goal_rel[0])
    heading_err = np.arctan2(np.sin(goal_yaw - yaw), np.cos(goal_yaw - yaw))

    obs = np.zeros(78, dtype=np.float32)
    obs[0:60] = lidar / 10.0 * 2.0 - 1.0
    obs[60:62] = np.array([x, y]) / s
    obs[62] = yaw / np.pi
    obs[63:65] = np.array([vx, vy]) / 1.5
    obs[65] = wz / 3.0
    obs[66:68] = (goal_rel / s).astype(np.float32)
    obs[68] = gdist / s
    obs[69] = heading_err
    obs[70] = gdist / 10.0
    obs[71:73] = goal_dir
    obs[73] = subgoal_dist / 10.0
    obs[74:76] = subgoal_dir
    obs[76:78] = (goal_rel / s).astype(np.float32)
    return obs

lidar = rng.uniform(0, 10, 60).astype(np.float32)
goal_rel = np.array([1.5, -2.0], dtype=np.float32)
x, y, yaw, vx, vy, wz = 0.3, -0.2, 0.5, 0.1, -0.05, 0.2
ref_mgr = ros2_build_manager_obs(lidar, goal_rel, x, y, yaw, vx, vy, wz)
got_mgr = obsdef.build_manager_obs(lidar, x, y, yaw, vx, vy, wz,
                                   goal_rel, float(np.linalg.norm(goal_rel)), 0.0)
# 计算 heading_err 需要 yaw, 重新构造
from obs_definition import build_manager_obs
goal_yaw = np.arctan2(goal_rel[1], goal_rel[0])
heading_err = np.arctan2(np.sin(goal_yaw - yaw), np.cos(goal_yaw - yaw))
got_mgr = build_manager_obs(lidar, x, y, yaw, vx, vy, wz,
                            goal_rel, float(np.linalg.norm(goal_rel)), heading_err)
err_mgr = np.abs(ref_mgr - got_mgr).max()
print(f'[build_manager_obs] max_err = {err_mgr:.2e}')
assert err_mgr < 1e-6, f'FAIL: {err_mgr}'
print('[build_manager_obs] PASS — 与 ros2_hierarchical_nav 一致')

# Manager 含子目标场景
sg = np.array([0.8, -0.9], dtype=np.float32)
ref_mgr2 = ros2_build_manager_obs(lidar, goal_rel, x, y, yaw, vx, vy, wz, subgoal_abs=np.array([x, y]) + sg)
got_mgr2 = build_manager_obs(lidar, x, y, yaw, vx, vy, wz,
                             goal_rel, float(np.linalg.norm(goal_rel)), heading_err,
                             subgoal_rel=sg, subgoal_dist=float(np.linalg.norm(sg)))
err_mgr2 = np.abs(ref_mgr2 - got_mgr2).max()
print(f'[build_manager_obs+subgoal] max_err = {err_mgr2:.2e}')
assert err_mgr2 < 1e-6, f'FAIL: {err_mgr2}'
print('[build_manager_obs+subgoal] PASS')

print('\n=== ALL PASS ===')
