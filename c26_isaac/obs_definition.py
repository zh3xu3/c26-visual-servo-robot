"""共享的观测向量定义，确保训练和推理一致。

obs 布局 (70D) — Worker:
  [0:60]   lidar          — 60 rays, 原始距离 (m), 范围 [0, MAX_RANGE]
  [60:62]  x, y           — 机器人位置 (相对 env origin, 原始 m)
  [62]     yaw            — 朝向角 (原始 rad)
  [63:65]  vx, vy         — 线速度 (原始 m/s)
  [65]     wz             — 角速度 (原始 rad/s)
  [66:68]  gdx, gdy, gdist — 目标相对位置和距离 (原始 m)
  [69]     heading_err    — 目标方向偏差 (原始 rad)

归一化必须与 parallel_nav_env._normalize_obs() 完全一致:
  lidar:     obs / 10.0 * 2.0 - 1.0      → [-1, 1]
  pos:       obs / (env_spacing * 0.5)   → [-1, 1]
  yaw:       obs / pi                    → [-1, 1]
  vel:       obs / 1.5                   → [-1, 1]
  ang_vel:   obs / 3.0                   → [-1, 1]
  goal:      obs / (env_spacing * 0.5)   → [-1, 1]
  heading_err: 不归一化 (原始 rad)

注意: env_spacing 训练时取 15.0 (train_ppo) → pos/goal scale = 7.5。
Manager (78D) 归一化与 ros2_hierarchical_nav._build_manager_obs 一致，
基于 hierarchical_nav_env._append_goal_dist (env_spacing=10.0 → scale=5.0)。
"""

import math
import numpy as np

# 导航观测维度
NAV_OBS_DIM = 70
LIDAR_RAYS = 60
MAX_RANGE = 10.0

# 训练环境参数 (与 train_ppo.py / train_manager.py 一致)
WORKER_ENV_SPACING = 15.0   # train_ppo.py env_spacing → pos/goal scale 7.5
MANAGER_ENV_SPACING = 10.0  # train_manager.py env_spacing → pos/goal scale 5.0

# obs 布局
OBS_LAYOUT = {
    "lidar": (0, 60),
    "x": 60,
    "y": 61,
    "yaw": 62,
    "vx": 63,
    "vy": 64,
    "wz": 65,
    "gdx": 66,
    "gdy": 67,
    "gdist": 68,
    "heading_err": 69,
}


def make_obs_norm(env_spacing):
    """构建与 ParallelNavEnv._obs_norm 一致的归一化参数。"""
    return {
        'lidar': MAX_RANGE,
        'pos': env_spacing * 0.5,
        'yaw': math.pi,
        'vel': 1.5,
        'ang_vel': 3.0,
        'goal': env_spacing * 0.5,
    }


# 与训练 env (train_ppo) 一致的默认归一化参数
OBS_NORM = make_obs_norm(WORKER_ENV_SPACING)


def build_nav_obs(lidar, x, y, yaw, vx, vy, wz, gdx, gdy, gdist,
                  heading_err=0.0, out=None):
    """构建导航观测向量 (70D)，全部为原始值，归一化由 ONNX 模型内嵌。

    Args:
        lidar: 60 维激光雷达原始距离 (0-10m)
        x, y, yaw: 机器人位姿 (原始)
        vx, vy, wz: 机器人速度 (原始)
        gdx, gdy, gdist: 目标相对位置和距离 (原始 m)
        heading_err: 目标方向偏差 (原始 rad)
        out: 可选的预分配 buffer

    Returns:
        70 维观测向量
    """
    if out is None:
        out = np.zeros(NAV_OBS_DIM, dtype=np.float32)
    else:
        out[:] = 0.0

    out[0:60] = lidar
    out[60] = x
    out[61] = y
    out[62] = yaw
    out[63] = vx
    out[64] = vy
    out[65] = wz
    out[66] = gdx
    out[67] = gdy
    out[68] = gdist
    out[69] = heading_err

    return out


def normalize_obs(obs, env_spacing=WORKER_ENV_SPACING):
    """归一化观测向量，与 parallel_nav_env._normalize_obs() 完全一致。

    Args:
        obs: (N, 70) 原始观测向量
        env_spacing: 训练环境的 env_spacing (默认 15.0, 与 train_ppo 一致)

    Returns:
        归一化后的观测向量
    """
    n = make_obs_norm(env_spacing)
    obs_norm = obs.copy()
    obs_norm[:, :60] = obs[:, :60] / n['lidar'] * 2.0 - 1.0
    obs_norm[:, 60:62] = obs[:, 60:62] / n['pos']
    obs_norm[:, 62] = obs[:, 62] / n['yaw']
    obs_norm[:, 63:65] = obs[:, 63:65] / n['vel']
    obs_norm[:, 65] = obs[:, 65] / n['ang_vel']
    obs_norm[:, 66:69] = obs[:, 66:69] / n['goal']
    # heading_err 不归一化 (与训练 env 一致)
    return obs_norm


def get_goal_from_obs(obs):
    """从观测向量中提取目标位置。"""
    return obs[OBS_LAYOUT["gdx"]], obs[OBS_LAYOUT["gdy"]]


# ===== Manager 观测 (78D) =====
# 基于 hierarchical_nav_env._append_goal_dist + env._normalize_obs
# (train_manager env_spacing=10.0 → pos/goal scale = 5.0)
# 与 ros2_hierarchical_nav._build_manager_obs 逐字节一致:
#   [0:60]   lidar       — /10*2-1 → [-1,1] (env norm)
#   [60:62]  x, y        — /5.0     (env norm, pos)
#   [62]     yaw         — /pi      (env norm)
#   [63:65]  vx, vy      — /1.5     (env norm, vel)
#   [65]     wz          — /3.0     (env norm, ang_vel)
#   [66:68]  gdx, gdy    — /5.0     (env norm, goal)
#   [68]     gdist       — /5.0     (env norm, goal)
#   [69]     heading_err — 原始 rad (NOT normalized by env)
#   [70]     goal_dist   — /10.0
#   [71:73]  goal_dir    — 单位向量
#   [73]     subgoal_dist — /10.0
#   [74:76]  subgoal_dir — 单位向量
#   [76:78]  waypoint    — (dx,dy) /5.0 (fallback = goal_rel/5.0)

MANAGER_OBS_DIM = 78
MANAGER_GOAL_SCALE = MANAGER_ENV_SPACING * 0.5  # 5.0


def build_manager_obs(lidar, x, y, yaw, vx, vy, wz,
                      goal_rel, gdist, heading_err,
                      subgoal_rel=None, subgoal_dist=None,
                      waypoint=None, out=None):
    """构建 Manager 观测向量 (78D)，归一化烘焙到位。

    与 ros2_hierarchical_nav._build_manager_obs 完全一致，
    并匹配 hierarchical_nav_env._append_goal_dist (env_spacing=10.0)。

    Args:
        lidar: 60 维激光雷达 (原始距离 0-10m)
        x, y, yaw: 机器人位姿 (原始)
        vx, vy, wz: 机器人速度 (原始)
        goal_rel: (gdx, gdy) 目标相对位置 (世界坐标系, 原始 m)
        gdist: 目标距离 (原始 m)
        heading_err: 朝向误差 (原始 rad, 不归一化)
        subgoal_rel: (sdx, sdy) 子目标相对位置 (None=使用goal)
        subgoal_dist: 子目标距离 (None=使用gdist)
        waypoint: (wx, wy) A* 路径点 (None=使用goal_rel)

    Returns:
        78 维观测向量
    """
    if out is None:
        out = np.zeros(MANAGER_OBS_DIM, dtype=np.float32)
    else:
        out[:] = 0.0

    gdx, gdy = goal_rel
    s = MANAGER_GOAL_SCALE

    if subgoal_rel is not None:
        sdx, sdy = subgoal_rel
    else:
        sdx, sdy = gdx, gdy
    sd = subgoal_dist if subgoal_dist is not None else gdist

    if waypoint is not None:
        wx, wy = waypoint
    else:
        wx, wy = gdx, gdy

    # lidar + proprio (归一化, 与 env._normalize_obs 一致)
    out[0:60] = lidar / 10.0 * 2.0 - 1.0
    out[60] = x / s
    out[61] = y / s
    out[62] = yaw / math.pi
    out[63] = vx / 1.5
    out[64] = vy / 1.5
    out[65] = wz / 3.0

    # goal (env norm)
    out[66] = gdx / s
    out[67] = gdy / s
    out[68] = gdist / s

    # heading_err 原始 (不归一化)
    out[69] = heading_err

    # goal_dist + goal_dir
    out[70] = gdist / 10.0
    gnorm = gdist + 1e-6
    out[71] = gdx / gnorm
    out[72] = gdy / gnorm

    # subgoal_dist + subgoal_dir
    out[73] = sd / 10.0
    snorm = sd + 1e-6
    out[74] = sdx / snorm
    out[75] = sdy / snorm

    # waypoint (fallback = goal_rel)
    out[76] = wx / s
    out[77] = wy / s

    return out
