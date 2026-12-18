"""Phased reward functions for separate NAV and MANIP training."""

import numpy as np

# ====== Phase 1: Navigation ======
NAV_DIST = -0.01       # grounding -- prevents critic Q-explosion via per-step signal
NAV_PROGRESS = 2.0     # increased from 2.0 -- stronger progress signal
NAV_ARRIVAL = 10.0      # arrival bonus
NAV_ENERGY_PENALTY = -0.0001
NAV_TIME_PENALTY = -0.01  # time penalty
NAV_DEPTH_EXPLORE = 0.005
NAV_PROXIMITY_THRESHOLD = 0.5

# ====== Phase 2: Manipulation ======
MANIP_DIST_LINEAR = -0.03
MANIP_DIST_NONLINEAR = 0.3
MANIP_DIST_OFFSET = 0.15
MANIP_PROGRESS = 0.3
MANIP_ORIENT_WEIGHT = 0.15
MANIP_ARRIVAL = 1.5
GRASP_BONUS = 10.0
LIFT_BONUS = 50.0
MANIP_SMOOTH_PENALTY = -0.0005
MANIP_TIME_PENALTY = -0.005
OOB_PENALTY = -10.0
GRASP_DIST_THRESHOLD = 0.15

_EPSILON = 1e-8


# ====== Phase 1: Navigation Reward ======

def reset_nav_episode():
    return {"_nav_arrived": False, "_prev_nav_dist": None}


def compute_nav_reward(chassis_pos, target_pos, action_3d, *,
                       nav_dist, arrived, depth_image=None, state=None):
    if state is None:
        state = reset_nav_episode()
    r = 0.0
    info = {"nav_dist": nav_dist}

    r += NAV_DIST * nav_dist
    if state["_prev_nav_dist"] is not None:
        delta = state["_prev_nav_dist"] - nav_dist
        r += NAV_PROGRESS * delta
    state["_prev_nav_dist"] = nav_dist

    if arrived and not state["_nav_arrived"]:
        r += NAV_ARRIVAL
        state["_nav_arrived"] = True
        info["nav_arrived"] = True

    r += NAV_ENERGY_PENALTY * float(np.sum(np.abs(action_3d)))
    r += NAV_TIME_PENALTY

    if depth_image is not None:
        valid = depth_image[(depth_image > 0.01) & (depth_image < 10.0)]
        if valid.size > 0:
            r += NAV_DEPTH_EXPLORE * float(np.var(valid))

    info["reward"] = r
    return float(r), info


# ====== Phase 2: Manipulation Reward ======

def reset_manip_episode():
    return {"_manip_arrived": False, "_prev_manip_dist": None,
            "_grasped": False, "_lifted": False}


def compute_manip_reward(ee_pos, target_pos, arm_action, *,
                         target_lifted, target_grasped, target_oob,
                         depth_image=None, state=None, ee_orient=None):
    if state is None:
        state = reset_manip_episode()
    r = 0.0
    info = {}

    manip_dist = float(np.linalg.norm(target_pos - ee_pos))
    info["manip_dist"] = manip_dist

    r += MANIP_DIST_LINEAR * manip_dist + MANIP_DIST_NONLINEAR / (manip_dist + MANIP_DIST_OFFSET)

    if state["_prev_manip_dist"] is not None:
        delta = state["_prev_manip_dist"] - manip_dist
        r += MANIP_PROGRESS * delta
    state["_prev_manip_dist"] = manip_dist

    if ee_orient is not None:
        to_target = target_pos - ee_pos
        target_dir = to_target / (manip_dist + _EPSILON)
        cos_theta = float(np.dot(ee_orient, target_dir))
        r += MANIP_ORIENT_WEIGHT * max(0.0, cos_theta) ** 2
        info["orient_cos"] = cos_theta

    if manip_dist < GRASP_DIST_THRESHOLD and not state["_manip_arrived"]:
        r += MANIP_ARRIVAL
        state["_manip_arrived"] = True
        info["manip_arrived"] = True

    r += MANIP_SMOOTH_PENALTY * float(np.sum(np.square(arm_action[:6])))

    if target_grasped and not state["_grasped"]:
        r += GRASP_BONUS
        state["_grasped"] = True
        info["grasped"] = True
    if target_lifted and not state["_lifted"]:
        r += LIFT_BONUS
        state["_lifted"] = True
        info["lifted"] = True

    r += MANIP_TIME_PENALTY
    if target_oob:
        r += OOB_PENALTY

    if depth_image is not None:
        valid = depth_image[(depth_image > 0.01) & (depth_image < 10.0)]
        if valid.size > 0:
            r += 0.005 * float(np.var(valid))

    done = target_grasped or target_oob
    info["reward"] = r
    return float(r), done, info
