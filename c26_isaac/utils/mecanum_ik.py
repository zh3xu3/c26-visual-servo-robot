"""Standalone mecanum inverse/forward kinematics."""
import numpy as np


def mecanum_ik(vx, vy, omega, Lx=0.200, Ly=0.155, r=0.04):
    """Convert chassis cmd_vel to wheel angular velocities."""
    L_sum = Lx + Ly
    w_fl = (vx - vy - L_sum * omega) / r
    w_fr = (vx + vy + L_sum * omega) / r
    w_rl = (vx + vy - L_sum * omega) / r
    w_rr = (vx - vy + L_sum * omega) / r
    return np.array([w_fl, w_fr, w_rl, w_rr])


def mecanum_fk(w_fl, w_fr, w_rl, w_rr, Lx=0.200, Ly=0.155, r=0.04):
    """Convert wheel angular velocities to chassis cmd_vel."""
    vx = (w_fl + w_fr + w_rl + w_rr) * r / 4.0
    vy = (-w_fl + w_fr + w_rl - w_rr) * r / 4.0
    L_sum = Lx + Ly
    omega = (-w_fl + w_fr - w_rl + w_rr) * r / (4.0 * L_sum)
    return np.array([vx, vy, omega])
