#!/usr/bin/env python3
"""Test expert controller logic in simple simulation (no Isaac Sim)."""
import math
import numpy as np


NUM_RAYS = 60
PROPRIO_DIM = 9


def expert_controller(obs, num_rays=NUM_RAYS):
    """Rule-based expert: go to goal, avoid obstacles."""
    lidar = obs[:num_rays]
    yaw = obs[num_rays + 2]
    goal_dx = obs[num_rays + 6]
    goal_dy = obs[num_rays + 7]
    goal_dist = obs[num_rays + 8]

    # Goal direction in world frame
    goal_yaw = math.atan2(goal_dy, goal_dx)
    yaw_err = goal_yaw - yaw
    yaw_err = math.atan2(math.sin(yaw_err), math.cos(yaw_err))

    # Speed
    speed = min(1.0, goal_dist / 0.3)

    # Velocity in WORLD frame
    vx = math.cos(goal_yaw) * speed
    vy = math.sin(goal_yaw) * speed
    omega = max(-1.0, min(1.0, yaw_err * 2.0))

    return np.array([vx, vy, omega], dtype=np.float32)


def simple_sim():
    """Simple 2D simulation to test expert controller."""
    # Robot state
    x, y, yaw = 0.0, 0.0, 0.0
    dt = 0.05

    # Goal at 0.4m in different directions
    goals = [
        (0.4, 0.0),    # right
        (0.0, 0.4),    # up
        (-0.4, 0.0),   # left
        (0.0, -0.4),   # down
    ]

    for goal_x, goal_y in goals:
        print(f"\n=== Goal at ({goal_x}, {goal_y}) ===")
        x, y, yaw = 0.0, 0.0, 0.0

        for step in range(50):
            # Create observation
            goal_dx = goal_x - x
            goal_dy = goal_y - y
            goal_dist = math.sqrt(goal_dx**2 + goal_dy**2)

            obs = np.zeros(NUM_RAYS + PROPRIO_DIM, dtype=np.float32)
            obs[NUM_RAYS] = x
            obs[NUM_RAYS + 1] = y
            obs[NUM_RAYS + 2] = yaw
            obs[NUM_RAYS + 6] = goal_dx
            obs[NUM_RAYS + 7] = goal_dy
            obs[NUM_RAYS + 8] = goal_dist

            # Get action
            action = expert_controller(obs)

            # Apply action (scaled by 0.3)
            vx = action[0] * 0.3
            vy = action[1] * 0.3
            omega = action[2] * 1.5

            # Update state
            x += vx * dt
            y += vy * dt
            yaw += omega * dt
            yaw = math.atan2(math.sin(yaw), math.cos(yaw))

            if step % 10 == 0:
                print(f"Step {step}: pos=({x:.3f}, {y:.3f}), dist={goal_dist:.3f}, "
                      f"vel=({vx:.3f}, {vy:.3f}), yaw={yaw:.2f}")

            if goal_dist < 0.05:
                print(f"Reached goal at step {step}!")
                break


if __name__ == '__main__':
    simple_sim()
