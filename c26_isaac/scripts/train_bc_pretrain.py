#!/usr/bin/env python3
"""Behavior Cloning pretrain: synthetic demos + rule-based expert controller."""
import os
import sys
import math
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

NUM_RAYS = 60
PROPRIO_DIM = 10  # pos(2) + yaw(1) + vel(3) + goal(3) + heading_err(1)
OBS_DIM = NUM_RAYS + PROPRIO_DIM
ACTION_DIM = 3
NUM_DEMOS = 20000  # increased from 10000
BC_EPOCHS = 500    # increased from 300
BATCH_SIZE = 256
LR = 1e-3


def generate_synthetic_lidar(rng, num_rays=NUM_RAYS):
    """Generate realistic LiDAR: mostly open, some obstacles."""
    scan = rng.uniform(3.0, 8.0, size=num_rays).astype(np.float32)
    # Add 0-3 random obstacles at random angles
    num_obs = rng.integers(0, 4)
    for _ in range(num_obs):
        center = rng.integers(0, num_rays)
        width = rng.integers(3, 10)
        dist = rng.uniform(0.3, 2.0)
        for j in range(width):
            idx = (center + j - width // 2) % num_rays
            scan[idx] = min(scan[idx], dist)
    return scan


def expert_controller(obs, num_rays=NUM_RAYS):
    """Rule-based expert: go to goal aggressively, avoid obstacles.

    Returns action in [-1, 1]^3 (world frame velocity commands).
    Environment scales by 1.5 for linear and 3.0 for angular velocity.
    """
    lidar = obs[:num_rays]
    yaw = obs[num_rays + 2]
    goal_dx = obs[num_rays + 6]
    goal_dy = obs[num_rays + 7]
    goal_dist = obs[num_rays + 8]

    # Goal direction in world frame
    goal_yaw = math.atan2(goal_dy, goal_dx)
    yaw_err = goal_yaw - yaw
    # Wrap to [-pi, pi]
    yaw_err = math.atan2(math.sin(yaw_err), math.cos(yaw_err))

    # Speed: more aggressive - always move at good speed
    # At 1.5x scaling, action=1.0 gives 1.5 m/s
    # We want ~1.0-1.2 m/s for decisive movement
    speed = min(1.0, 0.5 + goal_dist * 0.8)  # faster for longer distances

    # Velocity in WORLD frame (not local frame!)
    vx = math.cos(goal_yaw) * speed
    vy = math.sin(goal_yaw) * speed

    # Angular velocity to align heading (scaled by 3.0 in env)
    omega = max(-0.8, min(0.8, yaw_err * 2.0))  # faster turning

    # Obstacle avoidance: check front sector
    front_half = num_rays // 6  # ~30 degrees each side
    center = num_rays // 2
    front = []
    for j in range(-front_half, front_half + 1):
        front.append(lidar[(center + j) % num_rays])
    min_front = min(front)

    if min_front < 0.5:  # closer threshold for avoidance
        # Compare left vs right to choose turn direction
        left_sector = lidar[num_rays * 2 // 3:]
        right_sector = lidar[:num_rays // 3]
        left_mean = np.mean(left_sector)
        right_mean = np.mean(right_sector)

        if left_mean > right_mean:
            omega = 0.6
        else:
            omega = -0.6
        vx *= 0.4  # slow down but don't stop
        vy *= 0.4

    return np.array([vx, vy, omega], dtype=np.float32)


def generate_demos(num_demos=NUM_DEMOS, num_rays=NUM_RAYS):
    """Generate synthetic (obs, action) pairs with balanced distance distribution."""
    rng = np.random.default_rng(42)
    observations = np.zeros((num_demos, num_rays + PROPRIO_DIM), dtype=np.float32)
    actions = np.zeros((num_demos, ACTION_DIM), dtype=np.float32)

    # Define distance buckets for balanced sampling (focus on medium distances)
    distance_buckets = [
        (0.15, 0.3, 0.15),    # 15% short distance
        (0.3, 0.4, 0.35),     # 35% medium distance (increased)
        (0.4, 0.6, 0.25),     # 25% medium-long distance
        (0.6, 1.0, 0.15),     # 15% long distance
        (1.0, 1.5, 0.10),     # 10% very long distance
    ]

    for i in range(num_demos):
        # LiDAR
        lidar = generate_synthetic_lidar(rng, num_rays)

        # Random pose
        x = rng.uniform(-2.0, 2.0)
        y = rng.uniform(-2.0, 2.0)
        yaw = rng.uniform(-math.pi, math.pi)

        # Random velocity
        vx = rng.uniform(-0.3, 0.3)
        vy = rng.uniform(-0.3, 0.3)
        ang_vel = rng.uniform(-1.0, 1.0)

        # Sample goal distance from balanced buckets
        bucket_probs = [b[2] for b in distance_buckets]
        bucket_idx = rng.choice(len(distance_buckets), p=bucket_probs)
        min_dist, max_dist, _ = distance_buckets[bucket_idx]
        goal_dist = rng.uniform(min_dist, max_dist)

        goal_angle = rng.uniform(-math.pi, math.pi)
        goal_dx = goal_dist * math.cos(goal_angle)
        goal_dy = goal_dist * math.sin(goal_angle)

        obs = np.zeros(num_rays + PROPRIO_DIM, dtype=np.float32)
        obs[:num_rays] = lidar
        obs[num_rays:num_rays + 2] = [x, y]
        obs[num_rays + 2] = yaw
        obs[num_rays + 3:num_rays + 5] = [vx, vy]
        obs[num_rays + 5] = ang_vel
        obs[num_rays + 6:num_rays + 9] = [goal_dx, goal_dy, goal_dist]
        # heading_err: angle between robot forward and goal direction
        goal_yaw = math.atan2(goal_dy, goal_dx)
        obs[num_rays + 9] = math.atan2(math.sin(goal_yaw - yaw), math.cos(goal_yaw - yaw))

        action = expert_controller(obs, num_rays)

        observations[i] = obs
        actions[i] = action

    return observations, actions


def bc_train(data_path=None):
    from models.lidar_nav_models import LidarNavActor
    from gymnasium import spaces

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}', flush=True)

    # Load real data if available, otherwise generate synthetic
    if data_path and os.path.exists(data_path):
        print(f'Loading real env data from {data_path}', flush=True)
        data = np.load(data_path)
        obs_np = data['observations']
        act_np = data['actions']
        print(f'Loaded {len(obs_np)} real samples', flush=True)
    else:
        print('Generating synthetic demos...', flush=True)
        obs_np, act_np = generate_demos()
        print(f'Generated {len(obs_np)} demos', flush=True)

    # Print some stats
    print(f'Action stats: mean={act_np.mean(0)}, std={act_np.std(0)}', flush=True)
    print(f'Obs range: [{obs_np.min():.2f}, {obs_np.max():.2f}]', flush=True)

    # Create actor
    obs_space = spaces.Box(low=-np.inf, high=np.inf, shape=(OBS_DIM,), dtype=np.float32)
    act_space = spaces.Box(low=-1.0, high=1.0, shape=(ACTION_DIM,), dtype=np.float32)

    actor = LidarNavActor(obs_space, act_space, device=device,
                          num_rays=NUM_RAYS, proprio_dim=PROPRIO_DIM)
    actor.to(device)
    actor.train()

    # Only train the network parameters, not log_std (not needed for BC)
    optimizer = torch.optim.Adam(
        [p for name, p in actor.named_parameters() if 'log_std' not in name],
        lr=LR
    )

    # Convert to tensors
    obs_tensor = torch.from_numpy(obs_np).to(device)
    act_tensor = torch.from_numpy(act_np).to(device)

    dataset_size = len(obs_np)
    print(f'Starting BC training: {BC_EPOCHS} epochs, batch_size={BATCH_SIZE}', flush=True)

    best_loss = float('inf')
    for epoch in range(BC_EPOCHS):
        # Shuffle
        perm = torch.randperm(dataset_size, device=device)
        obs_shuffled = obs_tensor[perm]
        act_shuffled = act_tensor[perm]

        total_loss = 0.0
        num_batches = 0

        for start in range(0, dataset_size, BATCH_SIZE):
            end = min(start + BATCH_SIZE, dataset_size)
            obs_batch = obs_shuffled[start:end]
            act_batch = act_shuffled[start:end]

            # Forward: get actor mean (tanh-squashed)
            mean, _ = actor.compute({"observations": obs_batch, "states": obs_batch})

            # MSE loss on mean output
            loss = nn.functional.mse_loss(mean, act_batch)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        avg_loss = total_loss / num_batches

        if (epoch + 1) % 20 == 0 or epoch == 0:
            print(f'Epoch {epoch+1}/{BC_EPOCHS}, Loss: {avg_loss:.6f}', flush=True)

        if avg_loss < best_loss:
            best_loss = avg_loss

    # Save checkpoint
    save_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             'checkpoints_isaac', 'c26_bc_pretrain.pt')
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(actor.state_dict(), save_path)
    print(f'\nSaved BC checkpoint: {save_path}', flush=True)
    print(f'Best loss: {best_loss:.6f}', flush=True)

    # Quick verification: test on a few samples
    actor.eval()
    with torch.no_grad():
        test_obs = obs_tensor[:5]
        test_act = act_tensor[:5]
        pred, _ = actor.compute({"observations": test_obs, "states": test_obs})
        print(f'\nVerification (first 5 samples):', flush=True)
        for i in range(5):
            p = pred[i].cpu().numpy()
            t = test_act[i].cpu().numpy()
            print(f'  Expert: [{t[0]:.3f}, {t[1]:.3f}, {t[2]:.3f}] '
                  f'Pred: [{p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}]', flush=True)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, default=None, help='Path to real env data (.npz)')
    args = parser.parse_args()
    bc_train(data_path=args.data)
