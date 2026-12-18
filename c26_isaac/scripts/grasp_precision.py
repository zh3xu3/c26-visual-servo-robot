"""
Precision Approach: close-loop controller for 5cm grasp accuracy.
Bridges the gap from Worker's 0.3m navigation to 5cm grasp range.
"""

import sys
import os
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


class PrecisionApproach:
    def __init__(self, target_dist=0.05, max_speed=0.3):
        self.target_dist = target_dist  # 5cm
        self.max_speed = max_speed      # m/s, slow near target

    def compute_action(self, obs, num_rays=60) -> np.ndarray:
        """Compute approach action from observation.

        Args:
            obs: observation vector (70,) with LiDAR + proprioception + goal
            num_rays: number of LiDAR rays (default 60)

        Returns:
            action (3,): [vx, vy, omega] normalized to [-1, 1]
        """
        # ── 1. Extract goal info (de-normalize) ───────────────────────────
        goal_dx = obs[num_rays + 6] * 2.0
        goal_dy = obs[num_rays + 7] * 2.0
        goal_dist = obs[num_rays + 8] * 2.0
        heading_err = obs[num_rays + 9] * np.pi

        # ── 2. Arrived ────────────────────────────────────────────────────
        if goal_dist < self.target_dist:
            return np.array([0.0, 0.0, 0.0])

        # ── 3. Heading control (P controller) ─────────────────────────────
        omega = -heading_err * 2.0
        omega = np.clip(omega, -1.0, 1.0)

        # ── 4. Speed control (proportional to distance, slower when close) ─
        speed = min(goal_dist * 2.0, self.max_speed)
        speed = max(speed, 0.05)  # min speed to avoid stalling
        vx = speed / 1.5  # normalize: actual_speed / max_linear_speed

        # ── 5. Obstacle avoidance (LiDAR front check) ────────────────────
        lidar = obs[:num_rays] * 10.0  # de-normalize to meters
        # Front arc: rays 0-9 (right-front) and 50-59 (left-front)
        front = np.concatenate([lidar[0:10], lidar[50:60]])
        front_valid = front[front > 0.01]  # ignore zero (no return)
        if len(front_valid) > 0 and front_valid.min() < 0.2:
            vx = 0.0  # stop if obstacle directly ahead

        return np.array([vx, 0.0, omega])

    def run_test(self, env, num_episodes=50) -> dict:
        """Test precision approach in environment.

        Args:
            env: ParallelNavEnv instance
            num_episodes: number of episodes to run

        Returns:
            dict with success_rate, avg_final_dist, avg_steps
        """
        num_envs = env.num_envs
        num_rays = env.num_rays if hasattr(env, "num_rays") else 60
        device = env.device

        # Set goals close: 0.3-0.5m from origin (Worker's output range)
        for i in range(num_envs):
            ox, oy = env.env_origins[i]
            # Random goal 0.3-0.5m away from env origin
            angle = np.random.uniform(0, 2 * np.pi)
            dist = np.random.uniform(0.3, 0.5)
            gx = ox + dist * np.cos(angle)
            gy = oy + dist * np.sin(angle)
            env.goals[i] = torch.tensor([gx, gy], device=device)

        # Stats
        total_episodes = 0
        total_successes = 0
        total_final_dist = []
        total_steps = []

        obs, _ = env.reset()
        episode_steps = torch.zeros(num_envs, device=device)
        episode_done = torch.zeros(num_envs, dtype=torch.bool, device=device)

        while total_episodes < num_episodes:
            # Compute actions for all envs
            actions = np.zeros((num_envs, 3))
            obs_np = obs.cpu().numpy() if isinstance(obs, torch.Tensor) else obs
            for i in range(num_envs):
                actions[i] = self.compute_action(obs_np[i], num_rays=num_rays)

            action_t = torch.tensor(actions, dtype=torch.float32, device=device)
            next_obs, reward, terminated, truncated, info = env.step(action_t)

            episode_steps += 1

            # Check arrived
            arrived = info.get("arrived", torch.zeros(num_envs, dtype=torch.bool, device=device))
            if isinstance(arrived, np.ndarray):
                arrived = torch.from_numpy(arrived).to(device)
            arrived = arrived.bool()

            done = terminated | truncated | arrived

            for i in range(num_envs):
                if done[i] and not episode_done[i]:
                    episode_done[i] = True
                    total_episodes += 1
                    total_steps.append(episode_steps[i].item())

                    if arrived[i]:
                        total_successes += 1
                        total_final_dist.append(0.0)
                    else:
                        dist_i = info.get("distance", torch.tensor(999.0))[i]
                        if isinstance(dist_i, torch.Tensor):
                            dist_i = dist_i.item()
                        total_final_dist.append(dist_i)

                    if total_episodes >= num_episodes:
                        break

            # Reset done envs
            if done.any():
                reset_ids = torch.where(done)[0].cpu().numpy()
                obs_reset, _ = env.reset(env_ids=reset_ids)
                if isinstance(obs_reset, np.ndarray):
                    obs_reset = torch.from_numpy(obs_reset).to(device)
                else:
                    obs_reset = obs_reset.to(device)

                for i in torch.where(done)[0]:
                    episode_steps[i] = 0
                    episode_done[i] = False
                    ox, oy = env.env_origins[i]
                    angle = np.random.uniform(0, 2 * np.pi)
                    dist = np.random.uniform(0.3, 0.5)
                    gx = ox + dist * np.cos(angle)
                    gy = oy + dist * np.sin(angle)
                    env.goals[i] = torch.tensor([gx, gy], device=device)

                next_obs = torch.where(
                    done.unsqueeze(1), obs_reset, next_obs
                )

            obs = next_obs

        return {
            "success_rate": total_successes / total_episodes * 100,
            "avg_final_dist": np.mean(total_final_dist),
            "avg_steps": np.mean(total_steps),
            "total_episodes": total_episodes,
            "total_successes": total_successes,
        }


# ── Unit test ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=== PrecisionApproach Tests ===\n")

    ctrl = PrecisionApproach(target_dist=0.05, max_speed=0.3)

    # Test 1: arrived -> stop
    print("1. Arrived (dist=0.03m)")
    obs = np.zeros(70)
    obs[68] = 0.03 / 2.0  # goal_dist=0.03m (normalized)
    action = ctrl.compute_action(obs)
    print(f"   action={action} (expect [0,0,0])")

    # Test 2: close approach with heading error
    print("\n2. Close approach (dist=0.15m, heading_err=0.5 rad)")
    obs = np.zeros(70)
    obs[66] = 0.1 / 2.0   # goal_dx
    obs[67] = 0.1 / 2.0   # goal_dy
    obs[68] = 0.15 / 2.0  # goal_dist
    obs[69] = 0.5 / np.pi # heading_err
    action = ctrl.compute_action(obs)
    speed = action[0] * 1.5
    omega = action[2] * 3.0
    print(f"   action={action}")
    print(f"   actual: vx={speed:.3f} m/s, omega={omega:.3f} rad/s")

    # Test 3: far approach
    print("\n3. Far approach (dist=0.8m, heading_err=0)")
    obs = np.zeros(70)
    obs[68] = 0.8 / 2.0
    obs[69] = 0.0
    action = ctrl.compute_action(obs)
    speed = action[0] * 1.5
    print(f"   action={action}")
    print(f"   actual: vx={speed:.3f} m/s (capped at max_speed=0.3)")

    # Test 4: obstacle ahead
    print("\n4. Obstacle ahead (dist=0.2m, lidar_front=0.15m)")
    obs = np.zeros(70)
    obs[68] = 0.2 / 2.0
    obs[69] = 0.0
    obs[0:10] = 0.15 / 10.0  # front obstacle at 0.15m (normalized)
    action = ctrl.compute_action(obs)
    print(f"   action={action}")
    print(f"   vx={action[0]} (expect 0, obstacle blocking)")

    # Test 5: speed profile
    print("\n5. Speed vs distance profile")
    for d in [0.05, 0.10, 0.20, 0.30, 0.50, 1.0]:
        obs = np.zeros(70)
        obs[68] = d / 2.0
        obs[69] = 0.0
        a = ctrl.compute_action(obs)
        spd = a[0] * 1.5
        print(f"   dist={d:.2f}m -> vx={spd:.3f} m/s")

    print("\nDone.")
