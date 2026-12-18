"""
Test return-to-origin navigation: load trained PPO worker, set goal = env origin,
run 100 episodes, report success rate / avg steps / avg final distance.
"""

import sys
import os
import torch
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from env.parallel_nav_env import ParallelNavEnv
from models.lidar_nav_models import LidarNavActor, LidarNavVCritic

# ── skrl imports ──────────────────────────────────────────────────────────────
from skrl.agents.torch.ppo import PPO, PPO_CFG
from skrl.resources.schedulers.torch import KLAdaptiveLR

# ── Config ────────────────────────────────────────────────────────────────────
NUM_ENVS = 8
NUM_RAYS = 60
PROPRIO_DIM = 10
MAX_RANGE = 10.0
DT = 0.05
MAX_STEPS = 300
GOAL_RANGE = 2.0
DIFFICULTY = 0.0
ENV_SPACING = 15.0

NUM_EPISODES = 100
SUCCESS_DIST = 0.30  # meters

CHECKPOINT_PATH = os.path.join(
    os.path.dirname(__file__), "..", "checkpoints_isaac", "c26_ppo_stage17.pt"
)

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


def main():
    print(f"Device: {DEVICE}")
    print(f"Checkpoint: {CHECKPOINT_PATH}")

    # ── 1. Create environment ─────────────────────────────────────────────
    raw_env = ParallelNavEnv(
        num_envs=NUM_ENVS,
        num_rays=NUM_RAYS,
        max_range=MAX_RANGE,
        dt=DT,
        max_steps=MAX_STEPS,
        goal_range=GOAL_RANGE,
        difficulty=DIFFICULTY,
        env_spacing=ENV_SPACING,
        headless=True,
    )

    obs_space = raw_env.observation_space
    act_space = raw_env.action_space

    # ── 2. Create models ──────────────────────────────────────────────────
    policy = LidarNavActor(
        obs_space=obs_space,
        act_space=act_space,
        num_rays=NUM_RAYS,
        proprio_dim=PROPRIO_DIM,
    ).to(DEVICE)

    value = LidarNavVCritic(
        obs_space=obs_space,
        act_space=act_space,
        num_rays=NUM_RAYS,
        proprio_dim=PROPRIO_DIM,
    ).to(DEVICE)

    # ── 3. Create PPO agent ───────────────────────────────────────────────
    cfg = PPO_CFG.copy()
    cfg["learning_rate"] = 3e-4
    cfg["learning_rate_scheduler"] = KLAdaptiveLR
    cfg["learning_rate_scheduler_kwargs"] = {"kl_threshold": 0.008}
    cfg["discount_factor"] = 0.99
    cfg["lambda"] = 0.95
    cfg["mini_batches"] = 4
    cfg["random_timesteps"] = 0
    cfg["learning_epochs"] = 4
    cfg["grad_norm_clip"] = 1.0
    cfg["entropy_loss_scale"] = 0.01
    cfg["value_loss_scale"] = 0.5
    cfg["kl_threshold"] = 0
    cfg["state_preprocessor_kwargs"] = {}
    cfg["value_preprocessor_kwargs"] = {}
    cfg["experiment"]["write_interval"] = 0
    cfg["experiment"]["checkpoint_interval"] = 0

    # Wrap env for skrl
    from skrl.envs.wrappers.torch import wrap_env

    env = wrap_env(raw_env)

    models = {"policy": policy, "value": value}
    agent = PPO(
        models=models,
        memory=None,
        cfg=cfg,
        observation_space=obs_space,
        action_space=act_space,
        device=DEVICE,
    )

    # ── 4. Load checkpoint ────────────────────────────────────────────────
    ckpt_path = os.path.abspath(CHECKPOINT_PATH)
    if not os.path.exists(ckpt_path):
        print(f"[ERROR] Checkpoint not found: {ckpt_path}")
        sys.exit(1)

    print(f"Loading checkpoint: {ckpt_path}")
    agent.load(ckpt_path)

    # ── 5. Enable training mode (required for BatchNorm) ──────────────────
    agent.enable_training_mode(True)

    # ── 6. Set all goals to env origin (return to start) ──────────────────
    num_envs = raw_env.num_envs
    for i in range(num_envs):
        ox, oy = raw_env.env_origins[i]
        raw_env.goals[i] = torch.tensor([ox, oy], device=DEVICE)
    print(f"Goals set to env origins for all {num_envs} envs")

    # ── 7. Run evaluation ─────────────────────────────────────────────────
    total_episodes = 0
    total_successes = 0
    total_steps_list = []
    total_final_dist_list = []

    obs, _ = raw_env.reset()
    obs = obs.to(DEVICE)

    episode_steps = torch.zeros(num_envs, device=DEVICE)
    episode_done = torch.zeros(num_envs, dtype=torch.bool, device=DEVICE)

    print(f"\nRunning {NUM_EPISODES} episodes ...")

    while total_episodes < NUM_EPISODES:
        with torch.no_grad():
            action = policy.act(obs, role="policy")[0]

        next_obs, reward, terminated, truncated, info = raw_env.step(action)
        next_obs = next_obs.to(DEVICE)

        episode_steps += 1

        # Check arrived via info tensor (avoid normalization mismatch bug)
        arrived = info.get("arrived", torch.zeros(num_envs, dtype=torch.bool, device=DEVICE))
        if isinstance(arrived, np.ndarray):
            arrived = torch.from_numpy(arrived).to(DEVICE)
        arrived = arrived.bool()

        done = terminated | truncated | arrived

        for i in range(num_envs):
            if done[i] and not episode_done[i]:
                episode_done[i] = True
                total_episodes += 1

                steps_i = episode_steps[i].item()
                total_steps_list.append(steps_i)

                if arrived[i]:
                    total_successes += 1
                    total_final_dist_list.append(0.0)
                else:
                    # Use env's own distance metric to avoid normalization mismatch
                    dist_i = info.get("distance", torch.tensor(999.0))[i]
                    if isinstance(dist_i, torch.Tensor):
                        dist_i = dist_i.item()
                    total_final_dist_list.append(dist_i)

                if total_episodes >= NUM_EPISODES:
                    break

        # Reset done envs and reassign goals
        if done.any():
            reset_ids = torch.where(done)[0].cpu().numpy()
            obs_reset, _ = raw_env.reset(env_ids=reset_ids)
            if isinstance(obs_reset, np.ndarray):
                obs_reset = torch.from_numpy(obs_reset).to(DEVICE)
            else:
                obs_reset = obs_reset.to(DEVICE)

            for i in torch.where(done)[0]:
                episode_steps[i] = 0
                episode_done[i] = False
                ox, oy = raw_env.env_origins[i]
                raw_env.goals[i] = torch.tensor([ox, oy], device=DEVICE)

            next_obs = torch.where(
                done.unsqueeze(1),
                obs_reset,
                next_obs,
            )

        obs = next_obs

    # ── 8. Report results ─────────────────────────────────────────────────
    avg_success = total_successes / total_episodes * 100
    avg_steps = np.mean(total_steps_list)
    avg_final_dist = np.mean(total_final_dist_list)

    print("\n" + "=" * 50)
    print("  Return-to-Origin Navigation Results")
    print("=" * 50)
    print(f"  Episodes:        {total_episodes}")
    print(f"  Successes:       {total_successes}")
    print(f"  Success Rate:    {avg_success:.1f}%")
    print(f"  Avg Steps:       {avg_steps:.1f}")
    print(f"  Avg Final Dist:  {avg_final_dist:.3f} m")
    print("=" * 50)


if __name__ == "__main__":
    main()
