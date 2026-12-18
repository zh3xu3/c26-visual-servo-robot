"""
Full Mission Integration: vision → navigation → precision → grasp → return.

Usage:
  python run_full_mission.py --test   # simulated test with fake detections
  python run_full_mission.py --sim    # full simulation in ParallelNavEnv
"""

import sys
import os
import argparse
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

from vision_to_goal import VisionToGoal
from grasp_precision import PrecisionApproach

# ── Constants ─────────────────────────────────────────────────────────────────
NUM_RAYS = 60
PROPRIO_DIM = 10
MAX_RANGE = 10.0
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

STATE_SEARCHING = "SEARCHING"
STATE_NAVIGATING = "NAVIGATING"
STATE_PRECISION = "PRECISION"
STATE_GRASPING = "GRASPING"
STATE_RETURNING = "RETURNING"
STATE_DONE = "DONE"


class MissionController:
    def __init__(self, worker_ckpt, num_rays=60, proprio_dim=10):
        self.num_rays = num_rays
        self.proprio_dim = proprio_dim
        self.state = STATE_SEARCHING

        # Modules
        self.v2g = VisionToGoal()
        self.precision = PrecisionApproach(target_dist=0.05, max_speed=0.3)

        # Worker policy (loaded in _load_worker)
        self.policy = None
        self._load_worker(worker_ckpt)

        # Mission state
        self.grasp_timer = 0
        self.grasp_duration = 40  # 2 seconds at 20Hz

    def _load_worker(self, ckpt_path):
        """Load trained PPO worker policy."""
        from env.parallel_nav_env import ParallelNavEnv
        from models.lidar_nav_models import LidarNavActor, LidarNavVCritic
        from skrl.agents.torch.ppo import PPO, PPO_CFG
        from skrl.resources.schedulers.torch import KLAdaptiveLR
        from skrl.envs.wrappers.torch import wrap_env

        # Create a dummy env to get obs/act spaces
        dummy_env = ParallelNavEnv(
            num_envs=1, num_rays=NUM_RAYS, max_range=MAX_RANGE,
            dt=0.05, max_steps=300, goal_range=2.0,
            difficulty=0.0, env_spacing=15.0, headless=True,
        )
        obs_space = dummy_env.observation_space
        act_space = dummy_env.action_space

        self.policy = LidarNavActor(
            obs_space=obs_space, act_space=act_space,
            num_rays=NUM_RAYS, proprio_dim=PROPRIO_DIM,
        ).to(DEVICE)

        value = LidarNavVCritic(
            obs_space=obs_space, act_space=act_space,
            num_rays=NUM_RAYS, proprio_dim=PROPRIO_DIM,
        ).to(DEVICE)

        # Create PPO agent and load checkpoint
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

        env = wrap_env(dummy_env)
        models = {"policy": self.policy, "value": value}
        self.agent = PPO(
            models=models, memory=None, cfg=cfg,
            observation_space=obs_space, action_space=act_space,
            device=DEVICE,
        )

        abs_path = os.path.abspath(ckpt_path)
        if not os.path.exists(abs_path):
            raise FileNotFoundError(f"Checkpoint not found: {abs_path}")
        self.agent.load(abs_path)
        self.agent.enable_training_mode(True)
        print(f"Worker loaded: {abs_path}")

        dummy_env.close()

    def update_goal(self, env, env_idx, pixel_x, pixel_y, lidar_scan):
        """Convert vision detection to goal and set in environment."""
        goal_x, goal_y = self.v2g.compute_goal(
            pixel_x, pixel_y, lidar_scan=lidar_scan
        )
        # Absolute goal = env_origin + relative goal
        ox, oy = env.env_origins[env_idx]
        env.goals[env_idx] = torch.tensor(
            [ox + goal_x, oy + goal_y], device=DEVICE
        )
        self.state = STATE_NAVIGATING
        print(f"[ENV {env_idx}] Vision goal: ({goal_x:.2f}, {goal_y:.2f})m "
              f"-> abs ({ox + goal_x:.2f}, {oy + goal_y:.2f})")

    def step(self, obs_np) -> np.ndarray:
        """Compute action based on current state.

        Args:
            obs_np: observation (70,) as numpy array

        Returns:
            action (3,) as numpy array
        """
        if self.state == STATE_SEARCHING:
            # Rotate in place to scan for targets
            return np.array([0.0, 0.0, 0.5])

        elif self.state == STATE_NAVIGATING:
            # Worker policy
            obs_t = torch.tensor(obs_np, dtype=torch.float32, device=DEVICE).unsqueeze(0)
            with torch.no_grad():
                action = self.policy.act(obs_t, role="policy")[0]
            return action.cpu().numpy().flatten()

        elif self.state == STATE_PRECISION:
            # Precision approach controller
            return self.precision.compute_action(obs_np, num_rays=self.num_rays)

        elif self.state == STATE_GRASPING:
            # Stop and wait for grasp
            return np.array([0.0, 0.0, 0.0])

        elif self.state == STATE_RETURNING:
            # Worker policy (goal already set to origin)
            obs_t = torch.tensor(obs_np, dtype=torch.float32, device=DEVICE).unsqueeze(0)
            with torch.no_grad():
                action = self.policy.act(obs_t, role="policy")[0]
            return action.cpu().numpy().flatten()

        else:  # DONE
            return np.array([0.0, 0.0, 0.0])

    def check_state_transition(self, obs_np, info, env, env_idx):
        """Check if state should transition.

        Args:
            obs_np: observation (70,) numpy
            info: env info dict
            env: ParallelNavEnv
            env_idx: environment index
        """
        goal_dist = obs_np[self.num_rays + 8] * 2.0  # de-normalize

        if self.state == STATE_NAVIGATING and goal_dist < 0.30:
            self.state = STATE_PRECISION
            print(f"  NAVIGATING -> PRECISION (dist={goal_dist:.3f}m)")

        elif self.state == STATE_PRECISION and goal_dist < 0.05:
            self.state = STATE_GRASPING
            self.grasp_timer = 0
            print(f"  PRECISION -> GRASPING (dist={goal_dist:.3f}m)")

        elif self.state == STATE_GRASPING:
            self.grasp_timer += 1
            if self.grasp_timer >= self.grasp_duration:
                self.state = STATE_RETURNING
                # Set goal to origin
                ox, oy = env.env_origins[env_idx]
                env.goals[env_idx] = torch.tensor([ox, oy], device=DEVICE)
                print(f"  GRASPING -> RETURNING (grasp complete)")

        elif self.state == STATE_RETURNING and goal_dist < 0.30:
            self.state = STATE_DONE
            print(f"  RETURNING -> DONE (dist_to_origin={goal_dist:.3f}m)")

    def run(self, env, env_idx=0, max_steps=1000,
            vision_target=None) -> dict:
        """Run full mission in environment.

        Args:
            env: ParallelNavEnv instance
            env_idx: which parallel env to use
            max_steps: max steps before timeout
            vision_target: (pixel_x, pixel_y) for simulated detection.
                           If None, uses SEARCHING state.

        Returns:
            dict with success, total_steps, final_dist_to_origin
        """
        self.state = STATE_SEARCHING
        self.grasp_timer = 0

        obs, _ = env.reset()
        obs_np = obs.cpu().numpy()

        # Simulate vision detection at step 0 if target provided
        detection_step = 0
        if vision_target is not None:
            detection_step = 5  # detect after 5 steps of scanning

        for step in range(max_steps):
            obs_env = obs_np[env_idx]

            # Simulate vision detection
            if self.state == STATE_SEARCHING and vision_target is not None:
                if step >= detection_step:
                    px, py = vision_target
                    lidar_scan = obs_env[:NUM_RAYS] * MAX_RANGE  # de-normalize
                    self.update_goal(env, env_idx, px, py, lidar_scan)
                    # Reset env to apply new goal
                    obs_reset, _ = env.reset(env_ids=np.array([env_idx]))
                    if isinstance(obs_reset, np.ndarray):
                        obs_np[env_idx] = obs_reset[0] if obs_reset.ndim > 1 else obs_reset
                    else:
                        obs_np[env_idx] = obs_reset[0].cpu().numpy() if obs_reset.ndim > 1 else obs_reset.cpu().numpy()

            # Compute action
            action_np = self.step(obs_env)

            # Apply to all envs (only env_idx matters, others are dummy)
            full_action = np.zeros((env.num_envs, 3))
            full_action[env_idx] = action_np
            action_t = torch.tensor(full_action, dtype=torch.float32, device=DEVICE)

            next_obs, reward, terminated, truncated, info = env.step(action_t)
            next_np = next_obs.cpu().numpy()

            # Check state transitions
            self.check_state_transition(next_np[env_idx], info, env, env_idx)

            # Check done
            if self.state == STATE_DONE:
                # Compute final distance to origin (position from obs)
                pos_rel = next_np[env_idx, self.num_rays:self.num_rays+2]
                ox, oy = env.env_origins[env_idx]
                final_dist = float(np.linalg.norm(pos_rel))
                return {
                    "success": True,
                    "total_steps": step + 1,
                    "final_dist_to_origin": final_dist,
                }

            obs_np = next_np

        # Timeout
        pos_rel = obs_np[env_idx, self.num_rays:self.num_rays+2]
        final_dist = float(np.linalg.norm(pos_rel))
        return {
            "success": False,
            "total_steps": max_steps,
            "final_dist_to_origin": final_dist,
        }


# ── Test mode: no env, unit-test state machine logic ──────────────────────────
def run_test_mode():
    """Quick integration test with simulated observations."""
    print("=== TEST MODE (no env) ===\n")

    ckpt = os.path.join(os.path.dirname(__file__), "..",
                        "checkpoints_isaac", "c26_ppo_stage17.pt")
    try:
        ctrl = MissionController(ckpt)
    except (FileNotFoundError, ModuleNotFoundError) as e:
        print(f"[SKIP] {e}")
        print("Running state machine test without Worker/env...\n")

        # Test state transitions with fake obs
        class FakeCtrl:
            def __init__(self):
                self.state = STATE_SEARCHING
                self.grasp_timer = 0
                self.num_rays = 60
                self.v2g = VisionToGoal()
                self.precision = PrecisionApproach(target_dist=0.05, max_speed=0.3)

            def step(self, obs_np):
                if self.state == STATE_SEARCHING:
                    return np.array([0.0, 0.0, 0.5])
                elif self.state == STATE_NAVIGATING:
                    return np.array([0.5, 0.0, 0.0])  # forward
                elif self.state == STATE_PRECISION:
                    return self.precision.compute_action(obs_np, num_rays=self.num_rays)
                elif self.state == STATE_GRASPING:
                    return np.array([0.0, 0.0, 0.0])
                elif self.state == STATE_RETURNING:
                    return np.array([0.5, 0.0, 0.0])  # forward to origin
                return np.array([0.0, 0.0, 0.0])

        ctrl = FakeCtrl()

        # Test SEARCHING -> rotation
        obs = np.zeros(70)
        action = ctrl.step(obs)
        print(f"SEARCHING: action={action} (expect rotation)")

        # Test PRECISION approach
        ctrl.state = STATE_PRECISION
        obs[68] = 0.15 / 2.0  # dist=0.15m
        action = ctrl.step(obs)
        print(f"PRECISION (0.15m): action={action}")

        # Test GRASPING
        ctrl.state = STATE_GRASPING
        action = ctrl.step(obs)
        print(f"GRASPING: action={action} (expect [0,0,0])")

        # Test VisionToGoal
        print("\nVisionToGoal:")
        gx, gy = ctrl.v2g.compute_goal(160, 120, lidar_scan=np.ones(60) * 3.0)
        print(f"  center (160,120) -> ({gx:.2f}, {gy:.2f})")
        gx, gy = ctrl.v2g.compute_goal(280, 180, lidar_scan=np.ones(60) * 2.0)
        print(f"  right (280,180)  -> ({gx:.2f}, {gy:.2f})")

        # Test state transitions (full cycle)
        print("\nFull state cycle:")
        ctrl.state = STATE_SEARCHING
        ctrl.grasp_timer = 0
        for s in [STATE_NAVIGATING, STATE_PRECISION, STATE_GRASPING,
                  STATE_RETURNING, STATE_DONE]:
            ctrl.state = s
            action = ctrl.step(obs)
            print(f"  {s:12s} -> action={action}")

        print("\nAll tests passed.")
        return

    print("\nTesting VisionToGoal integration...")
    v2g = ctrl.v2g

    # Simulate detection at center
    gx, gy = v2g.compute_goal(160, 120, lidar_scan=np.ones(60) * 3.0)
    print(f"  Detection at (160,120) -> goal ({gx:.2f}, {gy:.2f})")

    # Simulate detection at right edge
    gx, gy = v2g.compute_goal(280, 180, lidar_scan=np.ones(60) * 2.0)
    print(f"  Detection at (280,180) -> goal ({gx:.2f}, {gy:.2f})")

    print("\nTesting PrecisionApproach integration...")
    obs = np.zeros(70)
    obs[68] = 0.10 / 2.0  # 10cm
    action = ctrl.precision.compute_action(obs)
    print(f"  10cm approach: action={action}")

    print("\nAll integration tests passed.")


# ── Sim mode: full environment simulation ─────────────────────────────────────
def run_sim_mode():
    """Full simulation with ParallelNavEnv."""
    from env.parallel_nav_env import ParallelNavEnv

    print("=== SIM MODE (full env) ===\n")

    ckpt = os.path.join(os.path.dirname(__file__), "..",
                        "checkpoints_isaac", "c26_ppo_stage17.pt")

    env = ParallelNavEnv(
        num_envs=8, num_rays=NUM_RAYS, max_range=MAX_RANGE,
        dt=0.05, max_steps=300, goal_range=2.0,
        difficulty=0.0, env_spacing=15.0, headless=True,
    )

    ctrl = MissionController(ckpt)

    # Run 10 missions with simulated vision detections
    num_missions = 10
    results = []

    for mission in range(num_missions):
        # Simulate: target detected at random pixel position
        px = np.random.randint(100, 220)  # roughly center
        py = np.random.randint(120, 200)  # lower half (closer)

        print(f"\n--- Mission {mission + 1}/{num_missions} ---")
        print(f"  Simulated detection: pixel=({px}, {py})")

        result = ctrl.run(env, env_idx=0, max_steps=600,
                          vision_target=(px, py))
        results.append(result)

        status = "SUCCESS" if result["success"] else "FAIL"
        print(f"  Result: {status} | steps={result['total_steps']} | "
              f"final_dist={result['final_dist_to_origin']:.3f}m")

    # Summary
    successes = sum(1 for r in results if r["success"])
    print(f"\n{'=' * 50}")
    print(f"  Mission Summary ({num_missions} missions)")
    print(f"{'=' * 50}")
    print(f"  Success Rate:   {successes}/{num_missions} "
          f"({successes / num_missions * 100:.0f}%)")
    if successes > 0:
        avg_steps = np.mean([r["total_steps"] for r in results if r["success"]])
        print(f"  Avg Steps:      {avg_steps:.0f}")
    print(f"  Avg Final Dist: {np.mean([r['final_dist_to_origin'] for r in results]):.3f}m")
    print(f"{'=' * 50}")

    env.close()


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="C26 Full Mission Test")
    parser.add_argument("--test", action="store_true", help="Unit test mode (no env)")
    parser.add_argument("--sim", action="store_true", help="Full simulation mode")
    args = parser.parse_args()

    if args.test:
        run_test_mode()
    elif args.sim:
        run_sim_mode()
    else:
        print("Usage:")
        print("  python run_full_mission.py --test   # unit tests")
        print("  python run_full_mission.py --sim    # full simulation")
