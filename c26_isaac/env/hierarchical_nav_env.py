"""Hierarchical nav env: wraps ParallelNavEnv with a frozen Worker policy."""
import math
import numpy as np
import torch
import torch.nn as nn
from gymnasium import spaces
from navigation.astar_planner import AStarPlanner


class WorkerWrapper(nn.Module):
    """Wrapper to extract mean action from LidarNavActor for JIT tracing."""
    def __init__(self, actor):
        super().__init__()
        self.lidar_enc = actor.lidar_enc
        self.proprio_enc = actor.proprio_enc
        self.shared = actor.shared
        self.mean_layer = actor.mean_layer
        self.num_rays = actor.num_rays

    def forward(self, obs):
        lidar = obs[:, :self.num_rays]
        proprio = obs[:, self.num_rays:]
        l = self.lidar_enc(lidar)
        p = self.proprio_enc(proprio)
        x = torch.cat([l, p], dim=-1)
        x = self.shared(x)
        mean = torch.tanh(self.mean_layer(x))
        return mean


class HierarchicalNavEnv:
    """
    Manager-Worker hierarchical navigation environment.

    The Manager (trained by this env) outputs subgoal deltas every K steps.
    The Worker (frozen, pre-trained) executes toward each subgoal.

    Observation space: same as ParallelNavEnv (69 dims) — contains final goal.
    Action space: 2 dims (dx, dy) — subgoal relative offset, range [-0.5, 0.5]m.
    """

    def __init__(self, base_env, worker_ckpt_path, subgoal_interval=35,
                 subgoal_scale=0.4, device='cuda', enable_astar=True,
                 enable_curiosity=True, enable_adaptive_K=True):
        self.env = base_env
        self.device = device
        self.K = subgoal_interval
        self.subgoal_scale = subgoal_scale
        self.subgoal_reached_threshold = 0.30  # unified threshold for reward & logging
        self.num_envs = base_env.num_envs

        # Feature flags
        self.enable_astar = enable_astar
        self.enable_curiosity = enable_curiosity
        self.enable_adaptive_K = enable_adaptive_K

        # Adaptive K/scale parameters
        self.K_min, self.K_max = 10, 45
        self.scale_min, self.scale_max = 0.2, 0.8
        self.K_base = subgoal_interval
        self.scale_base = subgoal_scale

        # A* planner for waypoint priors
        if self.enable_astar:
            self.astar = AStarPlanner(map_size=(10, 10), resolution=0.1, obstacle_radius=0.2)
            self.astar_paths = [None] * self.num_envs  # per-env path
            self.waypoint_lookahead = 1.0  # meters ahead on path

        # Curiosity: grid-based visitation counter
        if self.enable_curiosity:
            self.curiosity_grid_res = 0.1  # 10cm grid
            self.curiosity_grids = [{} for _ in range(self.num_envs)]
            self.curiosity_scale = 0.3  # intrinsic reward weight

        # Load frozen Worker as Torch JIT model (faster than ONNX)
        from models.lidar_nav_models import LidarNavActor
        num_rays = base_env.num_rays
        proprio_dim = 10  # v4 checkpoint uses 10-dim proprio
        obs_space = base_env.single_observation_space
        act_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)

        worker_model = LidarNavActor(obs_space, act_space, device=device,
                                     num_rays=num_rays, proprio_dim=proprio_dim)
        # Load checkpoint (skrl format: dict with 'policy' key)
        ckpt = torch.load(worker_ckpt_path, map_location=device)
        if isinstance(ckpt, dict) and 'policy' in ckpt:
            worker_model.load_state_dict(ckpt['policy'])
        else:
            worker_model.load_state_dict(ckpt)
        worker_model.eval()

        # Wrap for JIT tracing (extract mean action only)
        wrapper = WorkerWrapper(worker_model).to(device)
        wrapper.eval()

        # Trace to JIT for faster inference
        dummy_obs = torch.zeros(1, obs_space.shape[0], device=device)
        self.worker = torch.jit.trace(wrapper, dummy_obs)
        self.worker = torch.jit.optimize_for_inference(self.worker)

        # Spaces for Manager (with explicit goal_dist appended + waypoint info)
        base_obs_dim = base_env.single_observation_space.shape[0]
        waypoint_dim = 2 if self.enable_astar else 0  # (waypoint_dx, waypoint_dy)
        self.manager_obs_dim = base_obs_dim + 1 + waypoint_dim  # +1 for goal_dist
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.manager_obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(2,), dtype=np.float32
        )

        # State tracking
        self.last_obs = None       # last normalized obs from env
        self.subgoal_abs = None    # (N, 2) current absolute subgoal

        # Obs norm scales (copy from base env)
        self._obs_norm = base_env._obs_norm

        # Pre-compute indices for goal replacement (avoid recomputation)
        self._R = base_env.num_rays
        self._pos_scale = self._obs_norm['pos']
        self._goal_scale = self._obs_norm['goal']

        # Cache env_origins as tensor
        self._env_origins_np = np.array(base_env.env_origins, dtype=np.float32)  # (N, 2)

    def reset(self):
        """Reset all envs. Returns (obs, info) for Manager."""
        obs, info = self.env.reset()
        self.last_obs = obs

        # Reset curiosity grids
        if self.enable_curiosity:
            self.curiosity_grids = [{} for _ in range(self.num_envs)]

        # Plan A* paths for all envs
        if self.enable_astar:
            self._plan_astar_paths()

        # Append explicit goal_dist + waypoint info to observation
        manager_obs = self._append_goal_dist(obs)
        return manager_obs, info

    def step(self, actions):
        """
        Execute one Manager decision: set subgoal, run Worker for K steps.

        Args:
            actions: (N, 2) subgoal delta from Manager, range [-1, 1]
                     Scaled to [-subgoal_scale, subgoal_scale] meters.

        Returns:
            obs: (N, 69) Manager observation (with final goal)
            reward: (N, 1) Manager reward
            terminated: (N, 1)
            truncated: (N, 1)
            info: dict
        """
        N = self.num_envs
        if isinstance(actions, torch.Tensor):
            actions_np = actions.detach().cpu().numpy()
        else:
            actions_np = actions

        # === Adaptive K and subgoal_scale ===
        current_pos = self._get_absolute_positions()  # (N, 2)
        goal_abs = self.env.goals.numpy()  # (N, 2)
        goal_dist = np.linalg.norm(current_pos - goal_abs, axis=1)  # (N,)

        if self.enable_adaptive_K:
            lidar_min = self.last_obs[:, :self._R].min(dim=1).values.numpy()  # (N,)
            adaptive_K, adaptive_scale = self._compute_adaptive_params(goal_dist, lidar_min)
        else:
            adaptive_K = np.full(N, self.K)
            adaptive_scale = np.full(N, self.subgoal_scale)

        # === Subgoal computation ===
        # Key constraint: Worker trained for 0.35-1.0m goals.
        # Subgoal MUST be in goal direction, but NOT beyond the goal.
        # For goals < 0.35m, set subgoal at goal (Worker degrades gracefully).
        goal_direction = goal_abs - current_pos  # (N, 2)
        goal_dir_norm = np.linalg.norm(goal_direction, axis=1, keepdims=True)  # (N, 1)
        goal_unit = goal_direction / (goal_dir_norm + 1e-6)  # (N, 2) unit vector

        # For ALL goals: set subgoal in goal direction, capped at goal distance
        # This prevents overshooting for close goals (<0.45m)
        subgoal_dist_raw = np.maximum(adaptive_scale, 0.35)  # at least 0.35m (Worker range)
        subgoal_dist = np.minimum(subgoal_dist_raw, goal_dist + 0.05)  # cap: don't go past goal
        subgoal_dist = np.maximum(subgoal_dist, 0.10)  # minimum 0.10m to avoid degenerate subgoals
        subgoal_delta = goal_unit * subgoal_dist[:, np.newaxis]  # (N, 2)

        # Compute absolute subgoal from current position
        self.subgoal_abs = current_pos + subgoal_delta  # (N, 2)

        # Track progress toward final goal for Manager reward
        dist_before = np.linalg.norm(current_pos - goal_abs, axis=1)  # (N,)
        subgoal_dist_before = np.linalg.norm(current_pos - self.subgoal_abs, axis=1)  # (N,)

        # Run Worker for adaptive K steps (use max K across envs for batching)
        max_K = int(adaptive_K.max())
        obs = self.last_obs
        accumulated_reward = torch.zeros(N, 1)
        terminated = torch.zeros(N, 1)
        truncated = torch.zeros(N, 1)
        collision_happened = np.zeros(N, dtype=bool)
        steps_taken = 0
        # Track positions and done status per step
        final_pos = current_pos.copy()  # start with initial position
        ever_done = np.zeros(N, dtype=bool)

        for k in range(max_K):
            # Skip envs that have completed their adaptive K steps OR already done
            active_mask = (k < adaptive_K) & ~ever_done  # (N,) bool
            if not active_mask.any():
                break

            # Construct Worker observation (replace goal with subgoal)
            worker_obs = self._make_worker_obs(obs, self.subgoal_abs)

            # Worker inference (JIT) — only for active envs
            action = self._run_worker(worker_obs)

            # Freeze inactive/done envs: zero velocity (don't move robot)
            if not active_mask.all():
                action[~active_mask] = 0.0

            # Save position BEFORE step (in case env gets reset)
            pre_step_pos = self._get_absolute_positions_from_obs(obs)

            # Step env (reward/done based on FINAL goal internally)
            obs, reward, term, trunc, info = self.env.step(action)
            accumulated_reward += reward
            terminated = torch.maximum(terminated, term)
            truncated = torch.maximum(truncated, trunc)
            steps_taken += 1

            # Get post-step position
            post_step_pos = self._get_absolute_positions_from_obs(obs)

            # Track done envs and save their terminal positions
            done_mask = ((term + trunc).squeeze(1) > 0).numpy()
            if done_mask.any():
                new_dones = done_mask & ~ever_done
                if new_dones.any():
                    # Use terminal_observation if available (pre-reset position)
                    if 'terminal_observation' in info:
                        term_obs = info['terminal_observation']
                        term_pos = self._get_absolute_positions_from_obs(term_obs)
                        final_pos[new_dones] = term_pos[new_dones]
                    else:
                        # Fallback: use pre-step position
                        final_pos[new_dones] = pre_step_pos[new_dones]
                    ever_done |= new_dones

                # Check if done due to collision
                lidar = obs[:, :self.env.num_rays]
                lidar_min = lidar.min(dim=1).values.numpy()
                collision_happened |= done_mask & (lidar_min < 0.15)

            # Update position for envs that haven't been done yet in this Manager step
            # (exclude envs already done in previous iterations — their final_pos is locked)
            not_done = ~done_mask & ~ever_done
            if not_done.any():
                final_pos[not_done] = post_step_pos[not_done]

        self.last_obs = obs

        dist_after = np.linalg.norm(final_pos - goal_abs, axis=1)
        subgoal_dist_after = np.linalg.norm(final_pos - self.subgoal_abs, axis=1)
        arrived = (dist_after < self.env.reward_coeff['arrival_threshold'])

        # Diagnostic logging (every 500 Manager steps)
        if not hasattr(self, '_diag_counter'):
            self._diag_counter = 0
        self._diag_counter += 1
        if self._diag_counter % 100 == 0:
            i = 0  # log first env
            sg_delta = self.subgoal_abs[i] - current_pos[i]
            print(f'  [DIAG] goal_dist={goal_dist[i]:.3f}, subgoal_delta=({sg_delta[0]:.3f},{sg_delta[1]:.3f}), '
                  f'subgoal_dist={np.linalg.norm(sg_delta):.3f}, K={adaptive_K[i]:.0f}, '
                  f'dist_after={dist_after[i]:.3f}, arrived={arrived[i]}, '
                  f'steps={steps_taken}', flush=True)

        # Subgoal achievement tracking
        subgoal_reached = subgoal_dist_after < self.subgoal_reached_threshold  # unified 0.30m

        # === Hindsight Subgoal Relabeling ===
        # For episodes that didn't reach final goal:
        # Relabel subgoal as "what was actually achieved"
        # This gives Manager credit for moving in any useful direction
        actual_delta = final_pos - current_pos  # (N, 2) where Worker actually moved

        # Compute Manager reward with Hindsight
        manager_reward = self._compute_manager_reward_hindsight(
            current_pos, final_pos, goal_abs, self.subgoal_abs,
            dist_before, dist_after, subgoal_dist_before, subgoal_dist_after,
            arrived, collision_happened, steps_taken, actual_delta
        )

        # Add subgoal achievement info for logging
        if isinstance(info, dict):
            info['subgoal_achieved'] = float(subgoal_reached.mean())
            info['arrived'] = arrived
        else:
            info = {'subgoal_achieved': float(subgoal_reached.mean()),
                    'arrived': arrived}

        # Append explicit goal_dist to observation for Manager
        manager_obs = self._append_goal_dist(obs)

        return (manager_obs,
                manager_reward.unsqueeze(1),
                terminated,
                truncated,
                info)

    def _append_goal_dist(self, obs):
        """Append explicit goal_dist + waypoint info to observation for Manager."""
        # Compute distance to final goal
        current_pos = self._get_absolute_positions_from_obs(obs)  # (N, 2)
        goal_abs = self.env.goals.numpy()  # (N, 2)
        goal_dist = np.linalg.norm(current_pos - goal_abs, axis=1, keepdims=True)  # (N, 1)
        # Normalize to similar scale as other obs features (divide by 10m max range)
        goal_dist_norm = goal_dist / 10.0
        goal_dist_tensor = torch.from_numpy(goal_dist_norm).float().to(obs.device)

        # Split obs: [lidar+proprio+goal, heading_err]
        R = self._R  # num_rays = 60
        prefix = obs[:, :R+9]  # indices 0-68 (lidar+proprio+goal)
        suffix = obs[:, R+9:]   # indices 69 (heading_err)

        parts = [prefix, goal_dist_tensor, suffix]

        # Append A* waypoint info (NEW)
        if self.enable_astar:
            waypoint_info = self._get_waypoint_info(current_pos, goal_abs)  # (N, 2)
            waypoint_tensor = torch.from_numpy(waypoint_info).float().to(obs.device)
            parts.append(waypoint_tensor)

        return torch.cat(parts, dim=1)

    def _get_absolute_positions_from_obs(self, obs):
        """Get absolute (x, y) from any obs tensor. Returns (N, 2) numpy array."""
        R = self._R
        pos_x = obs[:, R].numpy() * self._pos_scale + self._env_origins_np[:, 0]
        pos_y = obs[:, R + 1].numpy() * self._pos_scale + self._env_origins_np[:, 1]
        return np.stack([pos_x, pos_y], axis=1)

    def _get_absolute_positions(self):
        """Get absolute (x, y) of all robots. Returns (N, 2) numpy array."""
        return self._get_absolute_positions_from_obs(self.last_obs)

    def _make_worker_obs(self, normalized_obs, subgoal_abs):
        """
        Replace goal fields in normalized obs with subgoal-relative values.
        Vectorized implementation - no Python loops.
        """
        worker_obs = normalized_obs.clone()
        R = self._R

        # Reconstruct absolute positions (vectorized)
        pos_x = normalized_obs[:, R].numpy() * self._pos_scale + self._env_origins_np[:, 0]
        pos_y = normalized_obs[:, R + 1].numpy() * self._pos_scale + self._env_origins_np[:, 1]

        # Compute subgoal-relative deltas (vectorized)
        dx = subgoal_abs[:, 0] - pos_x
        dy = subgoal_abs[:, 1] - pos_y
        dist = np.sqrt(dx * dx + dy * dy)

        # Set normalized goal fields (vectorized)
        worker_obs[:, R + 6] = torch.from_numpy(dx / self._goal_scale)
        worker_obs[:, R + 7] = torch.from_numpy(dy / self._goal_scale)
        worker_obs[:, R + 8] = torch.from_numpy(dist / self._goal_scale)

        return worker_obs

    def _run_worker(self, worker_obs):
        """Run frozen Worker on modified observation. Returns (N, 3) numpy."""
        with torch.no_grad():
            action = self.worker(worker_obs.to(self.device))
        return action.cpu().numpy()

    def _compute_manager_reward_hindsight(self, current_pos, final_pos, goal_abs,
                                           subgoal_abs, dist_before, dist_after,
                                           subgoal_dist_before, subgoal_dist_after,
                                           arrived, collision, steps, actual_delta):
        """
        Manager reward with Hindsight subgoal relabeling.

        Key insight: If Worker didn't reach final goal but moved toward it,
        we give Manager credit for the direction it chose (Hindsight).

        Args:
            current_pos: (N, 2) position before Worker execution
            final_pos: (N, 2) position after Worker execution
            goal_abs: (N, 2) final goal position
            subgoal_abs: (N, 2) subgoal position Manager chose
            dist_before: (N,) distance to goal before
            dist_after: (N,) distance to goal after
            subgoal_dist_before: (N,) distance to subgoal before
            subgoal_dist_after: (N,) distance to subgoal after
            arrived: (N,) bool — reached final goal
            collision: (N,) bool — collision happened
            steps: int — Worker steps taken
            actual_delta: (N, 2) actual movement vector
        """
        N = len(dist_before)

        # 1. Progress toward final goal (primary signal)
        progress = dist_before - dist_after  # (N,) positive = good

        # 2. Subgoal tracking reward (did Worker reach the subgoal?)
        subgoal_reached = subgoal_dist_after < self.subgoal_reached_threshold  # v8: unified 0.30m

        # 3. Hindsight reward: direction alignment
        # If Manager chose a direction that aligns with goal direction, reward it
        # Even if Worker didn't reach final goal
        goal_direction = goal_abs - current_pos  # (N, 2)
        goal_direction_norm = goal_direction / (np.linalg.norm(goal_direction, axis=1, keepdims=True) + 1e-6)

        actual_direction = actual_delta  # (N, 2)
        actual_norm = actual_direction / (np.linalg.norm(actual_direction, axis=1, keepdims=True) + 1e-6)

        # Cosine similarity: how much did Worker move toward goal?
        direction_alignment = np.sum(goal_direction_norm * actual_norm, axis=1)  # (N,)

        # 4. Distance-based reward shaping (100㎡ scale)
        distance_reward = 1.0 - dist_after / 10.0  # closer to goal = higher (0~1)

        # 5. Subgoal direction alignment (NEW: stronger direction signal)
        subgoal_direction = subgoal_abs - current_pos  # (N, 2)
        subgoal_dir_norm = subgoal_direction / (np.linalg.norm(subgoal_direction, axis=1, keepdims=True) + 1e-6)
        subgoal_alignment = np.sum(goal_direction_norm * subgoal_dir_norm, axis=1)  # (N,)

        # 6. Curiosity: grid-based visitation bonus (NEW)
        curiosity_bonus = np.zeros(N, dtype=np.float32)
        if hasattr(self, 'enable_curiosity') and self.enable_curiosity:
            curiosity_bonus = self._compute_curiosity_bonus(final_pos)

        # Combine rewards (v9: enhanced direction + curiosity)
        reward = torch.from_numpy(
            100.0 * progress                           # progress toward goal (strong signal)
            + 200.0 * direction_alignment              # v9: 80→200, much stronger direction signal
            + 150.0 * subgoal_alignment                # v9: NEW, subgoal direction alignment
            + 50.0 * distance_reward                   # proximity signal
            + 10.0 * subgoal_reached.astype(float)     # subgoal achievement
            + self.curiosity_scale * curiosity_bonus   # v9: NEW, exploration bonus
            - 0.05 * steps                             # efficiency penalty
        ).float()

        # Arrival bonus (large)
        reward[arrived] += 100.0

        # Collision penalty
        reward[collision] -= 5.0

        # Timeout penalty (for long-horizon planning)
        reward[~arrived & (steps >= self.env.max_steps - 1)] -= 15.0

        return reward

    @property
    def single_observation_space(self):
        return self.observation_space

    @property
    def single_action_space(self):
        return self.action_space

    # === A* Planner Integration ===

    def _plan_astar_paths(self):
        """Plan A* paths for all environments."""
        current_pos = self._get_absolute_positions()  # (N, 2)
        goal_abs = self.env.goals.numpy()  # (N, 2)

        # Get obstacles from env (if available)
        obstacles = []
        if hasattr(self.env, 'obstacles') and self.env.obstacles is not None:
            obs_np = self.env.obstacles.numpy()
            for i in range(obs_np.shape[0]):
                obstacles.append((obs_np[i, 0].item(), obs_np[i, 1].item(), obs_np[i, 2].item()))

        if obstacles:
            self.astar.set_obstacles(obstacles)

        for i in range(self.num_envs):
            start = (current_pos[i, 0], current_pos[i, 1])
            goal = (goal_abs[i, 0], goal_abs[i, 1])
            path = self.astar.plan(start, goal)
            if path:
                self.astar_paths[i] = self.astar.resample_path(path, interval=0.5)
            else:
                # Fallback: straight line
                self.astar_paths[i] = [start, goal]

    def _get_waypoint_info(self, current_pos, goal_abs):
        """
        Get waypoint info from A* path: relative dx, dy to lookahead point.
        Returns (N, 2) normalized numpy array.
        """
        N = current_pos.shape[0]
        waypoint_info = np.zeros((N, 2), dtype=np.float32)

        for i in range(N):
            if self.astar_paths[i] is None or len(self.astar_paths[i]) < 2:
                # Fallback: use goal as waypoint
                wp = goal_abs[i]
            else:
                # Find waypoint ~lookahead distance ahead on path
                path = self.astar_paths[i]
                cum_dist = 0.0
                wp = path[-1]  # default to end
                for j in range(1, len(path)):
                    seg_dist = np.sqrt((path[j][0] - path[j-1][0])**2 +
                                       (path[j][1] - path[j-1][1])**2)
                    cum_dist += seg_dist
                    if cum_dist >= self.waypoint_lookahead:
                        wp = path[j]
                        break

            dx = wp[0] - current_pos[i, 0]
            dy = wp[1] - current_pos[i, 1]
            # Normalize by goal scale (same as goal normalization)
            waypoint_info[i, 0] = dx / self._goal_scale
            waypoint_info[i, 1] = dy / self._goal_scale

        return waypoint_info

    # === Adaptive K / Subgoal Scale ===

    def _compute_adaptive_params(self, goal_dist, lidar_min):
        """
        Dynamically adjust K based on distance and obstacles.

        K is proportional to goal_dist: Worker needs ~goal_dist/0.025 steps.
        Worker speed ~0.025m/step for 0.35-0.45m subgoals.

        Close (<0.35m): K proportional to goal_dist
        Mid (0.35-1.5m): K=30
        Far (>1.5m): K=20
        Obstacle (lidar<0.3): scale *= 0.5
        """
        N = len(goal_dist)
        K = np.full(N, self.K_base, dtype=np.float32)
        scale = np.full(N, self.scale_base, dtype=np.float32)

        # K proportional to goal distance (Worker speed ~0.025m/step)
        close_mask = goal_dist < 0.35
        if close_mask.any():
            # Use goal_dist directly: Worker will be capped by subgoal distance
            K[close_mask] = np.ceil(goal_dist[close_mask] / 0.025 * 1.2)

        # Mid and far goals
        mid_mask = (goal_dist >= 0.35) & (goal_dist <= 1.5)
        far_mask = goal_dist > 1.5

        K[mid_mask] = 30;     scale[mid_mask] = 0.5
        K[far_mask] = 20;     scale[far_mask] = 0.8

        # Obstacle proximity
        obstacle_mask = lidar_min < 0.3
        scale[obstacle_mask] = np.minimum(scale[obstacle_mask], 0.25)

        # Clip to bounds
        K = np.clip(K, self.K_min, self.K_max).astype(int)
        scale = np.clip(scale, self.scale_min, self.scale_max)

        return K, scale

    # === Curiosity: Grid-based Visitation Bonus ===

    def _reset_curiosity(self):
        """Reset curiosity grids for all environments."""
        self.curiosity_grids = [{} for _ in range(self.num_envs)]

    def _compute_curiosity_bonus(self, positions):
        """
        Compute curiosity bonus based on state visitation frequency.
        New positions get high bonus, revisited positions get diminishing bonus.

        Args:
            positions: (N, 2) absolute positions
        Returns:
            bonus: (N,) float array
        """
        N = positions.shape[0]
        bonus = np.zeros(N, dtype=np.float32)

        for i in range(N):
            # Quantize to grid
            gx = int(positions[i, 0] / self.curiosity_grid_res)
            gy = int(positions[i, 1] / self.curiosity_grid_res)
            key = (gx, gy)

            count = self.curiosity_grids[i].get(key, 0)
            if count == 0:
                bonus[i] = 1.0  # new position: high bonus
            else:
                bonus[i] = max(0.0, 1.0 / (1.0 + count))  # diminishing returns

            self.curiosity_grids[i][key] = count + 1

        return bonus

    def close(self):
        self.env.close()
