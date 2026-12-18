#!/usr/bin/env python3
"""Parallel navigation environment: 64 robots in one Isaac Sim scene."""
import os
import math
import numpy as np
import torch
import gymnasium as gym
from gymnasium import spaces

_isaac_initialized = False
_app = None


def _init_isaac(headless=True):
    global _isaac_initialized, _app
    if _isaac_initialized:
        return
    from isaacsim import SimulationApp
    experience = os.path.join(os.path.dirname(__file__), '..', '..', 'c26_nav.kit')
    experience = os.path.abspath(experience)
    _app = SimulationApp({'headless': headless, 'experience': experience})
    _isaac_initialized = True


class ParallelNavEnv:
    """Vectorized nav env: N robots in one Isaac Sim scene."""

    def __init__(self, num_envs=64, num_rays=180, max_range=10.0,
                 dt=0.05, max_steps=500, goal_range=5.0, difficulty=0.0,
                 env_spacing=4.0, headless=True):
        _init_isaac(headless)

        from omni.isaac.core import World
        from isaacsim.core.utils.stage import add_reference_to_stage
        from omni.isaac.core.robots import Robot
        from pxr import PhysicsSchemaTools, Gf, UsdGeom, UsdPhysics

        self.num_envs = num_envs
        self.num_rays = num_rays
        self.max_range = max_range
        self.dt = dt
        self.max_steps = max_steps
        self.base_goal_range = goal_range
        self.difficulty = difficulty
        self.env_spacing = env_spacing

        # Grid layout
        self.grid_cols = int(math.ceil(math.sqrt(num_envs)))
        self.grid_rows = int(math.ceil(num_envs / self.grid_cols))

        # Obs/act spaces (single env)
        self.obs_dim = num_rays + 6 + 3 + 1  # +1 for heading_error
        self.single_observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.obs_dim,), dtype=np.float32
        )
        self.single_action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(3,), dtype=np.float32
        )

        self.world = World(stage_units_in_meters=1.0, physics_dt=dt, rendering_dt=dt)
        stage = self.world.stage

        # Ground plane
        PhysicsSchemaTools.addGroundPlane(
            stage, '/World/Ground', 'Z', 200.0,
            Gf.Vec3f(0, 0, 0), Gf.Vec3f(0.5, 0.5, 0.5)
        )

        # USD path for robot
        usd_path = os.path.join(os.path.dirname(__file__), '..', 'assets', 'usd', 'c26.usd')
        usd_path = os.path.abspath(usd_path)

        # Create robots and obstacles for each env
        self.robots = []
        self.env_origins = []  # (x, y) center of each env
        self.obstacle_prims = []  # list of list of prim paths per env

        for i in range(num_envs):
            row = i // self.grid_cols
            col = i % self.grid_cols
            ox = col * env_spacing
            oy = row * env_spacing
            self.env_origins.append((ox, oy))

            # Add robot
            prim_path = f'/World/env_{i}/C26'
            add_reference_to_stage(usd_path=usd_path, prim_path=prim_path)
            robot = self.world.scene.add(
                Robot(prim_path=prim_path, name=f'c26_{i}')
            )
            self.robots.append(robot)

            # Placeholder for obstacle prims
            self.obstacle_prims.append([])

        # Pre-compute ray directions
        angles = 2.0 * np.pi * np.arange(num_rays) / num_rays
        self._ray_dirs_base = np.zeros((num_rays, 3), dtype=np.float32)
        self._ray_dirs_base[:, 0] = np.cos(angles)
        self._ray_dirs_base[:, 1] = np.sin(angles)

        # Observation normalization scales (for [-1, 1] range)
        self._obs_norm = {
            'lidar': max_range,          # LiDAR: [0, max_range] → [0, 1]
            'pos': 2.0,                 # v4: pos relative to origin, max ~1m → [-0.5, 0.5]
            'yaw': math.pi,              # yaw: [-π, π] → [-1, 1]
            'vel': 1.5,                  # linear vel: max ~1.5 m/s → [-1, 1]
            'ang_vel': 3.0,              # angular vel: max ~3.0 rad/s → [-1, 1]
            'goal': 5.0,                # e2e: goal dx/dy/dist, max ~5m → [-1, 1]
        }

        # Per-env state (torch tensors for batch computation)
        self._rng = np.random.default_rng(42)
        self.goals = torch.zeros((num_envs, 2), dtype=torch.float32)
        self.prev_dists = torch.zeros(num_envs, dtype=torch.float32)
        self.prev_actions = torch.zeros((num_envs, 3), dtype=torch.float32)
        self.step_counts = torch.zeros(num_envs, dtype=torch.int32)
        self.stuck_counters = torch.zeros(num_envs, dtype=torch.int32)
        self.prev_positions = torch.zeros((num_envs, 2), dtype=torch.float32)
        self._env_origins_t = torch.tensor(self.env_origins, dtype=torch.float32)  # (N, 2)

        # Reward coefficients v4: strong distance pressure + heading alignment
        self.reward_coeff = {
            'progress_reward': 15.0,      # PBRS: prev_dist - curr_dist (main signal)
            'regression_penalty': 0.0,    # removed: progress already penalizes regression
            'collision_penalty': -3.0,    # reduced: was -5.0, too strong → agent freezes
            'arrival_bonus': 200.0,       # strong arrival signal
            'smoothness_penalty': -0.05,  # action smoothness (squared)
            'rotation_penalty': -0.05,    # heading reward encourages some rotation
            'time_penalty': -0.005,       # time pressure
            'arrival_threshold': 0.20,    # e2e: keep at 0.20m
            'distance_reward': 2.0,       # v4: strong constant pressure (was 0.1)
            'heading_reward': 1.0,        # v4: stronger heading guidance (was 0.5)
            'timeout_penalty_scale': 1.5, # timeout penalty
        }

        # Current goal range for reference
        self.goal_min_dist = 0.15
        self.goal_max_dist = 0.25

    def _env_origin(self, idx):
        return self.env_origins[idx]

    def _clear_obstacles(self, env_idx):
        stage = self.world.stage
        for prim_path in self.obstacle_prims[env_idx]:
            if stage.GetPrimAtPath(prim_path).IsValid():
                stage.RemovePrim(prim_path)
        self.obstacle_prims[env_idx] = []

    def _add_obstacles(self, env_idx):
        from pxr import UsdGeom, UsdPhysics, Gf
        stage = self.world.stage
        ox, oy = self._env_origin(env_idx)
        goal = self.goals[env_idx].numpy()
        num_obs = round(4 * self.difficulty) if self.difficulty > 0 else 0
        for j in range(num_obs):
            # Retry up to 10 times to find a valid position
            for _ in range(10):
                x = ox + self._rng.uniform(-1.5, 1.5)
                y = oy + self._rng.uniform(-1.5, 1.5)
                # Skip if too close to env center (robot spawn)
                if abs(x - ox) < 0.8 and abs(y - oy) < 0.8:
                    continue
                # Skip if too close to goal (within 0.3m)
                if math.sqrt((x - goal[0])**2 + (y - goal[1])**2) < 0.3:
                    continue
                break
            w = self._rng.uniform(0.2, 0.5)
            path = f'/World/env_{env_idx}/Obstacle_{j}'
            box = UsdGeom.Cube.Define(stage, path)
            box.AddTranslateOp().Set(Gf.Vec3d(float(x), float(y), 0.5))
            box.CreateSizeAttr(float(w))
            UsdPhysics.CollisionAPI.Apply(box.GetPrim())
            self.obstacle_prims[env_idx].append(path)

    def _reset_env(self, env_idx):
        """Reset a single environment."""
        ox, oy = self._env_origin(env_idx)

        # New goal
        goal_range = 1.5 + (self.base_goal_range - 1.5) * self.difficulty
        angle = self._rng.uniform(0, 2 * math.pi)
        r = self._rng.uniform(1.0, goal_range)
        self.goals[env_idx] = torch.tensor([ox + r * math.cos(angle), oy + r * math.sin(angle)])

        # Clear and regenerate obstacles
        self._clear_obstacles(env_idx)
        self._add_obstacles(env_idx)

        # Reset robot pose
        robot = self.robots[env_idx]
        robot.set_world_pose(position=np.array([ox, oy, 0.06]))
        robot.set_linear_velocity(np.zeros(3))
        robot.set_angular_velocity(np.zeros(3))

        # Domain randomization: mass ±10%, friction ±15%
        if self.difficulty > 0:
            try:
                from pxr import UsdPhysics
                prim = robot.prim
                # Mass perturbation via USD attribute
                mass_api = UsdPhysics.MassAPI(prim)
                if mass_api:
                    mass_attr = prim.GetAttribute('physics:mass')
                    if mass_attr and mass_attr.HasValue():
                        base_mass = mass_attr.Get()
                        noise = self._rng.uniform(0.9, 1.1)
                        mass_attr.Set(float(base_mass * noise))
                # Friction perturbation (ground plane)
                ground_prim = self.world.stage.GetPrimAtPath('/World/Ground')
                if ground_prim and ground_prim.IsValid():
                    friction_attr = ground_prim.GetAttribute('physics:staticFriction')
                    if friction_attr and friction_attr.HasValue():
                        base_friction = friction_attr.Get()
                        noise = self._rng.uniform(0.85, 1.15)
                        friction_attr.Set(float(base_friction * noise))
            except Exception:
                pass  # Skip domain randomization if API not available

        # Reset state
        self.prev_actions[env_idx] = 0.0
        self.step_counts[env_idx] = 0
        self.stuck_counters[env_idx] = 0
        self.prev_positions[env_idx] = torch.tensor([ox, oy])

        # Step once to apply
        self.world.step(render=False)

        # Update prev_dist (relative to env origin)
        goal_rel = self.goals[env_idx] - self._env_origins_t[env_idx]
        self.prev_dists[env_idx] = torch.norm(torch.tensor([0.0, 0.0]) - goal_rel)

    def _get_lidar_batch(self):
        """Batch LiDAR raycast for all envs. Returns (num_envs, num_rays)."""
        from omni.physx import get_physx_scene_query_interface
        query = get_physx_scene_query_interface()

        N = self.num_envs
        R = self.num_rays
        scans = np.full((N, R), self.max_range, dtype=np.float32)

        # Batch: collect all origins and directions first, then raycast
        origins = np.empty((N, 3), dtype=np.float32)
        all_dirs = np.empty((N, R, 3), dtype=np.float32)

        for i in range(N):
            pos, orient = self.robots[i].get_world_pose()
            x, y, z, w = orient
            yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
            cos_yaw, sin_yaw = math.cos(yaw), math.sin(yaw)

            origins[i] = [float(pos[0]), float(pos[1]), float(pos[2] + 0.1)]
            # Vectorized rotation: all rays at once
            all_dirs[i, :, 0] = cos_yaw * self._ray_dirs_base[:, 0] - sin_yaw * self._ray_dirs_base[:, 1]
            all_dirs[i, :, 1] = sin_yaw * self._ray_dirs_base[:, 0] + cos_yaw * self._ray_dirs_base[:, 1]
            all_dirs[i, :, 2] = self._ray_dirs_base[:, 2]

        # Batch raycast: try batch API first, fallback to loop
        try:
            batch_result = query.raycast_closest_batch(
                origins.tolist(), all_dirs.reshape(-1, 3).tolist(), [self.max_range] * (N * R)
            )
            if batch_result:
                for idx, hit in enumerate(batch_result):
                    if hit and hit.get('hit'):
                        scans[idx // R, idx % R] = hit['distance']
                return scans
        except (AttributeError, TypeError):
            pass  # Batch API not available, use optimized loop

        # Optimized loop: pre-computed dirs, minimal Python overhead
        for i in range(N):
            o = origins[i].tolist()
            d_flat = all_dirs[i].tolist()
            for j in range(R):
                hit = query.raycast_closest(o, d_flat[j], self.max_range)
                if hit and hit['hit']:
                    scans[i, j] = hit['distance']

        return scans

    def _get_obs_batch(self):
        """Get observations for all envs. Returns (num_envs, obs_dim) tensor."""
        import time
        t0 = time.time()
        lidars = self._get_lidar_batch()  # numpy (N, R)
        t1 = time.time()
        if t1 - t0 > 2.0:
            print(f'  LiDAR batch: {t1-t0:.1f}s', flush=True)
        obs = torch.zeros(self.num_envs, self.obs_dim)

        for i in range(self.num_envs):
            pos, orient = self.robots[i].get_world_pose()
            vel = self.robots[i].get_linear_velocity()
            ang_vel = self.robots[i].get_angular_velocity()

            x, y, z, w = orient
            yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

            goal_dx = self.goals[i, 0].item() - pos[0]
            goal_dy = self.goals[i, 1].item() - pos[1]
            goal_dist = math.sqrt(goal_dx**2 + goal_dy**2)

            obs[i, :self.num_rays] = torch.from_numpy(lidars[i])
            # Use relative position (relative to env origin)
            ox, oy = self._env_origin(i)
            # Heading error: angle between robot forward and goal direction
            goal_yaw = math.atan2(goal_dy, goal_dx)
            heading_err = math.atan2(math.sin(goal_yaw - yaw), math.cos(goal_yaw - yaw))
            obs[i, self.num_rays:self.num_rays+6] = torch.tensor([
                pos[0] - ox, pos[1] - oy, yaw, vel[0], vel[1], ang_vel[2]
            ])
            obs[i, self.num_rays+6:self.num_rays+9] = torch.tensor([goal_dx, goal_dy, goal_dist])
            obs[i, self.num_rays+9] = heading_err

        return obs

    def _get_reward_batch(self, obs, actions):
        """Compute rewards for all envs. v3: distance pressure + heading alignment."""
        N = self.num_envs
        rc = self.reward_coeff
        actions = actions.to(obs.device)
        arrival_threshold = rc['arrival_threshold']

        # obs: (N, obs_dim) tensor
        lidar = obs[:, :self.num_rays]                        # (N, R)
        pos = obs[:, self.num_rays:self.num_rays+2]           # (N, 2) relative to env origin
        ang_vel_z = obs[:, self.num_rays+5]                    # (N,)
        heading_err = obs[:, self.num_rays+9]                  # (N,) heading error in radians

        # Goal relative to env origin
        goal_rel = self.goals - self._env_origins_t            # (N, 2)

        # Distance and progress
        dists = torch.norm(pos - goal_rel, dim=1)             # (N,)
        progress = self.prev_dists - dists                     # (N,)
        self.prev_dists = dists.clone()

        # === Core reward: progress (PBRS) ===
        progress_reward = rc['progress_reward'] * progress     # (N,)

        # === Distance pressure: hot potato, every step far from goal hurts ===
        distance_reward = -rc['distance_reward'] * torch.clamp(dists, max=2.0)  # (N,) clamp for long-range

        # === Heading alignment: reward facing the goal ===
        heading_reward = rc['heading_reward'] * torch.cos(heading_err)  # (N,) [-0.5, +0.5]

        # === Collision penalty (simple: min lidar < threshold) ===
        lidar_min = lidar.min(dim=1).values                   # (N,)
        collision_penalty = torch.where(
            lidar_min < 0.05,   # v4: match done threshold — only penalize real collisions
            torch.tensor(rc['collision_penalty']),
            torch.zeros(N)
        )

        # === Arrival bonus ===
        arrival_bonus = torch.where(dists < arrival_threshold,
                                    torch.tensor(rc['arrival_bonus']), torch.tensor(0.0))

        # === Smoothness penalty ===
        prev_act = self.prev_actions.to(actions.device)
        action_diff_sq = torch.sum(torch.square(actions - prev_act), dim=1)
        smoothness_penalty = rc['smoothness_penalty'] * action_diff_sq

        # === Rotation penalty ===
        rotation_penalty = rc['rotation_penalty'] * torch.abs(ang_vel_z)

        # === Time penalty ===
        time_penalty = rc['time_penalty']

        # Total reward
        rewards = (progress_reward + distance_reward + heading_reward +
                   collision_penalty + arrival_bonus +
                   smoothness_penalty + rotation_penalty + time_penalty)

        # Timeout penalty
        done_mask = self._check_done_batch_mask(obs)
        failed = done_mask & (dists >= arrival_threshold)
        rewards[failed] -= rc['timeout_penalty_scale'] * dists[failed]

        return rewards

    def _check_done_batch_mask(self, obs):
        """Check done for all envs. Returns (num_envs,) bool tensor."""
        N = self.num_envs
        arrival_threshold = self.reward_coeff.get('arrival_threshold', 0.35)

        pos = obs[:, self.num_rays:self.num_rays+2]
        goal_rel = self.goals - self._env_origins_t
        dists = torch.norm(pos - goal_rel, dim=1)

        lidar = obs[:, :self.num_rays]
        lidar_min = lidar.min(dim=1).values

        arrived = dists < arrival_threshold
        collision = lidar_min < 0.01   # v10: 0.02→0.01, reduce false positives on robot body
        timeout = self.step_counts >= self.max_steps
        stuck = self.stuck_counters >= 100

        return arrived | collision | timeout | stuck

    def _get_dones_batch(self, obs):
        """Check dones for all envs. Fully vectorized. Returns (terminated, truncated) tensors."""
        arrival_threshold = self.reward_coeff.get('arrival_threshold', 0.35)

        pos = obs[:, self.num_rays:self.num_rays+2]
        goal_rel = self.goals - self._env_origins_t
        dists = torch.norm(pos - goal_rel, dim=1)

        lidar = obs[:, :self.num_rays]
        lidar_min = lidar.min(dim=1).values

        arrived = dists < arrival_threshold
        collision = lidar_min < 0.01   # v10: 0.02→0.01, reduce false positives on robot body
        timeout = self.step_counts >= self.max_steps
        stuck = self.stuck_counters >= 100

        terminated = (arrived | collision | stuck).float()
        truncated = (timeout & ~arrived & ~collision & ~stuck).float()

        # Diagnostic: log done events periodically with counts
        if not hasattr(self, '_done_stats'):
            self._done_stats = {'arrived': 0, 'collision': 0, 'stuck': 0, 'timeout': 0, 'total': 0}
        done_mask = (terminated + truncated) > 0
        for i in range(self.num_envs):
            if done_mask[i]:
                self._done_stats['total'] += 1
                if arrived[i]: self._done_stats['arrived'] += 1
                elif collision[i]: self._done_stats['collision'] += 1
                elif stuck[i]: self._done_stats['stuck'] += 1
                elif timeout[i]: self._done_stats['timeout'] += 1
        if not hasattr(self, '_done_log_step'):
            self._done_log_step = 0
        self._done_log_step += 1
        if self._done_log_step % 200 == 0 and self._done_stats['total'] > 0:
            s = self._done_stats
            print(f'  [DONE-STATS] total={s["total"]}, arrived={s["arrived"]}, collision={s["collision"]}, '
                  f'stuck={s["stuck"]}, timeout={s["timeout"]}', flush=True)

        return terminated, truncated, arrived.float()

    def reset(self):
        """Reset all envs. Returns (obs_tensor, info)."""
        import time
        t0 = time.time()
        self.world.reset()
        print(f'  world.reset: {time.time()-t0:.1f}s', flush=True)

        t1 = time.time()
        for i in range(self.num_envs):
            self._clear_obstacles(i)
            self._add_obstacles(i)
        print(f'  obstacles: {time.time()-t1:.1f}s', flush=True)

        t2 = time.time()
        for i in range(self.num_envs):
            self._reset_env(i)
        print(f'  reset_envs: {time.time()-t2:.1f}s', flush=True)

        t3 = time.time()
        self.world.step(render=False)
        print(f'  world.step: {time.time()-t3:.1f}s', flush=True)

        for i in range(self.num_envs):
            pos = self.robots[i].get_world_pose()[0]
            ox, oy = self._env_origin(i)
            goal_rel = self.goals[i] - self._env_origins_t[i]
            self.prev_dists[i] = torch.norm(
                torch.tensor([pos[0] - ox, pos[1] - oy]) - goal_rel
            )

        obs = self._get_obs_batch()
        return self._normalize_obs(obs), {}

    def step(self, actions):
        """Step all envs. actions: (num_envs, 3) tensor."""
        if isinstance(actions, torch.Tensor):
            actions = actions.detach().cpu()
            actions_np = actions.numpy()
        else:
            actions_np = actions
            actions = torch.from_numpy(actions)

        # Apply actions (higher speed to compensate for physics friction)
        for i in range(self.num_envs):
            a = np.clip(actions_np[i], -1.0, 1.0)
            vx, vy, omega = a[0] * 1.5, a[1] * 1.5, a[2] * 3.0
            self.robots[i].set_linear_velocity(np.array([vx, vy, 0.0]))
            self.robots[i].set_angular_velocity(np.array([0.0, 0.0, omega]))
            self.step_counts[i] += 1

        # Physics step
        self.world.step(render=False)

        # Get obs, rewards, dones (all tensors now)
        obs = self._get_obs_batch()
        rewards = self._get_reward_batch(obs, actions)
        terminated, truncated, arrived = self._get_dones_batch(obs)

        # Save prev_actions
        self.prev_actions = actions.clone()

        # Update stuck counters (vectorized)
        pos = obs[:, self.num_rays:self.num_rays+2]
        movement = torch.norm(pos - self.prev_positions, dim=1)
        ang_vel_z = torch.abs(obs[:, self.num_rays + 5])
        moving = (movement >= 0.005) | (ang_vel_z >= 0.1)
        self.stuck_counters[moving] = 0
        self.stuck_counters[~moving] += 1
        self.prev_positions = pos.clone()

        # Return terminal obs (before reset) — PPO needs this for GAE
        terminal_obs = obs.clone()

        # Auto-reset done envs (after saving terminal obs)
        done_mask = (terminated + truncated) > 0
        for i in range(self.num_envs):
            if done_mask[i]:
                self._reset_env(i)
                obs[i] = self._get_obs_single(i)

        # Normalize obs for neural network (reward was computed on raw values)
        obs = self._normalize_obs(obs)
        terminal_obs = self._normalize_obs(terminal_obs)

        return (obs,
                rewards.unsqueeze(1),
                terminated.unsqueeze(1),
                truncated.unsqueeze(1),
                {"terminal_observation": terminal_obs, "arrived": arrived})

    def _get_obs_single(self, idx):
        """Get observation for a single env. Returns tensor."""
        pos, orient = self.robots[idx].get_world_pose()
        vel = self.robots[idx].get_linear_velocity()
        ang_vel = self.robots[idx].get_angular_velocity()

        x, y, z, w = orient
        yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

        # LiDAR for this env
        from omni.physx import get_physx_scene_query_interface
        query = get_physx_scene_query_interface()
        cos_yaw, sin_yaw = math.cos(yaw), math.sin(yaw)
        rot = np.array([[cos_yaw, -sin_yaw], [sin_yaw, cos_yaw]], dtype=np.float32)
        dirs = self._ray_dirs_base.copy()
        dirs[:, :2] = dirs[:, :2] @ rot.T

        origin = [float(pos[0]), float(pos[1]), float(pos[2] + 0.1)]
        scan = np.full(self.num_rays, self.max_range, dtype=np.float32)
        for j in range(self.num_rays):
            d = dirs[j].tolist()
            hit = query.raycast_closest(origin, d, self.max_range)
            if hit and hit['hit']:
                scan[j] = hit['distance']

        goal_dx = self.goals[idx, 0].item() - pos[0]
        goal_dy = self.goals[idx, 1].item() - pos[1]
        goal_dist = math.sqrt(goal_dx**2 + goal_dy**2)
        goal_yaw = math.atan2(goal_dy, goal_dx)
        heading_err = math.atan2(math.sin(goal_yaw - yaw), math.cos(goal_yaw - yaw))

        obs = torch.zeros(self.obs_dim)
        obs[:self.num_rays] = torch.from_numpy(scan)
        ox, oy = self._env_origin(idx)
        obs[self.num_rays:self.num_rays+6] = torch.tensor([
            pos[0] - ox, pos[1] - oy, yaw, vel[0], vel[1], ang_vel[2]
        ])
        obs[self.num_rays+6:self.num_rays+9] = torch.tensor([goal_dx, goal_dy, goal_dist])
        obs[self.num_rays+9] = heading_err
        return obs

    def _normalize_obs(self, obs):
        """Normalize obs to [-1, 1] range for neural network input."""
        n = self._obs_norm
        obs_norm = obs.clone()
        obs_norm[:, :self.num_rays] = obs[:, :self.num_rays] / n['lidar']       # LiDAR: [0, 1]
        obs_norm[:, self.num_rays:self.num_rays+2] = obs[:, self.num_rays:self.num_rays+2] / n['pos']  # pos
        obs_norm[:, self.num_rays+2] = obs[:, self.num_rays+2] / n['yaw']       # yaw: [-1, 1]
        obs_norm[:, self.num_rays+3:self.num_rays+5] = obs[:, self.num_rays+3:self.num_rays+5] / n['vel']  # vel
        obs_norm[:, self.num_rays+5] = obs[:, self.num_rays+5] / n['ang_vel']   # ang_vel
        obs_norm[:, self.num_rays+6:self.num_rays+9] = obs[:, self.num_rays+6:self.num_rays+9] / n['goal']  # goal dx/dy/dist
        obs_norm[:, self.num_rays+9] = obs[:, self.num_rays+9] / math.pi        # heading_err: [-1, 1]
        return obs_norm

    def set_difficulty(self, difficulty):
        self.difficulty = difficulty

    def set_goal_range(self, min_dist, max_dist):
        """Update goal range for dynamic reward shaping."""
        self.goal_min_dist = min_dist
        self.goal_max_dist = max_dist

    def update_reward_coeff(self, coeff_dict):
        for k, v in coeff_dict.items():
            if k in self.reward_coeff:
                self.reward_coeff[k] = v

    def close(self):
        pass

    @property
    def observation_space(self):
        return self.single_observation_space

    @property
    def action_space(self):
        return self.single_action_space
