#!/usr/bin/env python3
"""Isaac Sim Gymnasium environment for C26 LiDAR-only navigation."""
import os
import math
import numpy as np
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


def _add_obstacles(stage, rng, num_obstacles=4):
    """Add random box obstacles to the scene."""
    from pxr import UsdGeom, UsdPhysics, Gf
    obstacles = []
    for i in range(num_obstacles):
        x = rng.uniform(-3.0, 3.0)
        y = rng.uniform(-3.0, 3.0)
        # Skip if too close to origin (robot spawn)
        if abs(x) < 0.8 and abs(y) < 0.8:
            continue
        w = rng.uniform(0.2, 0.5)
        h = rng.uniform(0.2, 0.5)
        path = f'/World/Obstacle_{i}'
        box = UsdGeom.Cube.Define(stage, path)
        box.AddTranslateOp().Set(Gf.Vec3d(float(x), float(y), 0.5))
        box.CreateSizeAttr(float(max(w, h)))
        UsdPhysics.CollisionAPI.Apply(box.GetPrim())
        obstacles.append((x, y))
    return obstacles


class IsaacNavEnv(gym.Env):
    metadata = {'render_modes': []}

    def __init__(self, headless=True, num_lidar_rays=180, max_range=10.0,
                 dt=0.05, max_steps=300, goal_range=2.0, difficulty=0.0):
        super().__init__()
        _init_isaac(headless)

        from omni.isaac.core import World
        from isaacsim.core.utils.stage import add_reference_to_stage
        from omni.isaac.core.robots import Robot
        from pxr import PhysicsSchemaTools, Gf

        self.num_rays = num_lidar_rays
        self.max_range = max_range
        self.dt = dt
        self.max_steps = max_steps
        self.base_goal_range = goal_range
        self.difficulty = difficulty  # 0.0=easiest, 1.0=full difficulty

        # Obs: lidar + 6 proprio + 3 goal-relative (dx, dy, dist)
        self.obs_dim = num_lidar_rays + 6 + 3
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(3,), dtype=np.float32
        )

        self.world = World(stage_units_in_meters=1.0, physics_dt=dt, rendering_dt=dt)

        PhysicsSchemaTools.addGroundPlane(
            self.world.stage, '/World/Ground', 'Z', 100.0,
            Gf.Vec3f(0, 0, 0), Gf.Vec3f(0.5, 0.5, 0.5)
        )

        self._rng = np.random.default_rng(42)
        self.obstacles = []  # Will be created in reset()

        usd_path = os.path.join(os.path.dirname(__file__), '..', 'assets', 'usd', 'c26.usd')
        add_reference_to_stage(usd_path=usd_path, prim_path='/World/C26')
        self.robot = self.world.scene.add(
            Robot(prim_path='/World/C26', name='c26_robot')
        )

        # Pre-compute ray directions (unit vectors at each angle, z=0)
        # Avoids recomputing sin/cos every step
        angles = 2.0 * np.pi * np.arange(self.num_rays) / self.num_rays
        self._ray_dirs_base = np.zeros((self.num_rays, 3), dtype=np.float32)
        self._ray_dirs_base[:, 0] = np.cos(angles)
        self._ray_dirs_base[:, 1] = np.sin(angles)

        self.step_count = 0
        self.goal = np.array([2.0, 2.0])
        self.prev_dist = 0.0
        self.prev_action = np.zeros(3)
        self._stuck_counter = 0
        self._prev_pos = np.zeros(2)

        # Reward coefficients (overridable by auto_tune)
        self.reward_coeff = {
            'progress_reward': 5.0,
            'vel_reward': 1.0,
            'heading_reward': 0.3,
            'collision_penalty': -5.0,
            'arrival_bonus': 100.0,
            'proximity_bonus': 3.0,
            'smoothness_penalty': -0.05,
            'time_penalty': -0.05,
        }

    def _clear_obstacles(self):
        """Remove all obstacle prims from the USD stage."""
        stage = self.world.stage
        for i in range(10):
            path = f'/World/Obstacle_{i}'
            if stage.GetPrimAtPath(path).IsValid():
                stage.RemovePrim(path)

    def _get_lidar(self):
        from omni.physx import get_physx_scene_query_interface
        pos, orient = self.robot.get_world_pose()
        x, y, z, w = orient
        yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

        # Rotate pre-computed base directions by current yaw
        cos_yaw, sin_yaw = math.cos(yaw), math.sin(yaw)
        rot = np.array([[cos_yaw, -sin_yaw], [sin_yaw, cos_yaw]], dtype=np.float32)
        dirs = self._ray_dirs_base.copy()
        dirs[:, :2] = dirs[:, :2] @ rot.T

        scan = np.full(self.num_rays, self.max_range, dtype=np.float32)
        origin = [float(pos[0]), float(pos[1]), float(pos[2] + 0.1)]
        query = get_physx_scene_query_interface()

        for i in range(self.num_rays):
            d = dirs[i].tolist()
            hit = query.raycast_closest(origin, d, self.max_range)
            if hit and hit['hit']:
                scan[i] = hit['distance']

        return scan

    def _get_obs(self):
        lidar = self._get_lidar()

        pos, orient = self.robot.get_world_pose()
        vel = self.robot.get_linear_velocity()
        ang_vel = self.robot.get_angular_velocity()

        x, y, z, w = orient
        yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

        proprio = np.array([pos[0], pos[1], yaw, vel[0], vel[1], ang_vel[2]], dtype=np.float32)

        # Goal-relative features (in robot frame)
        goal_dx = self.goal[0] - pos[0]
        goal_dy = self.goal[1] - pos[1]
        goal_dist = math.sqrt(goal_dx**2 + goal_dy**2)
        goal_relative = np.array([goal_dx, goal_dy, goal_dist], dtype=np.float32)

        return np.concatenate([lidar, proprio, goal_relative])

    def _get_reward(self, obs, action):
        lidar = obs[:self.num_rays]
        pos = obs[-6:-4]
        yaw = obs[-5]
        vel_xy = obs[-4:-2]

        dist = np.linalg.norm(pos - self.goal)
        progress = self.prev_dist - dist
        self.prev_dist = dist

        goal_dir = self.goal - pos
        goal_dir_norm = goal_dir / (np.linalg.norm(goal_dir) + 1e-6)

        rc = self.reward_coeff

        # 1. PBRS progress
        progress_reward = rc['progress_reward'] * progress

        # 2. Velocity alignment toward goal
        vel_alignment = vel_xy[0] * goal_dir_norm[0] + vel_xy[1] * goal_dir_norm[1]
        vel_reward = rc['vel_reward'] * vel_alignment

        # 3. Heading
        goal_yaw = math.atan2(goal_dir[1], goal_dir[0])
        heading_err = abs(math.atan2(math.sin(goal_yaw - yaw), math.cos(goal_yaw - yaw)))
        heading_reward = rc['heading_reward'] * math.cos(heading_err)

        # 4. Obstacle proximity penalty (graduated, stronger)
        min_lidar = np.min(lidar)
        if min_lidar < 0.12:
            collision_penalty = rc['collision_penalty']
        elif min_lidar < 0.3:
            collision_penalty = (rc['collision_penalty'] / 3.0) * (0.3 - min_lidar) / 0.18
        else:
            collision_penalty = 0.0

        # 5. Arrival (stronger terminal signal)
        arrival_bonus = 0.0
        if dist < 0.3:
            arrival_bonus = rc['arrival_bonus']

        # 6. Proximity bonus (dense signal near goal)
        proximity_bonus = 0.0
        if dist < 0.5:
            proximity_bonus = rc['proximity_bonus'] * (1.0 - dist / 0.5)

        # 7. Smoothness penalty
        action_diff = np.linalg.norm(action - self.prev_action)
        smoothness_penalty = rc['smoothness_penalty'] * action_diff

        # 8. Time penalty
        time_penalty = rc['time_penalty']

        reward = (progress_reward + vel_reward + heading_reward +
                  collision_penalty + arrival_bonus + proximity_bonus +
                  smoothness_penalty + time_penalty)
        return reward

    def _check_done(self, obs):
        pos = obs[-6:-4]
        dist = np.linalg.norm(pos - self.goal)
        if dist < 0.3:
            return True  # Early termination on arrival
        if self.step_count >= self.max_steps:
            return True
        # Collision termination
        lidar = obs[:self.num_rays]
        if np.min(lidar) < 0.1:
            return True
        # Stuck detection: only if both linear AND angular velocity are low
        movement = np.linalg.norm(pos - self._prev_pos)
        ang_vel_z = abs(obs[self.num_rays + 5])
        if movement < 0.01 and ang_vel_z < 0.2:
            self._stuck_counter += 1
        else:
            self._stuck_counter = 0
        self._prev_pos = pos.copy()
        if self._stuck_counter >= 50:
            return True
        return False

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.step_count = 0

        # Curriculum: goal range scales from 1.5 to base_goal_range
        goal_range = 1.5 + (self.base_goal_range - 1.5) * self.difficulty
        angle = self.np_random.uniform(0, 2 * math.pi)
        r = self.np_random.uniform(1.0, goal_range)
        self.goal = np.array([r * math.cos(angle), r * math.sin(angle)])

        self.world.reset()

        # Regenerate obstacles based on current difficulty
        self._clear_obstacles()
        num_obstacles = round(4 * self.difficulty) if self.difficulty > 0 else 0
        self.obstacles = _add_obstacles(self.world.stage, self._rng, num_obstacles)

        self.robot.set_world_pose(position=np.array([0.0, 0.0, 0.06]))
        self.robot.set_linear_velocity(np.zeros(3))
        self.robot.set_angular_velocity(np.zeros(3))
        self.prev_action = np.zeros(3)
        self._stuck_counter = 0
        self._prev_pos = np.zeros(2)

        # Step once to apply pose/velocity changes
        self.world.step(render=False)

        obs = self._get_obs()
        self._prev_pos = obs[-6:-4].copy()
        self.prev_dist = np.linalg.norm(obs[-6:-4] - self.goal)
        return obs, {}

    def step(self, action):
        self.step_count += 1

        action = np.clip(action, -1.0, 1.0)
        vx = action[0] * 1.0  # max 1.0 m/s
        vy = action[1] * 1.0
        omega = action[2] * 1.5  # max 1.5 rad/s

        self.robot.set_linear_velocity(np.array([vx, vy, 0.0]))
        self.robot.set_angular_velocity(np.array([0.0, 0.0, omega]))

        self.world.step(render=False)

        obs = self._get_obs()
        reward = self._get_reward(obs, action)
        done = self._check_done(obs)
        # Timeout penalty: if done but not arrived, penalize based on remaining distance
        if done and np.linalg.norm(obs[-6:-4] - self.goal) >= 0.3:
            dist = np.linalg.norm(obs[-6:-4] - self.goal)
            reward -= 10.0 * dist  # Penalty proportional to final distance
        self.prev_action = action.copy()
        return obs, reward, done, False, {}

    def set_difficulty(self, difficulty):
        """Update difficulty. Obstacles regenerate on next reset()."""
        self.difficulty = difficulty

    def update_reward_coeff(self, coeff_dict):
        """Update reward coefficients from auto_tune dict."""
        for k, v in coeff_dict.items():
            if k in self.reward_coeff:
                self.reward_coeff[k] = v

    def close(self):
        pass  # Don't close SimulationApp — it's shared
