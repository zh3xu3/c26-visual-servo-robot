#!/usr/bin/env python3
"""Quick test: send constant forward velocity and measure displacement."""
import os, sys, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env.isaac_nav_env import _init_isaac
_init_isaac(headless=True)

from isaacsim.core.utils.stage import add_reference_to_stage
from omni.isaac.core import World
from omni.isaac.core.robots import Robot
from pxr import PhysicsSchemaTools, Gf
import numpy as np

world = World(stage_units_in_meters=1.0, physics_dt=0.05, rendering_dt=0.05)
PhysicsSchemaTools.addGroundPlane(world.stage, '/World/Ground', 'Z', 100.0, Gf.Vec3f(0,0,0), Gf.Vec3f(0.5,0.5,0.5))

usd_path = os.path.join(os.path.dirname(__file__), '..', 'assets', 'usd', 'c26.usd')
add_reference_to_stage(usd_path=usd_path, prim_path='/World/C26')
robot = world.scene.add(Robot(prim_path='/World/C26', name='c26_robot'))

world.reset()
robot.set_world_pose(position=np.array([0.0, 0.0, 0.06]))
robot.set_linear_velocity(np.zeros(3))
robot.set_angular_velocity(np.zeros(3))
world.step(render=False)

print("Step | Position (x,y) | Velocity (vx,vy)")
for i in range(100):
    # Constant forward velocity
    robot.set_linear_velocity(np.array([1.0, 0.0, 0.0]))
    robot.set_angular_velocity(np.zeros(3))
    world.step(render=False)

    pos, _ = robot.get_world_pose()
    vel = robot.get_linear_velocity()
    if i % 5 == 0:
        print(f"{i:4d} | ({pos[0]:.4f}, {pos[1]:.4f}) | ({vel[0]:.4f}, {vel[1]:.4f})")

print(f"\nFinal position: ({pos[0]:.4f}, {pos[1]:.4f})")
print(f"Expected (1.0 m/s * 5.0s): (5.0, 0.0)")
print(f"Actual displacement: {pos[0]:.4f}m in 5.0s = {pos[0]/5.0:.4f} m/s")

from isaacsim import SimulationApp
# Clean shutdown handled by SimulationApp
