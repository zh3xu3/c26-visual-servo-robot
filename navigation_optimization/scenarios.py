"""Deterministic near-path fixtures, retaining object sizes and arena bounds."""
import numpy as np


def near_path_layout(obstacles,origin,goal,rng):
    if not obstacles:return []
    origin=np.asarray(origin,dtype=float);goal=np.asarray(goal,dtype=float)
    delta=goal-origin;distance=float(np.linalg.norm(delta))
    if distance<1.5:raise ValueError('goal too short for near-path fixture')
    direction=delta/distance;lateral=np.array([-direction[1],direction[0]])
    rows=[]
    for obstacle,along in zip(obstacles,np.linspace(.85,distance-.75,len(obstacles))):
        point=origin+direction*along+lateral*rng.uniform(-.25,.25)
        rows.append((float(point[0]),float(point[1]),float(obstacle[2])))
    return rows


def install_near_path_layout(raw):
    original=raw._add_obstacles
    def add(index):
        original(index)
        goal=raw.goals[index].detach().cpu().numpy()
        rows=near_path_layout(raw.obstacles[index],raw._env_origin(index),goal,raw._rng)
        from pxr import Gf
        for path,(x,y,_) in zip(raw.obstacle_prims[index],rows):
            attribute=raw.world.stage.GetPrimAtPath(path).GetAttribute('xformOp:translate')
            previous=attribute.Get();attribute.Set(Gf.Vec3d(x,y,float(previous[2])))
        raw.obstacles[index]=rows
    raw._add_obstacles=add
