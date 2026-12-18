"""Known-map world-velocity projection preserving a conservative chassis margin."""
import math
import numpy as np
from navigation_optimization.planner_guidance import PlannerBlocked


def project_velocity(position,velocity,obstacles,horizon,margin=.05):
    position=np.asarray(position,dtype=float);velocity=np.asarray(velocity,dtype=float)
    if not np.isfinite(position).all() or not np.isfinite(velocity).all() or horizon<=0:
        raise ValueError('finite geometry and positive horizon required')
    if np.linalg.norm(velocity)<1e-9:return velocity.copy()
    normals=[];lower=[]
    for x,y,radius in obstacles:
        if not np.isfinite([x,y,radius]).all() or radius<0:raise ValueError('invalid map obstacle')
        difference=position-[x,y];distance=float(np.linalg.norm(difference))
        if distance<1e-9:raise PlannerBlocked('robot at obstacle center')
        clearance=distance-(math.hypot(.475,.37)/2+margin+math.sqrt(2)*radius)
        normals.append(difference/distance);lower.append(-clearance/horizon)
    if not normals:return velocity.copy()
    normals=np.array(normals);lower=np.array(lower)
    candidates=[velocity,np.zeros(2)]
    for normal,bound in zip(normals,lower):candidates.append(velocity+normal*(bound-np.dot(normal,velocity)))
    for i in range(len(normals)):
        for j in range(i):
            matrix=normals[[i,j]]
            if abs(np.linalg.det(matrix))>1e-9:candidates.append(np.linalg.solve(matrix,lower[[i,j]]))
    valid=[candidate for candidate in candidates if np.all(normals@candidate>=lower-1e-8)]
    if not valid:raise PlannerBlocked('no feasible clearance velocity')
    return min(valid,key=lambda candidate:float(np.sum((candidate-velocity)**2)))


def install_clearance_guard(raw):
    if getattr(raw,'_clearance_guard_installed',False):raise ValueError('clearance guard already installed')
    stats={'projected_commands':0,'margin_m':.15};horizon=max(.2,raw.dt*(raw.cmd_delay_max_steps+1))
    for index,robot in enumerate(raw.robots):
        original=robot.set_linear_velocity
        def velocity(value,index=index,robot=robot,original=original):
            value=np.array(value,dtype=float,copy=True)
            safe=project_velocity(robot.get_world_pose()[0][:2],value[:2],raw.obstacles[index],horizon,margin=.15)
            if np.linalg.norm(safe-value[:2])>1e-7:stats['projected_commands']+=1
            value[:2]=safe;return original(value)
        robot.set_linear_velocity=velocity
    raw._clearance_guard_stats=stats;raw._clearance_guard_installed=True
