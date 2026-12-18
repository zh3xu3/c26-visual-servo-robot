"""Conservative known-map A* subgoals for the existing neural local Worker."""
import math
from numbers import Real
import numpy as np


class PlannerBlocked(RuntimeError):pass


class PlannerValidationFailed(PlannerBlocked):pass


def snap_free(planner,point):
    if not hasattr(planner,'world_to_grid'):return tuple(point)
    gx,gy=planner.world_to_grid(*point)
    if np.linalg.norm(np.asarray(planner.grid_to_world(gx,gy))-point)>.1:
        raise PlannerBlocked('pose outside planned map')
    if planner.is_valid(gx,gy):return tuple(point)
    candidates=[planner.grid_to_world(x,y) for x in range(gx-2,gx+3) for y in range(gy-2,gy+3) if planner.is_valid(x,y)]
    candidates=[candidate for candidate in candidates if np.linalg.norm(np.asarray(candidate)-point)<=.1]
    if not candidates:raise PlannerBlocked('no nearby free grid cell')
    return min(candidates,key=lambda candidate:float(np.linalg.norm(np.asarray(candidate)-point)))


def feedback_action(delta,linear_scale):
    velocity=np.asarray(delta,dtype=float)*2.
    speed=float(np.linalg.norm(velocity))
    if speed>1e-9:velocity*=np.clip(speed,.4,.5)/speed
    return np.array([velocity[0]/linear_scale,velocity[1]/linear_scale,0.],dtype=np.float32)


def precision_actions(neural,observation,num_rays,goal_scale,linear_scale):
    if hasattr(observation,'detach'):observation=observation.detach().cpu().numpy()
    delta=np.asarray(observation)[:,num_rays+6:num_rays+8]*goal_scale
    actions=np.array(neural,copy=True)
    for index in range(len(actions)):
        if np.linalg.norm(delta[index])<.35:actions[index]=feedback_action(delta[index],linear_scale)
    return actions


def _strict_map_origin(planner, map_origin):
    value = getattr(planner, 'origin', None) if map_origin is None else map_origin
    try:
        raw = np.asarray(value, dtype=object)
        if raw.shape != (2,) or any(isinstance(item, (bool, np.bool_)) for item in raw):
            raise ValueError
        result = np.asarray(value, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise PlannerBlocked('invalid start: explicit finite map origin required') from exc
    if not np.isfinite(result).all():
        raise PlannerBlocked('invalid start: explicit finite map origin required')
    return result


def _strict_grid(planner, map_origin):
    try:
        resolution = float(planner.resolution)
        width, height = int(planner.grid_width), int(planner.grid_height)
        methods = (planner.world_to_grid, planner.grid_to_world, planner.is_valid)
    except (AttributeError, TypeError, ValueError, OverflowError) as exc:
        raise PlannerBlocked('invalid start: planner has no finite grid interface') from exc
    if (not math.isfinite(resolution) or resolution <= 0 or width <= 0 or height <= 0
            or not all(callable(method) for method in methods)):
        raise PlannerBlocked('invalid start: planner has no finite grid interface')
    low = map_origin
    high = map_origin + np.array([width, height], dtype=float) * resolution
    return resolution, width, height, low, high


def _strict_inside(point, low, high):
    return bool(np.all(point >= low) and np.all(point < high))


def _strict_grid_segment(planner,a,b,grid_info):
    resolution,width,height,low,high=grid_info
    if not _strict_inside(a,low,high) or not _strict_inside(b,low,high):return False
    lower=(np.minimum(a,b)-low)/resolution
    upper=(np.maximum(a,b)-low)/resolution
    first=np.floor(lower).astype(int)
    first-=np.isclose(lower,np.round(lower),rtol=0.,atol=1e-12).astype(int)
    last=np.floor(upper).astype(int)
    direction=b-a
    for y in range(max(0,first[1]),min(height-1,last[1])+1):
        for x in range(max(0,first[0]),min(width-1,last[0])+1):
            try:free=planner.is_valid(x,y)
            except Exception as exc:raise PlannerValidationFailed('map validation unavailable') from exc
            if free:continue
            cell_low=low+np.array([x,y])*resolution
            cell_high=cell_low+resolution
            enter,leave=0.,1.
            intersects=True
            for axis in (0,1):
                if abs(direction[axis])<1e-15:
                    if a[axis]<cell_low[axis]-1e-12 or a[axis]>cell_high[axis]+1e-12:
                        intersects=False;break
                else:
                    t0=(cell_low[axis]-a[axis])/direction[axis]
                    t1=(cell_high[axis]-a[axis])/direction[axis]
                    enter=max(enter,min(t0,t1));leave=min(leave,max(t0,t1))
                    if enter>leave+1e-12:intersects=False;break
            if intersects:return False
    return True


def _strict_path_clear(planner, path, actual_start, circles, radius, grid_info):
    from navigation_optimization.path_lookahead import segment_clear
    resolution, width, height, low, high = grid_info
    points = [np.asarray(actual_start, dtype=float), *(np.asarray(p, dtype=float) for p in path)]
    if any(point.shape != (2,) or not np.isfinite(point).all() for point in points):
        return False
    for a, b in zip(points, points[1:]):
        if not segment_clear(a, b, circles, radius):
            return False
        if not _strict_grid_segment(planner,a,b,grid_info):return False
    return True


def planned_delta(planner,position,goal,obstacles,origin,cap,visible_lookahead=False,goal_region_radius=0.0,*,map_origin=None,require_valid_start=False,extra_clearance_m=0.):
    if type(require_valid_start) is not bool:
        raise ValueError('require_valid_start must be a bool')
    if (isinstance(extra_clearance_m,bool) or not isinstance(extra_clearance_m,Real)
            or not math.isfinite(extra_clearance_m) or not 0.<=extra_clearance_m<=.1):
        raise ValueError('extra route clearance must be finite and within 0..0.1m')
    if extra_clearance_m and not require_valid_start:
        raise ValueError('extra route clearance requires strict start validation')
    explicit_map_origin = map_origin
    if map_origin is not None:
        map_origin = _strict_map_origin(planner, map_origin)
    position=np.asarray(position,dtype=float);goal=np.asarray(goal,dtype=float);origin=np.asarray(origin,dtype=float)
    if require_valid_start:
        if position.shape != (2,) or goal.shape != (2,) or not np.isfinite(position).all() or not np.isfinite(goal).all():
            raise PlannerBlocked('invalid start: position or goal is not a finite 2D point')
        map_origin = _strict_map_origin(planner, map_origin)
        grid_info = _strict_grid(planner, map_origin)
        resolution, width, height, low, high = grid_info
        local_start, local_goal = position-origin, goal-origin
        if (not _strict_inside(local_start, low, high)
                or not _strict_inside(local_goal, low, high)):
            raise PlannerBlocked('invalid start: start or goal outside planned map')
    planner.obstacle_radius=math.hypot(.475,.37)/2+.15
    circles=[(x-origin[0],y-origin[1],math.sqrt(2)*radius) for x,y,radius in obstacles]
    planner.set_obstacles(circles)
    if require_valid_start:
        sx, sy = planner.world_to_grid(*local_start)
        if not (0 <= sx < width and 0 <= sy < height and planner.is_valid(sx, sy)):
            raise PlannerBlocked('invalid start: occupied grid cell')
        from navigation_optimization.path_lookahead import segment_clear
        if not segment_clear(local_start, local_start, circles, planner.obstacle_radius):
            raise PlannerBlocked('invalid start: inside inflated obstacle')
    def route_clear(a,b):
        if not _strict_path_clear(planner,[b],a,circles,planner.obstacle_radius,grid_info):
            return False
        if not extra_clearance_m:return True
        from navigation_optimization.path_lookahead import segment_clear
        a,b=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
        for circle in circles:
            if segment_clear(a,b,[circle],planner.obstacle_radius+extra_clearance_m):continue
            # Only an originally valid start may leave the optional reserve.
            # The connector must move outward throughout and end outside it.
            if not np.allclose(a,local_start,rtol=0.,atol=1e-12):return False
            direction=b-a
            if np.linalg.norm(direction)<1e-12:continue
            if np.dot(a-np.asarray(circle[:2]),direction)<-1e-12:return False
            if np.linalg.norm(b-np.asarray(circle[:2]))<=circle[2]+planner.obstacle_radius+extra_clearance_m:
                return False
        return True
    start = None
    fallback_used=False
    def checked_search(a,b,validator):
        result=planner.plan_checked(a,b,validator)
        if getattr(planner,'checked_validation_failed',False):
            raise PlannerValidationFailed('map validation failed; no region retry allowed')
        return result
    try:
        if require_valid_start and callable(getattr(planner,'plan_checked',None)):
            target = local_goal
            def checked_clear(a,b):
                return route_clear(a,b)
            path=checked_search(local_start,local_goal,checked_clear)
        else:
            start=snap_free(planner,position-origin)
            target=snap_free(planner,goal-origin)
            path=planner.plan(start,target)
        if not path:raise PlannerBlocked('A* found no feasible path')
        if require_valid_start:
            points=np.asarray(path,dtype=float)
            if (points.ndim!=2 or points.shape[1]!=2 or not np.isfinite(points).all()
                    or np.linalg.norm(points[-1]-np.asarray(target))>resolution*math.sqrt(2)/2+1e-9):
                raise PlannerBlocked('goal point path endpoint contract failed')
        if require_valid_start and not _strict_path_clear(planner,path,local_start,circles,planner.obstacle_radius,grid_info):
            raise PlannerBlocked('goal point path is not continuously clear')
    except PlannerValidationFailed:
        raise
    except PlannerBlocked:
        if goal_region_radius<=0:raise
        if require_valid_start and not _strict_inside(local_goal, low, high):
            raise PlannerBlocked('goal point outside planned map')
        fallback_used=True
        from navigation_optimization.goal_region import region_path
        from navigation_optimization.path_lookahead import segment_clear
        def clear(a,b):
            if require_valid_start:
                return route_clear(a,b)
            if not segment_clear(a,b,circles,planner.obstacle_radius):return False
            if hasattr(planner,'world_to_grid'):
                count=max(2,int(np.ceil(np.linalg.norm(b-a)/(planner.resolution*.5)))+1)
                for point in np.linspace(a,b,count):
                    gx,gy=planner.world_to_grid(*point)
                    if not planner.is_valid(gx,gy):return False
                    if np.linalg.norm(np.asarray(planner.grid_to_world(gx,gy))-point)>planner.resolution:return False
            return True
        kwargs={'map_origin':map_origin if require_valid_start or explicit_map_origin is not None else None}
        if require_valid_start:kwargs['strict_queries']=True
        if require_valid_start and callable(getattr(planner,'plan_checked',None)):
            kwargs['plan_path']=lambda a,b: checked_search(a,b,clear)
        path=region_path(planner,position-origin,goal-origin,goal_region_radius,clear,**kwargs)
        if not path:raise PlannerBlocked('no reachable clear grid centre in goal region')
    if require_valid_start:
        from navigation_optimization.path_lookahead import lookahead_delta
        def strict_clear(a,b):
            return route_clear(a,b)
        # Only return a directly visible part of the already validated polyline.
        # Never connect the last grid centre to an unchecked original goal.
        return lookahead_delta(path,local_start,cap,strict_clear).astype(np.float32)
    if visible_lookahead:
        from navigation_optimization.path_lookahead import lookahead_delta,segment_clear
        def clear(a,b):
            if not segment_clear(a,b,circles,planner.obstacle_radius):return False
            if hasattr(planner,'world_to_grid'):
                count=max(2,int(np.ceil(np.linalg.norm(b-a)/(planner.resolution*.5)))+1)
                for point in np.linspace(a,b,count):
                    gx,gy=planner.world_to_grid(*point)
                    if not planner.is_valid(gx,gy):return False
                    if np.linalg.norm(np.asarray(planner.grid_to_world(gx,gy))-point)>planner.resolution:return False
            return True
        delta=lookahead_delta(path,position-origin,cap,clear)
        if np.linalg.norm(delta)<1e-6:raise PlannerBlocked('no visible safe path prefix')
        return delta.astype(np.float32)
    for point in path[1:]:
        delta=np.asarray(point)+origin-position
        distance=float(np.linalg.norm(delta))
        if distance>.08:return delta*min(1.,cap/distance)
    endpoint=(np.asarray(path[-1])+origin) if fallback_used else goal
    delta=endpoint-position;distance=float(np.linalg.norm(delta))
    return delta*min(1.,cap/max(distance,1e-9))


def install_planner_guidance(env,visible_lookahead=False,goal_region_radius=0.0):
    try:goal_region_radius=float(goal_region_radius)
    except (TypeError,ValueError,OverflowError) as exc:raise ValueError('goal region radius must be in [0,.25]') from exc
    if not math.isfinite(goal_region_radius) or not 0<=goal_region_radius<=.25:raise ValueError('goal region radius must be in [0,.25]')
    if getattr(env,'_planner_guidance_installed',False):raise ValueError('planner guidance already installed')
    old=env.astar
    env.astar=old.__class__(map_size=(old.map_width,old.map_height),resolution=.05,
                           obstacle_radius=old.obstacle_radius,origin=old.origin)
    env.subgoal_reached_threshold=.05
    original_worker=env._run_worker
    def worker(observation):
        actions=original_worker(observation)
        # _make_worker_obs uses the frozen Worker adapter scale, not Manager scale.
        return precision_actions(actions,observation,env.env.num_rays,7.5,env.env.linear_scale)
    env._run_worker=worker
    def subgoals(position,goals,actions,scales,max_reliable_distance=None,direction_mix=None):
        cap=max_reliable_distance if max_reliable_distance is not None else .5
        return np.array([planned_delta(env.astar,position[i],goals[i],env.env.obstacles[i],env.env.env_origins[i],cap,visible_lookahead=visible_lookahead,goal_region_radius=goal_region_radius)
                         for i in range(env.num_envs)],dtype=np.float32)
    env._compute_subgoal_delta=subgoals;env._planner_guidance_installed=True
