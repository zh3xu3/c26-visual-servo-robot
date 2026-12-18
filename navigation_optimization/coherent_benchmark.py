"""Bounded CPU-only coherent navigation measurement; never hardware qualification."""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np

from .controller import OnnxWorker, PreviewController
from .planner_guidance import planned_delta, PlannerBlocked
from .path_lookahead import segment_clear, grid_sweep_clear

BENCHMARK_SCOPE = 'CPU kinematic/velocity-response benchmark, not native physics/wheel motor or real robot qualification'
DT = .05
PROFILES = {
    'base': {}, 'xy_bias': {'xy_bias': (.03, -.03)},
    'yaw_bias': {'yaw_bias': .03}, 'scan_noise': {'scan_noise': .03},
    'delayed_response': {'delay_steps': 4, 'tau': .2, 'linear_accel': .5, 'angular_accel': .5},
    'combined': {'xy_bias': (.03, -.03), 'yaw_bias': .03, 'scan_noise': .03,
                 'delay_steps': 4, 'tau': .2, 'linear_accel': .5, 'angular_accel': .5},
}


def _finite_vector(value, size, name):
    a = np.asarray(value, dtype=object)
    if a.shape != (size,) or any(isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.number)) for x in a):
        raise ValueError(f'{name} must contain {size} finite numeric values')
    try:
        a = np.asarray(a, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'{name} must be finite') from exc
    if not np.isfinite(a).all(): raise ValueError(f'{name} must be finite')
    return a


def coherent_sample(truth_pose, xy_bias, yaw_bias, world_velocity, goal, scan, now, planner,
                    policy=None, obstacles=(), noise_seed=None, noise_sha256=None, controller=None,
                    recovery_policy='stop'):
    """Build control packet from a single biased pose; obstacles are world circles."""
    truth = _finite_vector(truth_pose, 3, 'truth_pose')
    if recovery_policy not in ('stop', 'bounded_approach'):
        raise ValueError('unknown recovery policy')
    bias = _finite_vector(xy_bias, 2, 'xy_bias')
    velocity = _finite_vector(world_velocity, 3, 'world_velocity')
    goal = _finite_vector(goal, 2, 'goal')
    yaw_bias = _finite_vector([yaw_bias], 1, 'yaw_bias')[0]
    scan = _finite_vector(scan, 360, 'scan')
    now = _finite_vector([now], 1, 'now')[0]
    if (now < 0 or np.any(np.abs(bias) > .1) or abs(yaw_bias) > math.radians(20)
            or np.any((scan < 0) | (scan > 10))):
        raise ValueError('bounded pose bias, yaw bias and scan required')
    if np.any((truth[:2] < 0.) | (truth[:2] > 10.)) or np.any((goal < 0.) | (goal > 10.)):
        raise ValueError('pose and goal must lie inside the 10m synthetic map')
    if np.any(np.abs(velocity) > .1) or now < 0.:
        raise ValueError('velocity and timestamp exceed the synthetic benchmark bounds')
    circles = [_finite_vector(c, 3, 'obstacle circle') for c in obstacles]
    if any(c[2] < 0. or c[2] > 1. for c in circles): raise ValueError('obstacle radius must be in [0,1]')
    measured = truth.copy(); measured[:2] += bias; measured[2] += yaw_bias
    bound = float(np.linalg.norm(bias))
    if recovery_policy == 'bounded_approach' and bound > .1:
        raise ValueError('bounded approach requires position error bound <= .1m')
    if recovery_policy == 'bounded_approach':
        delta = planned_delta(planner, measured[:2], goal, obstacles, np.zeros(2), .5,
            goal_region_radius=.25-bound-.01, map_origin=[0., 0.], require_valid_start=True)
    else:
        delta = planned_delta(planner, measured[:2], goal, obstacles, np.zeros(2), .5, goal_region_radius=0.)
    subgoal = measured[:2] + np.asarray(delta, dtype=float)
    packet = {'stamp': now, 'scan_stamp': now, 'goal_stamp': now, 'calibrated': True,
              'localization_valid': True, 'map_valid': True, 'route_valid': True, 'frame': 'map',
              'tilt_degrees': 0., 'scan': scan.tolist(), 'angle_min': 0.,
              'angle_increment': 2 * math.pi / 360, 'mount_yaw': 0., 'pose': measured.tolist(),
              'world_velocity': velocity.tolist(), 'goal': goal.tolist(), 'subgoal': subgoal.tolist(),
              'position_error_bound_m': bound, 'map_stamp': now}
    if controller is not None and controller.arrival_policy != recovery_policy:
        raise ValueError('injected controller recovery policy mismatch')
    ctrl = controller if controller is not None else PreviewController(
        policy or (lambda obs: np.zeros(3)), max_linear=.1, max_angular=.1,
        arrival_policy=recovery_policy,
        project_route=recovery_policy=='bounded_approach',
        approach_guard=_make_approach_guard(planner, circles) if recovery_policy == 'bounded_approach' else None)
    result = ctrl.step(packet, now)
    if result['actuator_twist'] != [0., 0., 0.]: raise RuntimeError('preview actuator channel must remain zero')
    return {'truth_pose': truth.tolist(), 'measured_pose': measured.tolist(), 'world_subgoal': subgoal.tolist(),
            'planner_delta': np.asarray(delta).tolist(), 'position_error_bound_m': float(np.linalg.norm(bias)),
            'controller': result, 'noise_seed': noise_seed, 'noise_sha256': noise_sha256}


def _make_approach_guard(planner, obstacles):
    """Conservative one-second kinematic swept-path preview; not a braking guarantee."""
    circles = [(float(x),float(y),math.sqrt(2.)*float(radius)) for x,y,radius in obstacles]
    resolution = float(planner.resolution)
    origin = np.array([0., 0.]); high = np.array([planner.grid_width, planner.grid_height]) * resolution
    def guard(sample, endpoint_world, bound):
        try:
            endpoint = _finite_vector(endpoint_world, 2, 'endpoint')
            bound = _finite_vector([bound],1,'position error bound')[0]
            pose = _finite_vector(sample['pose'], 3, 'measured pose')
            velocity = _finite_vector(sample['world_velocity'], 3, 'measured velocity')[:2]
        except (ValueError, TypeError, KeyError, OverflowError):
            return False
        if not math.isfinite(bound) or not 0 <= bound <= .1: return False
        current = pose[:2]
        if np.any(current-bound < origin) or np.any(current+bound >= high): return False
        if np.any(current+velocity-bound < origin) or np.any(current+velocity+bound >= high): return False
        clearance = float(planner.obstacle_radius) + bound
        if not segment_clear(current, endpoint, circles, clearance): return False
        if not segment_clear(current, current+velocity, circles, clearance): return False
        try:
            for end in (endpoint,current+velocity):
                if not grid_sweep_clear(planner.grid,current,end,bound,resolution,origin):return False
        except (AttributeError,ValueError,TypeError,IndexError,OverflowError):
            return False
        return True
    return guard


def ray_circle_distance(origin, angle, circle, max_range):
    o = np.asarray(origin, dtype=float); x, y, radius = map(float, circle)
    if o.shape != (2,) or not np.isfinite([*o, angle, x, y, radius, max_range]).all() or radius < 0 or max_range <= 0:
        raise ValueError('invalid ray or circle')
    d = np.array([math.cos(angle), math.sin(angle)]); q = np.array([x, y]) - o
    proj = float(q @ d); disc = proj * proj - float(q @ q) + radius * radius
    if disc < 0: return float(max_range)
    t = proj - math.sqrt(max(0., disc))
    if t < 0: t = proj + math.sqrt(max(0., disc))
    return float(min(max_range, t if t >= 0 else max_range))


def response_step(candidate, current, queue, dt=DT, tau=0., linear_accel=None, angular_accel=None):
    c = _finite_vector(candidate, 3, 'candidate'); v = _finite_vector(current, 3, 'current')
    dt, tau = _finite_vector([dt, tau], 2, 'response parameters')
    for limit in (linear_accel, angular_accel):
        if limit is not None and _finite_vector([limit], 1, 'acceleration limit')[0] <= 0:
            raise ValueError('invalid acceleration limit')
    if not 0 < dt <= .05 or tau < 0: raise ValueError('invalid response parameters')
    q = [list(_finite_vector(item, 3, 'queued twist')) for item in queue]
    if q:
        delayed = q.pop(0); q.append(c.tolist())
    else:
        delayed = c.tolist()
    target = np.asarray(delayed, dtype=float)
    alpha = 1. if tau == 0 else min(1., dt / tau)
    nxt = v + alpha * (target - v)
    for i, limit in enumerate((linear_accel, linear_accel, angular_accel)):
        if limit is not None: nxt[i] = np.clip(nxt[i], v[i] - limit * dt, v[i] + limit * dt)
    return nxt.tolist(), q


def make_layouts(seed, layout, count):
    out = []
    for i in range(count):
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(layout), i]))
        start = np.array([2., 2.]) + rng.uniform(-.12, .12, 2)
        angle = rng.uniform(-.35, .35); goal = start + np.array([math.cos(angle), math.sin(angle)]) * rng.uniform(.85, 1.2)
        obstacle = (start + goal) / 2 + np.array([-math.sin(angle), math.cos(angle)]) * rng.uniform(-.22, .22)
        circles = [(float(obstacle[0]), float(obstacle[1]), .08)] if (layout + i) % 2 else []
        out.append({'layout_id': f'{layout}:{i}', 'start': [*start, angle], 'goal': goal.tolist(), 'obstacles': circles})
    return out


def make_noise(seed, layout, steps):
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(layout), 0x4E35]))
    return rng.standard_normal((steps, 360))


def _ray_scan(pose, circles):
    return np.asarray([min((ray_circle_distance(pose[:2], pose[2] + 2 * math.pi * i / 360, c, 10.) for c in circles), default=10.) for i in range(360)])


def _planner_class(path):
    spec = importlib.util.spec_from_file_location('coherent_actual_astar', path)
    if spec is None or spec.loader is None: raise ValueError('actual AStarPlanner source unavailable')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module.AStarPlanner


def _world_twist(body_twist, yaw):
    x, y, omega = body_twist
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([c*x-s*y, s*x+c*y, omega], dtype=float)


def _reference_clearance(position, circles):
    return min((float(np.linalg.norm(position - np.asarray(c[:2])) - c[2] - .301)
                for c in circles), default=10.)


def run(package, output, seed, layouts, steps, policy=None, recovery_policy='stop'):
    if recovery_policy not in ('stop', 'bounded_approach'): raise ValueError('unknown recovery policy')
    if type(layouts) is not int or not 1 <= layouts <= 8: raise ValueError('layouts must be 1..8')
    if type(steps) is not int or not 50 <= steps <= 750: raise ValueError('steps must be 50..750')
    if type(seed) is not int or not 0 <= seed < 2**32: raise ValueError('seed must be a bounded nonnegative integer')
    package = Path(package).resolve(strict=True); output = Path(output).resolve()
    freeze_path = output.with_suffix('.freeze.json'); trace_path = output.with_suffix('.trace.jsonl')
    if any(p.exists() for p in (output, freeze_path, trace_path)):
        raise FileExistsError('benchmark outputs are exclusive')
    from deployment.offline_bundle import verify
    integrity = verify(package)
    config = json.loads((package / 'navigation.json').read_text(encoding='utf-8'))
    worker_path = (package / config['worker']).resolve(strict=True)
    worker = policy if policy is not None else OnnxWorker(worker_path, config['worker_sha256'])
    planner_path = Path(__file__).resolve().parents[1] / 'c26_isaac' / 'navigation' / 'astar_planner.py'
    AStar = _planner_class(planner_path)
    source = {'benchmark': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'controller': hashlib.sha256(Path(__file__).with_name('controller.py').read_bytes()).hexdigest(),
              'planner_guidance': hashlib.sha256(Path(__file__).with_name('planner_guidance.py').read_bytes()).hexdigest(),
              'goal_region': hashlib.sha256(Path(__file__).with_name('goal_region.py').read_bytes()).hexdigest(),
              'path_lookahead': hashlib.sha256(Path(__file__).with_name('path_lookahead.py').read_bytes()).hexdigest(),
              'astar_planner': hashlib.sha256(planner_path.read_bytes()).hexdigest(),
              'worker': config['worker_sha256']}
    scenarios = [make_layouts(seed, li, 1)[0] for li in range(layouts)]
    noise_arrays = [make_noise(seed, li, steps) for li in range(layouts)]
    noise_hashes = [hashlib.sha256(arr.tobytes()).hexdigest() for arr in noise_arrays]
    frozen = {'scope': BENCHMARK_SCOPE, 'seed': seed, 'layout_count': layouts, 'steps': steps, 'dt_s': DT,
              'profiles': PROFILES, 'profile_order': list(PROFILES), 'source_sha256': source,
              'scenarios': scenarios, 'noise_array_sha256': noise_hashes, 'full_360_ray_count': 360,
              'synthetic_calibration_and_map': True, 'preview_arrival_m': .25,
              'preview_tilt_deg': 8, 'native_tilt_deg': 20, 'reference_disk_radius_m': .301,
              'clearance_empty_scene_sentinel_m': 10., 'noise_seed_scheme': 'SeedSequence(seed,layout,0x4E35)',
              'velocity_feedback': 'exact simulated world velocity; no velocity-sensor error model',
              'response_defaults': {'delay_steps': 0, 'tau': 0., 'acceleration_limit': None},
              'policy_source': 'injected fixture' if policy is not None else 'actual CPU ONNX',
              'motion_enabled': False, 'recovery_policy': recovery_policy,
              'candidate_route_projection': recovery_policy=='bounded_approach',
              'candidate_route_scope': 'neural speed projected onto validated waypoint direction, yaw zero; not raw neural policy' if recovery_policy=='bounded_approach' else 'original policy',
              'checked_search_soft_cost': {'occupied_neighborhood_cells':[1,2,3], 'weights':[4.,2.,1.]},
              'bounded_approach_parameters': {'max_position_error_m': .1, 'goal_radius_margin_m': .01,
                                               'map_origin': [0., 0.]} }
    freeze_path.parent.mkdir(parents=True, exist_ok=True)
    with freeze_path.open('x', encoding='utf-8') as stream:
        json.dump(frozen, stream, indent=2, allow_nan=False)
    records = []
    with trace_path.open('x', encoding='utf-8') as trace:
        for li, layout in enumerate(scenarios):
            noise = noise_arrays[li]; noise_sha = noise_hashes[li]
            for name, profile in PROFILES.items():
                case_id = f'{seed}:{li}:{name}'
                pose = np.asarray(layout['start'], dtype=float); body_vel = np.zeros(3)
                queue = [[0., 0., 0.] for _ in range(profile.get('delay_steps', 0))]
                planner = AStar(map_size=(10., 10.), resolution=.05)
                ctrl = PreviewController(worker, max_linear=.1, max_angular=.1,
                    arrival_policy=recovery_policy, project_route=recovery_policy=='bounded_approach',
                    approach_guard=_make_approach_guard(planner, layout['obstacles']) if recovery_policy == 'bounded_approach' else None)
                min_clearance = _reference_clearance(pose[:2], layout['obstacles'])
                path_len = 0.; reason = 'timeout'; ticks = 0; reported = False; error = None
                xy_bias = profile.get('xy_bias', (0., 0.)); yb = profile.get('yaw_bias', 0.)
                for k in range(steps):
                    before = pose.copy()
                    scan = np.clip(_ray_scan(before, layout['obstacles']) +
                                   profile.get('scan_noise', 0.) * noise[k], 0., 10.)
                    item = None
                    world_vel = _world_twist(body_vel, before[2])
                    try:
                        item = coherent_sample(before, xy_bias, yb, world_vel, layout['goal'], scan,
                            k * DT, planner, policy=worker, controller=ctrl, obstacles=layout['obstacles'],
                            noise_seed=[seed, li, 0x4E35], noise_sha256=noise_sha, recovery_policy=recovery_policy)
                        state = item['controller']['state']
                        if state == 'arrived':
                            reason = 'reported_arrival'; reported = True
                        elif state == 'stopped':
                            stop_reason = item['controller']['reason']
                            reason = ('nearstop' if np.min(scan) < .08 else
                                      'uncertain_arrival' if 'uncertain' in stop_reason else 'preview_stopped')
                        else:
                            eff, queue = response_step(item['controller']['candidate_twist'], body_vel,
                                queue, DT, profile.get('tau', 0.), profile.get('linear_accel'),
                                profile.get('angular_accel'))
                            body_vel = np.asarray(eff)
                            world_vel = _world_twist(body_vel, before[2])
                            pose[:2] += world_vel[:2] * DT
                            yaw = before[2] + body_vel[2] * DT
                            pose[2] = math.atan2(math.sin(yaw), math.cos(yaw))
                            path_len += float(np.linalg.norm(world_vel[:2]) * DT); ticks += 1
                            min_clearance = min(min_clearance, _reference_clearance(pose[:2], layout['obstacles']))
                            if min_clearance < 0:
                                reason = 'reference_disk_collision'
                    except PlannerBlocked as exc:
                        state = 'unavailable'; reason = 'planner_rejected'; error = str(exc)
                    except (ValueError, TypeError, OverflowError) as exc:
                        state = 'unavailable'; reason = 'input_rejected'; error = str(exc)
                    except Exception as exc:
                        state = 'unavailable'; reason = 'pipeline_error'; error = str(exc)
                    terminal = reason != 'timeout' or k == steps - 1
                    row = {'case_id': case_id, 'profile': name, 'layout': layout['layout_id'], 'step': k,
                        'measurement_time_s': k * DT, 'truth_pose': before.tolist(), 'next_truth_pose': pose.tolist(),
                        'measured_pose': item['measured_pose'] if item else None,
                        'world_subgoal': item['world_subgoal'] if item else None,
                        'planner_delta': item['planner_delta'] if item else None, 'state': state,
                        'candidate_twist': item['controller']['candidate_twist'] if item else None,
                        'controller_reason': item['controller']['reason'] if item else None,
                        'controller_phase': item['controller'].get('phase') if item else None,
                        'bound_m': item['position_error_bound_m'] if item else None,
                        'measured_goal_distance_m': float(np.linalg.norm(np.asarray(item['measured_pose'][:2])-layout['goal'])) if item else None,
                        'effective_simulated_velocity': world_vel.tolist(), 'body_velocity': body_vel.tolist(),
                        'actuator_twist': [0., 0., 0.], 'noise_seed': [seed, li, 0x4E35],
                        'noise_sha256': noise_sha, 'terminal': terminal,
                        'terminal_reason': reason if terminal else None, 'error': error}
                    trace.write(json.dumps(row, allow_nan=False) + '\n')
                    if terminal: break
                distance = float(np.linalg.norm(np.asarray(layout['goal']) - pose[:2]))
                records.append({'case_id': case_id, 'profile': name, 'layout': layout['layout_id'],
                    'terminal_reason': reason, 'true_goal_error_m': distance, 'true_arrival': distance < .25,
                    'reported_arrival': reported, 'path_length_m': path_len, 'time_s': ticks * DT,
                    'min_reference_clearance_m': min_clearance, 'noise_sha256': noise_sha, 'error': error})
    result = {'scope': BENCHMARK_SCOPE, 'source_sha256': source, 'freeze_file': str(freeze_path),
              'trace_file': str(trace_path), 'integrity': integrity, 'motion_enabled': False,
              'hardware_qualified': False, 'profiles': list(PROFILES), 'results': records,
              'counts': {p: {r: sum(x['profile'] == p and x['terminal_reason'] == r for x in records)
                            for r in sorted({x['terminal_reason'] for x in records})} for p in PROFILES}}
    with output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--package', required=True); p.add_argument('--output', required=True)
    p.add_argument('--seed', required=True, type=int); p.add_argument('--layouts', required=True, type=int); p.add_argument('--steps', required=True, type=int)
    p.add_argument('--recovery-policy', choices=('stop','bounded_approach'), default='stop')
    a = p.parse_args(); run(a.package, a.output, a.seed, a.layouts, a.steps, recovery_policy=a.recovery_policy)


if __name__ == '__main__': main()
