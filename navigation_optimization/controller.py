"""Sensor-to-policy preview. Hardware transport is intentionally absent."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from collections.abc import Mapping
from numbers import Real

import numpy as np

from .control_contract import base_twist, observation, scan_rays
from .pose_guard import MAX_MEASURED_SPEED_MPS, PoseJumpGuard


class PreviewController:
    def __init__(self,policy,max_age=.5,max_linear=.1,max_angular=.1,
                 arrival_policy='stop',approach_guard=None,project_route=False):
        if not np.isfinite([max_age,max_linear,max_angular]).all() or not (0<max_age<=1 and 0<max_linear<=.2 and 0<max_angular<=.5):
            raise ValueError('bounded explicit preview limits required')
        if arrival_policy not in ('stop','bounded_approach'):
            raise ValueError('invalid arrival policy')
        if arrival_policy=='bounded_approach' and not callable(approach_guard):
            raise ValueError('bounded approach requires an explicit guard')
        if type(project_route) is not bool or (project_route and arrival_policy!='bounded_approach'):
            raise ValueError('route projection requires explicit bounded candidate mode')
        self.policy=policy;self.max_age=max_age
        self.max_linear=max_linear;self.max_angular=max_angular
        self.arrival_policy=arrival_policy;self.approach_guard=approach_guard
        self.project_route=project_route
        self._latched=False;self._approach_started=None;self._approach_bound=None
        self._progress_time=None;self._progress_distance=None;self._last_previewed=False
        self._pose_guard=PoseJumpGuard(max_speed_mps=MAX_MEASURED_SPEED_MPS)
        self.valid_until=float('-inf')
        self._sensor_valid_until=float('-inf')
        self.last_now=float('-inf')
        self._initializing=True
        self.last=self.stop('no sensor data')
        self._initializing=False

    def stop(self,reason,state='stopped'):
        if self.arrival_policy=='bounded_approach' and state!='arrived' and not self._initializing:
            self._latched=True
        self.valid_until=float('-inf')
        self._sensor_valid_until=float('-inf')
        self.last={'state':state,'reason':reason,'candidate_twist':[0.,0.,0.],
                   'actuator_twist':[0.,0.,0.],'motion_enabled':False}
        return dict(self.last)

    def step(self,sample,now):
        if self.arrival_policy=='bounded_approach' and self._latched:
            return self.stop('bounded approach latched stopped')
        try:
            if not isinstance(sample,Mapping):raise ValueError('object sensor sample required')
            if sample.get('stop',False):return self.stop('stop requested')
            if not np.isfinite(now) or now<self.last_now:raise ValueError('invalid or reversed clock')
            if self.arrival_policy=='bounded_approach' and self._last_previewed and now>=self._sensor_valid_until:
                raise ValueError('sensor gap expired before replacement')
            self.last_now=now
            stamps=np.asarray([sample[k] for k in ['stamp','scan_stamp','goal_stamp']],dtype=float)
            if self.arrival_policy=='bounded_approach':
                if isinstance(sample.get('map_stamp'),bool) or not isinstance(sample.get('map_stamp'),Real):raise ValueError('invalid map timestamp')
                stamps=np.append(stamps,float(sample['map_stamp']))
            if not np.isfinite(stamps).all() or np.any(now-stamps<0) or np.any(now-stamps>self.max_age):
                raise ValueError('sensor or goal timestamp invalid/expired')
            if self.arrival_policy=='bounded_approach' and np.any(now-stamps>=self.max_age):
                raise ValueError('sensor or map evidence expired')
            if not all(sample.get(k) is True for k in ['calibrated','localization_valid','map_valid','route_valid']):
                raise ValueError('calibration, localization, map and route required')
            if sample.get('frame')!='map':raise ValueError('explicit map coordinates required')
            tilt=float(sample['tilt_degrees'])
            if not np.isfinite(tilt) or abs(tilt)>8.:raise ValueError('attitude stop')
            rays=scan_rays(sample['scan'],sample['angle_min'],sample['angle_increment'],sample['mount_yaw'])
            if np.min(np.asarray(sample['scan'],dtype=np.float64))<.08:raise ValueError('near obstacle stop')
            obs=observation(rays,sample['pose'],sample['world_velocity'],sample['goal'],True)
            # Continuity check runs before any arrival decision so a localization
            # jump can never certify goal arrival; coordinates are copied defensively.
            pose_xy=np.array(sample['pose'][:2],dtype=np.float64,copy=True)
            if not np.isfinite(pose_xy).all():raise ValueError('invalid measured pose')
            ok,jump_reason=self._pose_guard.check(pose_xy[0],pose_xy[1],float(sample['stamp']))
            if not ok:raise ValueError(jump_reason or 'implausible measured pose jump')
            if self.arrival_policy=='bounded_approach':
                bound=sample['position_error_bound_m']
                if isinstance(bound,bool) or not isinstance(bound,Real):raise ValueError('invalid position error bound')
                bound=float(bound)
                if not np.isfinite(bound) or not 0.<=bound<=.10:raise ValueError('invalid position error bound')
                pose=np.asarray(sample['pose'],dtype=np.float64);goal=np.asarray(sample['goal'],dtype=np.float64)
                distance=float(np.linalg.norm(goal[:2]-pose[:2]))
                if not np.isfinite(distance):raise ValueError('invalid global goal distance')
                if self._approach_started is not None:
                    if bound!=self._approach_bound:raise ValueError('approach bound changed')
                    if now-self._approach_started>=5.:raise ValueError('approach deadline expired')
                    if distance+bound<.25:
                        return self.stop('position goal reached','arrived')
                    if now-self._progress_time>=2.:
                        if self._progress_distance-distance<.005:raise ValueError('approach made insufficient progress')
                        self._progress_time=now;self._progress_distance=distance
                elif distance+bound<.25:
                    return self.stop('position goal reached','arrived')
                elif distance<.25:
                    pass
            elif 'position_error_bound_m' in sample:
                bound=sample['position_error_bound_m']
                if isinstance(bound,bool) or not isinstance(bound,Real):
                    raise ValueError('invalid position error bound')
                bound=float(bound)
                if not np.isfinite(bound) or bound<0:
                    raise ValueError('invalid position error bound')
                pose=np.asarray(sample['pose'][:2],dtype=np.float64)
                goal=np.asarray(sample['goal'][:2],dtype=np.float64)
                distance=float(np.linalg.norm(goal-pose))
                if not np.isfinite(distance):raise ValueError('invalid global goal distance')
                if distance<.25:
                    if distance+bound<.25:return self.stop('position goal reached','arrived')
                    return self.stop('position goal uncertain within error bound')
            elif obs[68]<.25:return self.stop('position goal reached','arrived')
            obs=observation(rays,sample['pose'],sample['world_velocity'],sample['subgoal'],True)
            if obs[68]>.5+1e-6:raise ValueError('planned local subgoal exceeds validated cap')
            approaching=(self.arrival_policy=='bounded_approach' and
                         (distance<.25 or self._approach_started is not None))
            if obs[68]<.05 and not approaching and not self.project_route:return self.stop('local subgoal reached; refreshed route required')
            if approaching:
                if self._approach_started is None:
                    self._approach_started=now;self._approach_bound=bound
                    self._progress_time=now;self._progress_distance=distance
                subgoal=np.asarray(sample['subgoal'],dtype=np.float64)
                delta=subgoal-pose[:2];subgoal_distance=float(np.linalg.norm(delta))
                if subgoal.shape!=(2,) or not np.isfinite(subgoal).all() or not np.isfinite(subgoal_distance) or subgoal_distance<1e-6:
                    raise ValueError('invalid approach waypoint')
                gain=.5*(distance-(.25-bound-.01))
                speed=min(.03,self.max_linear,max(0.,gain),subgoal_distance/.5)
                world_velocity=delta/subgoal_distance*speed
                endpoint=pose[:2]+delta/subgoal_distance*max(.1,float(np.linalg.norm(sample['world_velocity'][:2])))*1.
                try:guarded=self.approach_guard(sample,endpoint,bound)
                except Exception:guarded=False
                if guarded is not True:
                    raise ValueError('approach guard rejected')
                velocity=base_twist([world_velocity[0]/.8,world_velocity[1]/.8,0.],pose[2])
                self.valid_until=float(min(stamps)+self.max_age)
                self._sensor_valid_until=self.valid_until
                self._last_previewed=True
                self.last={'state':'preview','phase':'bounded_approach','reason':'guarded bounded approach candidate',
                           'candidate_twist':velocity.tolist(),'actuator_twist':[0.,0.,0.],
                           'motion_enabled':False,'valid_until':self.valid_until}
                return dict(self.last)
        except (KeyError,TypeError,ValueError,IndexError,OverflowError):
            return self.stop('invalid or unsafe sensor input')
        try:
            action=self.policy(obs)
            velocity=base_twist(action,sample['pose'][2])
            speed=float(np.linalg.norm(velocity[:2]))
            if speed>self.max_linear:velocity[:2]*=self.max_linear/speed
            velocity[2]=np.clip(velocity[2],-self.max_angular,self.max_angular)
            if self.project_route:
                delta=np.asarray(sample['subgoal'],dtype=float)-np.asarray(sample['pose'][:2],dtype=float)
                distance_to_waypoint=float(np.linalg.norm(delta))
                if distance_to_waypoint<1e-9:return self.stop('zero candidate route waypoint')
                speed=min(float(np.linalg.norm(velocity[:2])),self.max_linear,distance_to_waypoint/.05)
                projected=delta/distance_to_waypoint*speed
                velocity=base_twist([projected[0]/.8,projected[1]/.8,0.],sample['pose'][2])
        except Exception:
            return self.stop('policy unavailable')
        self.valid_until=float(min(stamps)+self.max_age)
        self._sensor_valid_until=self.valid_until
        if self.project_route:self.valid_until=min(self.valid_until,now+.05)
        self.last={'state':'preview','reason':'fresh calibrated sensor candidate',
                   'candidate_twist':velocity.tolist(),'actuator_twist':[0.,0.,0.],
                   'motion_enabled':False,'valid_until':self.valid_until}
        if self.arrival_policy=='bounded_approach':self._last_previewed=True
        if self.project_route:
            self.last['phase']='route_projection'
            self.last['sensor_valid_until']=self._sensor_valid_until
        return dict(self.last)

    def tick(self,now):
        try:now=float(now)
        except (TypeError,ValueError,OverflowError):return self.stop('sensor watchdog expired')
        if not np.isfinite(now) or now<self.last_now:return self.stop('sensor watchdog expired')
        self.last_now=now
        if now>self.valid_until or (self.arrival_policy=='bounded_approach' and now>=self.valid_until):return self.stop('sensor watchdog expired')
        return dict(self.last)


class OnnxWorker:
    def __init__(self,path,sha256):
        path=Path(path)
        if hashlib.sha256(path.read_bytes()).hexdigest()!=sha256:raise ValueError('worker SHA mismatch')
        import onnxruntime as ort
        self.session=ort.InferenceSession(str(path),providers=['CPUExecutionProvider'])
        inputs=self.session.get_inputs()
        if len(inputs)!=1 or inputs[0].shape[-1]!=70:raise ValueError('raw 70D worker required')
        self.name=inputs[0].name

    def __call__(self,obs):
        return self.session.run(None,{self.name:obs[None].astype(np.float32)})[0][0]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker',required=True);parser.add_argument('--sha256',required=True)
    args=parser.parse_args();controller=PreviewController(OnnxWorker(args.worker,args.sha256))
    for line in sys.stdin:
        try:
            packet=json.loads(line)
            result=controller.step(packet['sample'],packet['now']) if 'sample' in packet else controller.tick(packet['now'])
        except (ValueError,KeyError,TypeError):result=controller.stop('invalid JSON packet')
        print(json.dumps(result,allow_nan=False),flush=True)


if __name__=='__main__':main()
