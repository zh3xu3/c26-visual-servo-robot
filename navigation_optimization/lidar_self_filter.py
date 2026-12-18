"""Exclude only a ray's own robot, querying past it for actual obstacles."""
import numpy as np


def own_hit(hit,root):
    return any(str(hit.get(key,''))==root or str(hit.get(key,'')).startswith(root+'/')
               for key in ['collision','rigidBody'])


class SelfFilteredQuery:
    def __init__(self,query,origins,roots,stats=None):
        self.query=query;self.origins=np.asarray(origins);self.roots=roots;self.stats=stats

    def raycast_closest_batch(self,*args):
        # The reference env catches AttributeError and uses the filtered loop.
        raise AttributeError('use individual rays for own-robot filtering')

    def raycast_closest(self,origin,direction,distance):
        errors=np.linalg.norm(self.origins-np.asarray(origin),axis=1)
        index=int(np.argmin(errors))
        if errors[index]>.001:raise ValueError('unrecognized ray origin')
        root=self.roots[index]
        closest=self.query.raycast_closest(origin,direction,distance)
        if not closest or not closest.get('hit') or not own_hit(closest,root):return closest
        if self.stats is not None:self.stats['self_hits']+=1
        best={'hit':False,'distance':distance}
        def report(native):
            nonlocal best
            hit=native if isinstance(native,dict) else {
                'hit':True,'distance':native.distance,'collision':str(native.collision),
                'rigidBody':str(native.rigid_body)}
            if hit.get('hit') and not own_hit(hit,root) and hit['distance']<best['distance']:
                best=dict(hit)
            return True
        self.query.raycast_all(origin,direction,distance,report)
        return best


def install_self_filtered_lidar(raw):
    """Single-threaded reference simulator only; does not alter ray directions."""
    if getattr(raw,'_self_filtered_lidar_installed',False):raise ValueError('lidar filter already installed')
    original=raw._get_lidar_batch_cpu
    stats={'self_hits':0}
    def lidar():
        import omni.physx as physx
        getter=physx.get_physx_scene_query_interface
        origins=[np.asarray(robot.get_world_pose()[0])+[0.,0.,.1] for robot in raw.robots]
        query=SelfFilteredQuery(getter(),origins,raw._robot_prim_paths,stats)
        physx.get_physx_scene_query_interface=lambda:query
        try:return original()
        finally:physx.get_physx_scene_query_interface=getter
    raw._get_lidar_batch_cpu=lidar
    raw._self_filtered_lidar_installed=True
    raw._lidar_filter_stats=stats
