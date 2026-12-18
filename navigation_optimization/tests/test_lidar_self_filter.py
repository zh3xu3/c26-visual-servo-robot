import importlib
import pytest
from types import SimpleNamespace,ModuleType
import sys


def api():return importlib.import_module('navigation_optimization.lidar_self_filter')


class Query:
    def __init__(self,hits):self.hits=hits;self.all_calls=0
    def raycast_closest(self,*args):return min(self.hits,key=lambda h:h['distance']) if self.hits else {'hit':False}
    def raycast_all(self,origin,direction,distance,callback):
        self.all_calls+=1
        for hit in self.hits:assert callback(hit) is True


def hit(path,distance):return {'hit':True,'collision':path,'rigidBody':path,'distance':distance}


def filtered(query):return api().SelfFilteredQuery(query,[[0.,0.,.16]],['/World/env_0/C26'])


def test_self_hit_does_not_hide_real_obstacle_inside_collision_threshold():
    query=Query([hit('/World/env_0/C26/base_link/Visual',.0),hit('/World/env_0/Obstacle_1',.03)])
    result=filtered(query).raycast_closest([0,0,.16],[1,0,0],10.)
    assert result['collision']=='/World/env_0/Obstacle_1'
    assert result['distance']==.03


def test_self_only_hit_returns_no_external_hit():
    assert filtered(Query([hit('/World/env_0/C26/base_link',.01)])).raycast_closest([0,0,.16],[1,0,0],10.)['hit'] is False


@pytest.mark.parametrize('path',['/World/env_1/C26/base_link','/World/env_0/C26_extra/Obstacle','/World/env_0/Wall_0'])
def test_other_robot_and_similar_prefix_and_wall_are_not_filtered(path):
    query=Query([hit(path,.01)])
    assert filtered(query).raycast_closest([0,0,.16],[1,0,0],10.)['distance']==.01
    assert query.all_calls==0


def test_unknown_origin_refuses_to_ignore_an_arbitrary_robot():
    with pytest.raises(ValueError,match='origin'):
        filtered(Query([hit('/World/env_0/C26/base_link',.01)])).raycast_closest([3,0,.16],[1,0,0],10.)


def test_native_callback_attributes_are_supported():
    class NativeQuery(Query):
        def raycast_all(self,origin,direction,distance,callback):
            callback(SimpleNamespace(collision='/World/env_0/C26/base_link',rigid_body='/World/env_0/C26/base_link',distance=0.))
            callback(SimpleNamespace(collision='/World/env_0/Wall_0',rigid_body='/World/env_0/Wall_0',distance=.04))
    result=filtered(NativeQuery([hit('/World/env_0/C26/base_link',0.)])).raycast_closest([0,0,.16],[1,0,0],10.)
    assert result['distance']==.04


def test_query_hook_is_restored_when_observation_raises(monkeypatch):
    omni=ModuleType('omni');physx=ModuleType('omni.physx');omni.physx=physx
    getter=lambda:Query([]);physx.get_physx_scene_query_interface=getter
    monkeypatch.setitem(sys.modules,'omni',omni);monkeypatch.setitem(sys.modules,'omni.physx',physx)
    def observation():raise RuntimeError('observation failure')
    robot=SimpleNamespace(get_world_pose=lambda:([0.,0.,.06],None))
    raw=SimpleNamespace(robots=[robot],_robot_prim_paths=['/World/env_0/C26'],_get_lidar_batch_cpu=observation)
    api().install_self_filtered_lidar(raw)
    with pytest.raises(RuntimeError,match='observation failure'):raw._get_lidar_batch_cpu()
    assert physx.get_physx_scene_query_interface is getter
