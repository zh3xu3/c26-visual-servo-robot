import pytest
from navigation_optimization.single_scene import isolate_physics_scene


class Relationship:
    def __init__(self,targets):self.targets=targets
    def GetTargets(self):return self.targets


class Prim:
    def __init__(self,path,kind='PhysicsScene',targets=(),children=()):
        self.path=path;self.kind=kind;self.targets=targets;self.children=children;self.active=True
    def GetPath(self):return self.path
    def GetTypeName(self):return self.kind
    def GetChildren(self):return self.children
    def GetAllChildren(self):return getattr(self,'all_children',self.children)
    def GetRelationships(self):return [Relationship(self.targets)]
    def IsActive(self):return self.active
    def SetActive(self,value):self.active=value


def test_only_unreferenced_empty_extra_scene_is_session_inactivated():
    primary=Prim('/physicsScene');extra=Prim('/World/car/PhysicsScene');body=Prim('/World/car/base','Xform')
    result=isolate_physics_scene([primary,extra,body],'/physicsScene')
    assert primary.active and body.active and not extra.active
    assert result['inactive_scenes']==['/World/car/PhysicsScene']


def test_referenced_scene_blocks_all_changes_even_if_another_is_empty():
    primary=Prim('/physicsScene');empty=Prim('/empty');owned=Prim('/owned')
    body=Prim('/base','Xform',targets=['/owned'])
    with pytest.raises(ValueError):isolate_physics_scene([primary,empty,owned,body],'/physicsScene')
    assert all(p.active for p in [primary,empty,owned,body])


def test_child_or_descendant_reference_is_not_deactivated():
    primary=Prim('/physicsScene');extra=Prim('/extra',children=['/extra/material'])
    with pytest.raises(ValueError):isolate_physics_scene([primary,extra],'/physicsScene')
    extra=Prim('/extra');owner=Prim('/mesh','Xform',targets=['/extra/material'])
    with pytest.raises(ValueError):isolate_physics_scene([primary,extra,owner],'/physicsScene')
    assert extra.active


def test_missing_or_inactive_primary_rejected_before_mutation():
    extra=Prim('/extra')
    with pytest.raises(ValueError):isolate_physics_scene([extra],'/physicsScene')
    assert extra.active
    primary=Prim('/physicsScene');primary.active=False
    with pytest.raises(ValueError):isolate_physics_scene([primary,extra],'/physicsScene')


def test_inactive_child_hidden_from_default_children_is_not_empty():
    primary=Prim('/physicsScene');extra=Prim('/extra');extra.all_children=['/extra/inactive']
    assert not extra.GetChildren()
    with pytest.raises(ValueError):isolate_physics_scene([primary,extra],'/physicsScene')
    assert extra.active


def test_installer_uses_session_layer_all_prims_and_restores_edit_target(monkeypatch):
    from types import SimpleNamespace
    import sys
    from navigation_optimization.single_scene import install_single_scene
    marker=object();primary=Prim('/physicsScene');extra=Prim('/extra');seen=[]
    class Stage:
        edit_target='root'
        def GetPseudoRoot(self):return [primary,extra]
        def GetSessionLayer(self):return 'session'
    stage=Stage()
    class Context:
        def __init__(self,s,layer):self.stage=s;self.layer=layer
        def __enter__(self):self.previous=self.stage.edit_target;self.stage.edit_target=self.layer
        def __exit__(self,*args):self.stage.edit_target=self.previous
    def traverse(root,predicate=None):seen.append(predicate);return root
    def set_active(value):seen.append(stage.edit_target);extra.active=value
    extra.SetActive=set_active
    fake=SimpleNamespace(PrimRange=traverse,PrimAllPrimsPredicate=marker,EditContext=Context)
    monkeypatch.setitem(sys.modules,'pxr',SimpleNamespace(Usd=fake))
    raw=SimpleNamespace(world=SimpleNamespace(stage=stage,get_physics_context=lambda:SimpleNamespace(prim_path='/physicsScene')))
    install_single_scene(raw)
    assert marker in seen and 'session' in seen and stage.edit_target=='root'
