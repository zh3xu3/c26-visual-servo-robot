"""USD contract for a candidate with conservative chassis collision geometry."""
import importlib.util
from pathlib import Path

import pytest

pxr = pytest.importorskip('pxr')
from pxr import Usd, UsdGeom, UsdPhysics, PhysxSchema


@pytest.mark.parametrize('damping_si',[None,20.])
def test_explicit_si_damping_is_authored_without_changing_force_limit(damping_si):
    from c26_isaac.conversion import mecanum_candidate as candidate
    stage=Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage,'/World/C26/base_link')
    for name in ('fl','fr','rl','rr'):
        path='/World/C26/wheel_'+name+'_link'
        UsdGeom.Xform.Define(stage,path)
        UsdGeom.Cylinder.Define(stage,path+'/Visual')
        UsdPhysics.RevoluteJoint.Define(stage,'/World/C26/wheel_'+name+'_joint')
    manifest=candidate.author_candidate(stage,wheel_drive_damping_si=damping_si)
    expected,_=candidate.wheel_damping_units(damping_si)
    for row in manifest['wheels']:
        drive=UsdPhysics.DriveAPI(stage.GetPrimAtPath(row['drive_joint']),'angular')
        assert drive.GetDampingAttr().Get()==pytest.approx(expected)
        assert drive.GetMaxForceAttr().Get()==.5
    assert manifest['assumptions']['wheel_drive_damping_si_requested']==damping_si


def test_candidate_filters_only_chassis_roller_pairs_and_preserves_contacts():
    stage = Usd.Stage.CreateInMemory()
    base = UsdGeom.Xform.Define(stage, '/World/C26/base_link').GetPrim()
    UsdPhysics.ArticulationRootAPI.Apply(base)
    articulation = PhysxSchema.PhysxArticulationAPI.Apply(base)
    articulation.CreateEnabledSelfCollisionsAttr().Set(True)
    for name in ('fl', 'fr', 'rl', 'rr'):
        wheel = '/World/C26/wheel_' + name + '_link'
        UsdGeom.Xform.Define(stage, wheel)
        UsdGeom.Cylinder.Define(stage, wheel + '/Visual')
        UsdPhysics.RevoluteJoint.Define(stage, '/World/C26/wheel_' + name + '_joint')
    source = Path(__file__).with_name('mecanum_candidate.py')
    spec = importlib.util.spec_from_file_location('contact_candidate', source)
    candidate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(candidate)
    manifest = candidate.author_candidate(stage)
    expected = {row['path'] for row in manifest['rollers']}
    filtered = {str(path) for path in UsdPhysics.FilteredPairsAPI(base).GetFilteredPairsRel().GetTargets()}
    assert filtered == expected, 'exclude chassis envelope contacts without disabling all self collision'
    assert articulation.GetEnabledSelfCollisionsAttr().Get() is True
    for row in manifest['rollers']:
        shape = stage.GetPrimAtPath(row['path'] + '/Cylinder')
        assert UsdPhysics.CollisionAPI(shape).GetCollisionEnabledAttr().Get() is True
    assert manifest['collision_approximation']['filtered_body_pairs'] == 40


def test_roller_mass_is_explicit_and_recorded_in_generated_bodies():
    import inspect
    source = Path(__file__).with_name('mecanum_candidate.py')
    spec = importlib.util.spec_from_file_location('mass_candidate', source)
    candidate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(candidate)
    assert 'roller_mass_kg' in inspect.signature(candidate.author_candidate).parameters
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, '/World/C26/base_link')
    for name in ('fl', 'fr', 'rl', 'rr'):
        wheel = '/World/C26/wheel_' + name + '_link'
        UsdGeom.Xform.Define(stage, wheel)
        UsdGeom.Cylinder.Define(stage, wheel + '/Visual')
        UsdPhysics.RevoluteJoint.Define(stage, '/World/C26/wheel_' + name + '_joint')
    manifest = candidate.author_candidate(stage, roller_mass_kg=.01)
    assert manifest['assumptions']['roller_mass_kg'] == .01
    for row in manifest['rollers']:
        assert UsdPhysics.MassAPI(stage.GetPrimAtPath(row['path'])).GetMassAttr().Get() == pytest.approx(.01)
