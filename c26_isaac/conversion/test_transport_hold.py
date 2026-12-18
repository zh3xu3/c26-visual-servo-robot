"""Explicit simulation-only finite arm actuation, without changing wheel drives."""
import math
import pytest

pytest.importorskip('pxr')
from pxr import Usd, UsdPhysics
from c26_isaac.conversion import mecanum_candidate as candidate


def stage_with_arm():
    stage=Usd.Stage.CreateInMemory()
    for i in range(1,7):
        joint=UsdPhysics.RevoluteJoint.Define(stage,f'/World/C26/Joints/arm_joint_{i}_joint')
        joint.CreateLowerLimitAttr().Set(-90.)
        joint.CreateUpperLimitAttr().Set(90.)
    wheel=UsdPhysics.RevoluteJoint.Define(stage,'/World/C26/Joints/wheel_fl_joint')
    UsdPhysics.DriveAPI.Apply(wheel.GetPrim(),'angular').CreateDampingAttr().Set(20.)
    for side in ('left','right'):
        joint=UsdPhysics.PrismaticJoint.Define(stage,f'/World/C26/Joints/gripper_{side}_joint')
        joint.CreateLowerLimitAttr().Set(0.)
        joint.CreateUpperLimitAttr().Set(.03)
    return stage


def test_hold_is_finite_in_si_units_and_does_not_change_wheel():
    stage=stage_with_arm()
    manifest=candidate.author_transport_hold(stage)
    assert manifest['engineering_not_calibrated'] is True
    assert manifest['hardware_verified'] is False
    assert len(manifest['joints'])==8
    for path in manifest['arm_joints']:
        d=UsdPhysics.DriveAPI(stage.GetPrimAtPath(path),'angular')
        assert d.GetStiffnessAttr().Get()==pytest.approx(50.*math.pi/180.)
        assert d.GetDampingAttr().Get()==pytest.approx(2.*math.pi/180.)
        assert d.GetMaxForceAttr().Get()==1.
        assert d.GetTargetPositionAttr().Get()==0.
        assert d.GetTargetVelocityAttr().Get()==0.
    assert UsdPhysics.DriveAPI(stage.GetPrimAtPath('/World/C26/Joints/wheel_fl_joint'),'angular').GetDampingAttr().Get()==20.


def test_gripper_is_held_with_finite_linear_force():
    stage=stage_with_arm()
    manifest=candidate.author_transport_hold(stage)
    assert len(manifest['gripper_joints'])==2
    for path in manifest['gripper_joints']:
        d=UsdPhysics.DriveAPI(stage.GetPrimAtPath(path),'linear')
        assert d.GetMaxForceAttr().Get()==2.
        assert d.GetStiffnessAttr().Get()==1000.
        assert d.GetDampingAttr().Get()==10.
        assert d.GetTargetPositionAttr().Get()==0.


@pytest.mark.parametrize('fault',['missing','existing_drive','zero_outside_limits'])
def test_invalid_arm_rejected_before_any_partial_authoring(fault):
    stage=stage_with_arm()
    path='/World/C26/Joints/arm_joint_6_joint'
    if fault=='missing':stage.GetPrimAtPath(path).SetActive(False)
    elif fault=='existing_drive':UsdPhysics.DriveAPI.Apply(stage.GetPrimAtPath(path),'angular')
    else:UsdPhysics.RevoluteJoint(stage.GetPrimAtPath(path)).GetLowerLimitAttr().Set(10.)
    before=stage.GetRootLayer().ExportToString()
    with pytest.raises(ValueError):candidate.author_transport_hold(stage)
    assert stage.GetRootLayer().ExportToString()==before
