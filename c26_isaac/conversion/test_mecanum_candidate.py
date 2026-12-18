"""Geometry and command convention for an explicitly uncalibrated roller candidate."""
import importlib,importlib.util,math
import pytest

def module():
    assert importlib.util.find_spec('c26_isaac.conversion.mecanum_candidate') is not None,'roller candidate missing'
    return importlib.import_module('c26_isaac.conversion.mecanum_candidate')

def test_roller_axes_are_tangential_and_45_degrees_to_axle():
    for sign in [-1,1]:
        layout=module().roller_layout(.04,.035,10,sign)
        assert len(layout)==10
        for row in layout:
            c,u=row['center'],row['axis']
            assert abs(sum(v*v for v in u)-1)<1e-10
            assert abs(sum(a*b for a,b in zip(c,u)))<1e-10
            assert abs(u[1]-sign/math.sqrt(2))<1e-10
            assert abs(math.hypot(c[0],c[2])+row['radius']-.04)<1e-10

def test_velocity_mapping_matches_measured_child_parent_joint_sign():
    m=module();r=.04;k=.355
    assert m.body_to_wheels(.04,0.,0.,r,.2,.155)==pytest.approx([-1,-1,-1,-1])
    assert m.body_to_wheels(0.,.04,0.,r,.2,.155)==pytest.approx([1,-1,-1,1])
    assert m.body_to_wheels(0.,0.,.1,r,.2,.155)==pytest.approx([k*.1/r,-k*.1/r,k*.1/r,-k*.1/r])

def test_malformed_parameters_are_rejected():
    for values in [(0.,.035,10,1),(.04,.035,0,1),(.04,.035,10,0)]:
        with pytest.raises(ValueError):module().roller_layout(*values)
    with pytest.raises(ValueError):module().body_to_wheels(float('nan'),0.,0.,.04,.2,.155)


def test_si_damping_conversion_is_explicit_and_keeps_legacy_default():
    m=module()
    assert m.wheel_damping_units(None)==pytest.approx((20.,20.*180./math.pi))
    assert m.wheel_damping_units(20.)==pytest.approx((20.*math.pi/180.,20.))


@pytest.mark.parametrize('value',[True,0.,-1.,float('nan'),float('inf'),'20'])
def test_invalid_si_damping_rejected(value):
    with pytest.raises(ValueError):module().wheel_damping_units(value)
