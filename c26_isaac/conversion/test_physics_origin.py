"""Map coordinates must remain unchanged when native physics is rebased."""
import numpy as np
import pytest


def frame(origin):
    from c26_isaac.conversion.physics_origin import PhysicsMapFrame
    return PhysicsMapFrame(origin)


def test_round_trip_and_inputs_preserved():
    origin=np.array([6.,5.9]); point=np.array([6.2,7.17])
    f=frame(origin)
    assert f.to_local(point)==pytest.approx([.2,1.27])
    assert f.to_map(f.to_local(point))==pytest.approx(point)
    origin[:]=99.
    assert f.to_local(point)==pytest.approx([.2,1.27])
    assert point==pytest.approx([6.2,7.17])


def test_local_float32_transport_preserves_small_displacements_better():
    f=frame([6.,5.9]); point=np.array([6.12345672,5.91234567])
    direct=point.astype(np.float32).astype(float)
    rebased=f.to_map(f.to_local(point).astype(np.float32))
    assert np.max(abs(rebased-point))<1e-8
    assert np.max(abs(rebased-point))<np.max(abs(direct-point))


@pytest.mark.parametrize('value',[[1.],[1.,2.,3.],[float('nan'),0.],[0.,float('inf')]])
def test_invalid_origin_rejected(value):
    with pytest.raises(ValueError):frame(value)


@pytest.mark.parametrize('method',['to_local','to_map'])
@pytest.mark.parametrize('value',[[1.],[1.,2.,3.],[float('nan'),0.],[0.,float('inf')]])
def test_invalid_point_rejected(method,value):
    with pytest.raises(ValueError):getattr(frame([6.,5.9]),method)(value)
