import math
import numpy as np
import pytest
from navigation_optimization.sensor_stress import perturb_worker


def obs():
    value=np.zeros((1,70),dtype=np.float32);value[:,:60]=.5;value[:,66]=.5/7.5;value[:,68]=.5/7.5;return value


def test_bias_recomputes_consistent_worker_goal_heading_and_distance():
    value=obs();result=perturb_worker(value,np.random.default_rng(3),0.,[.1,.1],.2)
    assert np.allclose(result[0,66:68],[.4/7.5,-.1/7.5])
    assert result[0,68]==pytest.approx(math.hypot(.4,.1)/7.5)
    assert result[0,69]==pytest.approx(math.atan2(-.1,.4)-.2)
    assert np.allclose(value,obs())


def test_seeded_noise_is_repeatable_bounded_and_nonzero():
    a=perturb_worker(obs(),np.random.default_rng(4),.03,[0,0],0)
    b=perturb_worker(obs(),np.random.default_rng(4),.03,[0,0],0)
    assert np.array_equal(a,b) and not np.array_equal(a,obs())
    assert np.all((a[:,:60]>=0)&(a[:,:60]<=1))


@pytest.mark.parametrize('std,bias,yaw',[(float('nan'),[0,0],0),(-1,[0,0],0),(.1,[1,0],0),(.1,[0,0],float('nan'))])
def test_invalid_stress_configuration_rejected(std,bias,yaw):
    with pytest.raises(ValueError):perturb_worker(obs(),np.random.default_rng(0),std,bias,yaw)
