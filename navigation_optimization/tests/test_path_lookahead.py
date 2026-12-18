import numpy as np
import pytest
from navigation_optimization.path_lookahead import lookahead_delta,segment_clear


def test_dense_safe_path_uses_visible_half_meter_not_first_ten_centimeters():
    path=[(x,0.) for x in np.arange(0.,1.01,.05)]
    result=lookahead_delta(path,[0.,0.],.5,lambda a,b:True)
    assert np.allclose(result,[.5,0.])


def test_blocked_prefix_never_shortcuts_through_obstacle():
    path=[(x,0.) for x in [0.,.05,.1,.15,.2,.3,.5]]
    clear=lambda a,b:segment_clear(a,b,[(.3,0.,.1)],0.)
    assert np.allclose(lookahead_delta(path,[0.,0.],.5,clear),[.15,0.])


def test_continuous_segment_checks_midpoint_not_only_endpoints():
    assert segment_clear([0,0],[1,0],[(.5,0,.1)],0.) is False
    assert segment_clear([0,.3],[1,.3],[(.5,0,.1)],.1) is True
    assert segment_clear([0,.15],[1,.15],[(.5,0,.1)],.1) is False


def test_zero_length_and_goal_inside_cap_are_finite():
    assert np.allclose(lookahead_delta([(0,0)],[0,0],.5,lambda a,b:True),[0,0])
    assert np.allclose(lookahead_delta([(0,0),(.3,.1)],[0,0],.5,lambda a,b:True),[.3,.1])


@pytest.mark.parametrize('path,position,cap', [([], [0,0],.5),([(0,0)],[0,0],0.),
    ([(0,0),(float('nan'),0)],[0,0],.5)])
def test_bad_path_is_not_silently_treated_as_free(path,position,cap):
    with pytest.raises(ValueError):lookahead_delta(path,position,cap,lambda a,b:True)
