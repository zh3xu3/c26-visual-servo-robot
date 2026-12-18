"""The complete uncertainty capsule must be clear, not a padded square stencil."""
import math

import numpy as np
import pytest

from navigation_optimization.coherent_benchmark import _make_approach_guard


class Grid:
    resolution = .05
    grid_width = grid_height = 200
    obstacle_radius = 0.

    def __init__(self, cell):
        self.grid = np.zeros((200,200))
        self.grid[cell[1],cell[0]] = 1.

    def world_to_grid(self,x,y):
        return int(math.floor(x/.05)),int(math.floor(y/.05))


@pytest.mark.parametrize('pose,endpoint,velocity,bound,cell', [
    ([3.217332072662056,1.7664808263246368,0.], [3.2664044984745386,1.8536123191181968], [.03113276698,.08846437931,0.], .014142135623730952, (63,37)),
    ([6.233487710284516,7.229535066677834,0.], [6.136590331720635,7.258778005062248], [-.09796961397,.0254205782,0.], .03414213562373096, (122,143)),
])
def test_recorded_square_stencil_false_rejection_is_clear(pose,endpoint,velocity,bound,cell):
    guard = _make_approach_guard(Grid(cell), [])
    assert guard({'pose':pose,'world_velocity':velocity}, endpoint, bound)


def test_actual_capsule_tangent_is_rejected_but_positive_gap_is_clear():
    guard = _make_approach_guard(Grid((30,21)), [])
    sample={'pose':[1.,1.,0.],'world_velocity':[0.,0.,0.]}
    assert not guard(sample,[2.,1.],.05)
    assert guard(sample,[2.,1.],.049)


def test_millimetre_corner_crossing_is_rejected_without_sampling_gaps():
    guard = _make_approach_guard(Grid((30,20)), [])
    assert not guard({'pose':[1.499,1.049,0.],'world_velocity':[0.,0.,0.]},[1.551,.997],0.)


def test_current_velocity_sweep_is_checked_even_if_command_is_clear():
    guard = _make_approach_guard(Grid((30,20)), [])
    assert not guard({'pose':[1.4,1.025,0.],'world_velocity':[.2,0.,0.]},[1.4,.9],0.)


def test_unknown_cell_and_map_boundary_are_not_free_space():
    grid=Grid((30,20));grid.grid[20,30]=float('nan')
    guard=_make_approach_guard(grid,[])
    assert not guard({'pose':[1.4,1.025,0.],'world_velocity':[0.,0.,0.]},[1.6,1.025],0.)
    assert not guard({'pose':[.01,1.,0.],'world_velocity':[0.,0.,0.]},[.01,1.1],.02)


@pytest.mark.parametrize('point',[(1.47,.96),(1.58,.96),(1.47,1.09),(1.58,1.09)])
def test_stationary_uncertainty_disk_has_exact_three_four_five_corner_distance(point):
    guard=_make_approach_guard(Grid((30,20)),[])
    sample={'pose':[*point,0.],'world_velocity':[0.,0.,0.]}
    assert guard(sample,list(point),.049)
    assert not guard(sample,list(point),.05)
