import math
import numpy as np
import pytest

from navigation_optimization.coherent_benchmark import (
    coherent_sample, ray_circle_distance, response_step, make_layouts,
    make_noise, PROFILES, BENCHMARK_SCOPE,
)


class CapturePlanner:
    def __init__(self): self.position = None
    def set_obstacles(self, obstacles): self.obstacles = obstacles
    def plan(self, start, goal):
        self.position = np.asarray(start).copy()
        return [start, (start[0] + .2, start[1] - .1)]


def test_bias_is_applied_once_to_one_coherent_pose_and_subgoal():
    planner = CapturePlanner()
    observed = []
    result = coherent_sample([2., 3., .1], [.03, -.02], .04, [0., 0., 0.],
                             [3., 3.], [5.] * 360, 1., planner,
                             policy=lambda obs: observed.append(obs.copy()) or np.zeros(3))
    measured = np.array([2.03, 2.98])
    assert planner.position == pytest.approx(measured)
    assert np.array(result['measured_pose'][:2]) == pytest.approx(measured)
    assert np.array(result['world_subgoal'][:2]) - measured == pytest.approx([.2, -.1])
    assert observed[0][62] == pytest.approx(.14)
    assert observed[0][66:68] == pytest.approx([.2, -.1])
    assert np.array(result['world_subgoal'][:2]) != pytest.approx([2.23, 2.89])
    assert result['position_error_bound_m'] == pytest.approx(np.hypot(.03, -.02))
    assert result['controller']['actuator_twist'] == [0., 0., 0.]


@pytest.mark.parametrize('pose,bias', [([1, 2, 0], [True, 0]), ([1, 2, 0], [float('nan'), 0]), ([1, 2], [0, 0])])
def test_invalid_parameters_fail_explicitly(pose, bias):
    with pytest.raises((ValueError, TypeError)):
        coherent_sample(pose, bias, 0., [0., 0.], [2., 2.], [5.] * 360,
                        1., CapturePlanner(), policy=lambda obs: np.zeros(3))


def test_synthetic_full_circle_ray_circle_intersections():
    assert ray_circle_distance([0, 0], 0., [2, 0, .5], 5.) == pytest.approx(1.5)
    assert ray_circle_distance([0, 0], math.pi, [2, 0, .5], 5.) == 5.


def test_response_has_declared_delay_and_bounded_first_order_acceleration():
    queue = [[0., 0., 0.]] * 4
    velocity, queue = response_step([.1, .1, .1], [0., 0., 0.], queue, .05, .2, .5, .5)
    assert velocity == [0., 0., 0.]
    for _ in range(3):
        velocity, queue = response_step([.1, .1, .1], [0., 0., 0.], queue, .05, .2, .5, .5)
    velocity, _ = response_step([.1, .1, .1], [0., 0., 0.], queue, .05, .2, .5, .5)
    assert velocity[0] == pytest.approx(.025)


def test_layout_and_noise_are_profile_independent_and_reproducible():
    a = make_layouts(17, 2, 4)
    b = make_layouts(17, 2, 4)
    assert a == b
    noise = make_noise(17, 2, 50)
    assert noise.shape == (50, 360)
    assert make_noise(17, 2, 50).tobytes() == noise.tobytes()
    assert set(PROFILES) == {'base', 'xy_bias', 'yaw_bias', 'scan_noise', 'delayed_response', 'combined'}


def test_scope_is_explicitly_cpu_kinematic_only():
    assert BENCHMARK_SCOPE == 'CPU kinematic/velocity-response benchmark, not native physics/wheel motor or real robot qualification'
