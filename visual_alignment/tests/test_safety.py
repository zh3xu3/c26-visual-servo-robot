"""Software-only safety contract; simulated channels are not hardware mappings."""
import importlib
import pytest


@pytest.fixture
def api():
    class RequiredAPI:
        def __getattr__(self, name):
            assert importlib.util.find_spec('visual_alignment.safety') is not None, (
                'alignment safety gateway has not been implemented')
            return getattr(importlib.import_module('visual_alignment.safety'), name)
    return RequiredAPI()


def config(api, **changes):
    values = dict(channels=(0, 1, 2, 3, 4), gripper=5,
                  limits={i: (1000, 2000) for i in range(5)})
    values.update(changes)
    return api.MotionConfig(**values)


def gate(api, initial=None):
    return api.PreviewGateway(config(api), 'sim-session',
                              {i: 1500 for i in range(5)} if initial is None else initial)


def propose(g, **changes):
    args = dict(session='sim-session', frame_id=1, captured_at=0.0,
                now=0.0, delta={0: 2}, stable=True, duration_ms=200)
    args.update(changes)
    return g.preview(**args)


def test_default_disabled(api):
    with pytest.raises(ValueError, match='disabled'):
        propose(gate(api))


@pytest.mark.parametrize('changes', [dict(channels=(0, 1, 2, 3, 5)),
    dict(channels=(0, 1, 2, 3, 3)), dict(channels=(0, 1, 2, 3)),
    dict(channels=(0, 1, 2, 3, True)), dict(limits={})])
def test_bad_mapping_rejected(api, changes):
    with pytest.raises(ValueError):
        config(api, **changes)


def test_unknown_initial_refuses_enable(api):
    g = gate(api, {})
    with pytest.raises(ValueError, match='initial'):
        g.enable(0.0)


def test_valid_preview_no_gripper_and_no_hardware_sink(api):
    g = gate(api); g.enable(0.0)
    out = propose(g)
    assert out == b'{#000P1502T0200!}'
    assert g.commands[0] == 1502
    assert not hasattr(g, 'serial')


@pytest.mark.parametrize('delta', [{5: 1}, {6: 1}, {0: 6}, {0: -6},
    {0: 1.5}, {0: float('nan')}, {0: True}, {}])
def test_illegal_deltas_stop_and_preserve_commands(api, delta):
    g = gate(api); g.enable(0.0)
    with pytest.raises(ValueError):
        propose(g, delta=delta)
    assert not g.enabled
    assert g.commands == {i: 1500 for i in range(5)}


@pytest.mark.parametrize('changes', [dict(now=0.301), dict(captured_at=0.1),
    dict(session='other'), dict(stable=False), dict(now=float('nan')),
    dict(frame_id=True), dict(duration_ms=0), dict(duration_ms=200.5)])
def test_bad_observation_stops(api, changes):
    g = gate(api); g.enable(0.0)
    with pytest.raises(ValueError):
        propose(g, **changes)
    assert not g.enabled


def test_duplicate_frame_refused(api):
    g = gate(api); g.enable(0.0); propose(g)
    with pytest.raises(ValueError, match='frame'):
        propose(g, now=0.2, captured_at=0.2)


def test_action_in_flight_refused(api):
    g = gate(api); g.enable(0.0); propose(g)
    with pytest.raises(ValueError, match='flight'):
        propose(g, frame_id=2, now=0.1, captured_at=0.1)


def test_post_action_frame_required(api):
    g = gate(api); g.enable(0.0); propose(g)
    with pytest.raises(ValueError, match='settled'):
        propose(g, frame_id=2, now=0.2, captured_at=0.15)


def test_limit_crossing_refused(api):
    g = gate(api, {i: 2000 for i in range(5)}); g.enable(0.0)
    with pytest.raises(ValueError, match='limit'):
        propose(g)


def test_manual_takeover_requires_explicit_reenable(api):
    g = gate(api); g.enable(0.0); g.stop('manual_gripper')
    with pytest.raises(ValueError, match='disabled'):
        propose(g)
    assert g.reason == 'manual_gripper'


def test_time_budget_stops(api):
    g = gate(api); g.enable(0.0)
    with pytest.raises(ValueError, match='budget'):
        propose(g, now=30.0, captured_at=30.0)


def test_100_steps_then_budget_stop(api):
    g = gate(api); g.enable(0.0)
    for i in range(100):
        propose(g, frame_id=i+1, captured_at=i*0.25, now=i*0.25, delta={0: 1})
    with pytest.raises(ValueError, match='budget'):
        propose(g, frame_id=101, now=25.0, captured_at=25.0)


def test_reenable_cannot_reuse_frame(api):
    g = gate(api); g.enable(0.0); propose(g); g.stop('manual')
    g.enable(0.3)
    with pytest.raises(ValueError, match='frame'):
        propose(g, now=0.3, captured_at=0.3)


def test_frame_before_enable_refused(api):
    g = gate(api); g.enable(0.2)
    with pytest.raises(ValueError, match='enable'):
        propose(g, now=0.2, captured_at=0.1)


def test_short_action_does_not_bypass_5hz(api):
    g = gate(api); g.enable(0.0); propose(g, duration_ms=1)
    with pytest.raises(ValueError, match='rate'):
        propose(g, frame_id=2, now=0.01, captured_at=0.01)


def test_initial_command_outside_limits_refused(api):
    g = gate(api, {i: 2500 for i in range(5)})
    with pytest.raises(ValueError, match='initial'):
        g.enable(0.0)


def test_configuration_copies_mutable_limits(api):
    limits = {i: [1000, 2000] for i in range(5)}
    cfg = config(api, limits=limits)
    limits[0][0] = 1499
    assert cfg.limits[0] == (1000, 2000)


@pytest.fixture
def control_api(api):
    return api


def estimate(api, error, valid=True, confidence=0.9):
    return api.AlignmentEstimate(tuple(error), valid, confidence)


def controller(api, matrix=None, damping=0.05):
    g = gate(api); g.enable(0.0)
    return api.BoundedAlignmentController(
        g, matrix if matrix is not None else [[1.0 if r == c else 0.0 for c in range(5)] for r in range(5)],
        damping=damping)


def observe(c, api, error, **changes):
    args = dict(session='sim-session', frame_id=1, captured_at=0.0,
                now=0.0, stable=True, duration_ms=200)
    args.update(changes)
    return c.observe(estimate(api, error), **args)


def test_damped_solver_moves_against_normalized_error(control_api):
    c = controller(control_api)
    result = observe(c, control_api, [2.0, 0, 0, 0, 0])
    assert result.status == 'adjusting'
    assert -5 <= result.pwm_delta[0] < 0
    assert result.status != 'aligned'


@pytest.mark.parametrize('matrix', [
    [[1.0 if r == c else 0.0 for c in range(5)] for r in range(4)],
    [[0.0] * 5 for _ in range(5)],
    [[1.0 if r == c else 0.0 for c in range(5)] for r in range(5)] + [[0.0] * 5],
    [[float('nan') if (r, c) == (0, 0) else (1.0 if r == c else 0.0)
     for c in range(5)] for r in range(5)],
])
def test_invalid_response_matrix_rejected(control_api, matrix):
    with pytest.raises(ValueError):
        controller(control_api, matrix)


def test_singular_response_matrix_stops_before_preview(control_api):
    g = gate(control_api); g.enable(0.0)
    singular = [[1.0] * 5 for _ in range(5)]
    with pytest.raises(ValueError, match='degenerate'):
        control_api.BoundedAlignmentController(g, singular)
    assert g.commands == {i: 1500 for i in range(5)}


@pytest.mark.parametrize('estimate_value', [
    (False, 0.9, [0, 0, 0, 0, 0]),
    (True, 0.1, [2, 0, 0, 0, 0]),
    (True, float('nan'), [0, 0, 0, 0, 0]),
    (True, 0.9, [0, 0, 0, 0]),
    (True, 0.9, [0, 0, 0, 0, float('inf')]),
])
def test_invalid_or_low_confidence_estimate_stops(control_api, estimate_value):
    valid, confidence, error = estimate_value
    c = controller(control_api)
    result = c.observe(control_api.AlignmentEstimate(tuple(error), valid, confidence),
                       session='sim-session', frame_id=1, captured_at=0.0,
                       now=0.0, stable=True, duration_ms=200)
    assert result.status == 'unknown_observation'
    assert not c.gateway.enabled


def test_three_consecutive_error_increases_stop(control_api):
    c = controller(control_api)
    magnitudes = [0.10, 0.20, 0.30, 0.40]
    for i, mag in enumerate(magnitudes):
        result = observe(c, control_api, [mag, 0, 0, 0, 0], frame_id=i+1,
                         captured_at=i*0.25, now=i*0.25)
    assert result.status == 'error_increasing'
    assert not c.gateway.enabled


def test_error_increase_counter_resets_when_error_falls(control_api):
    c = controller(control_api)
    seq = [1.1, 1.2, 1.15, 1.2, 1.25]
    for i, mag in enumerate(seq):
        result = observe(c, control_api, [mag, 0, 0, 0, 0], frame_id=i+1,
                         captured_at=i*0.25, now=i*0.25)
    assert result.status == 'adjusting'
    assert c.gateway.enabled


def test_aligned_requires_five_fresh_observations_and_one_second(control_api):
    c = controller(control_api)
    for i, ts in enumerate([0.0, 0.2, 0.4, 0.6]):
        result = observe(c, control_api, [0.01] * 5, frame_id=i+1,
                         captured_at=ts, now=ts)
        assert result.status != 'aligned'
    result = observe(c, control_api, [0.01] * 5, frame_id=5,
                     captured_at=0.8, now=0.8)
    assert result.status != 'aligned'
    result = observe(c, control_api, [0.01] * 5, frame_id=6,
                     captured_at=1.0, now=1.0)
    assert result.status == 'aligned'
    assert result.preview is None
    assert not c.gateway.enabled


def test_error_outside_tolerance_produces_preview_only(control_api):
    c = controller(control_api)
    result = observe(c, control_api, [1.2, 0, 0, 0, 0])
    assert result.status == 'adjusting'
    assert result.preview is not None
    assert not hasattr(c.gateway, 'serial')


@pytest.mark.parametrize('bad_estimate', [
    lambda api: api.AlignmentEstimate((0, 0, 0, 0, 0), True, '0.9'),
    lambda api: api.AlignmentEstimate(None, True, 0.9),
    lambda api: api.AlignmentEstimate((0, 0, 0, 0, 0), 1, 0.9),
    lambda api: api.AlignmentEstimate((0, 0, 0, 0, 0), True, 1.1),
    lambda api: api.AlignmentEstimate((True, 0, 0, 0, 0), True, 0.9),
])
def test_malformed_estimate_fails_closed(bad_estimate, control_api):
    c = controller(control_api)
    result = c.observe(bad_estimate(control_api), session='sim-session',
                       frame_id=1, captured_at=0.0, now=0.0,
                       stable=True, duration_ms=200)
    assert result.status == 'unknown_observation'
    assert not c.gateway.enabled


@pytest.mark.parametrize('field,value', [
    ('captured_at', '0.0'),
    ('now', '0.0'),
])
def test_malformed_controller_timestamp_fails_closed(field, value, control_api):
    c = controller(control_api)
    result = observe(c, control_api, [2, 0, 0, 0, 0], **{field: value})
    assert result.status == 'invalid_observation_time'
    assert not c.gateway.enabled


def test_gateway_enable_rejects_nonnumeric_clock(control_api):
    g = gate(control_api)
    with pytest.raises(ValueError):
        g.enable('0.0')
    assert not g.enabled


def test_gateway_preview_rejects_malformed_timestamp(control_api):
    g = gate(control_api); g.enable(0.0)
    with pytest.raises(ValueError):
        g.preview(session='sim-session', frame_id=1, captured_at='0.1',
                  now=0.2, delta={0: 1}, stable=True, duration_ms=200)
    assert not g.enabled


@pytest.fixture
def geometry_api():
    class RequiredGeometryAPI:
        def __getattr__(self, name):
            assert importlib.util.find_spec('visual_alignment.geometry') is not None, (
                'cuboid pose solver has not been implemented')
            return getattr(importlib.import_module('visual_alignment.geometry'), name)
    return RequiredGeometryAPI()


def test_pose_solver_recovers_synthetic_cuboid_pose(geometry_api):
    import cv2
    import numpy as np
    solver = geometry_api.CuboidPoseSolver(
        dimensions_mm=(60.0, 35.0, 25.0),
        camera_matrix=((260.0, 0.0, 160.0), (0.0, 260.0, 120.0), (0.0, 0.0, 1.0)),
        distortion=(0.0, 0.0, 0.0, 0.0, 0.0), max_reprojection_px=3.0)
    object_points = solver.object_points
    rotation = np.array([0.08, -0.11, 0.03], dtype=np.float64)
    translation = np.array([10.0, -20.0, 420.0], dtype=np.float64)
    projected, _ = cv2.projectPoints(object_points, rotation, translation,
                                     np.array(solver.camera_matrix), np.array(solver.distortion))
    points = projected.reshape(-1, 2)
    result = solver.solve(points, [True] * 8)
    assert result.valid
    assert result.reprojection_rms_px < 1e-3
    assert result.translation_m == pytest.approx(tuple(translation / 1000.0), abs=1e-4)


@pytest.mark.parametrize('visible_count', [0, 3, 4, 5])
def test_pose_solver_rejects_too_few_visible_corners(geometry_api, visible_count):
    solver = geometry_api.CuboidPoseSolver(
        dimensions_mm=(60, 35, 25),
        camera_matrix=((260, 0, 160), (0, 260, 120), (0, 0, 1)),
        distortion=(0, 0, 0, 0, 0), max_reprojection_px=3)
    result = solver.solve([(0, 0)] * 8, [i < visible_count for i in range(8)])
    assert not result.valid
    assert result.reason == 'insufficient_visible_points'


def test_pose_solver_rejects_nonfinite_and_bad_point_shapes(geometry_api):
    solver = geometry_api.CuboidPoseSolver(
        dimensions_mm=(60, 35, 25),
        camera_matrix=((260, 0, 160), (0, 260, 120), (0, 0, 1)),
        distortion=(0, 0, 0, 0, 0), max_reprojection_px=3)
    assert not solver.solve([(float('nan'), 0)] * 8, [True] * 8).valid
    assert not solver.solve([(0,)] * 8, [True] * 8).valid


def test_pose_solver_rejects_high_reprojection_residual(geometry_api):
    solver = geometry_api.CuboidPoseSolver(
        dimensions_mm=(60, 35, 25),
        camera_matrix=((260, 0, 160), (0, 260, 120), (0, 0, 1)),
        distortion=(0, 0, 0, 0, 0), max_reprojection_px=0.05)
    points = [(20 + i * 13, 30 + (i % 3) * 11) for i in range(8)]
    result = solver.solve(points, [True] * 8)
    assert not result.valid
    assert result.reason in ('reprojection_error', 'pnp_failed')
