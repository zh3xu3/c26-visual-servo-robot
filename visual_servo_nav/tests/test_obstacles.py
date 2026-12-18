"""P0 obstacle guard behaviour: four action classes plus lost-sensor cases."""
import importlib
import math

import pytest


def api():
    return importlib.import_module('visual_servo_nav.obstacles')


def scan(*, front=5.0, back=5.0, left=5.0, right=5.0, age=0.0, n=360):
    """Synthetic 360-degree scan with one range per coarse direction."""
    ranges = [5.0] * n
    for i in range(n):
        angle = -math.pi + i * (2 * math.pi / n)
        deg = math.degrees(angle)
        if -45 <= deg <= 45:
            ranges[i] = front
        elif deg >= 135 or deg <= -135:
            ranges[i] = back
        elif 45 < deg < 135:
            ranges[i] = left
        else:
            ranges[i] = right
    return {'ranges': ranges, 'angle_min': -math.pi,
            'angle_increment': 2 * math.pi / n, 'mount_yaw': 0.0, 'age_s': age}


def test_open_field_allows_every_direction():
    guard = api().ObstacleGuard(min_clearance_m=0.15)
    for action in (api().FORWARD, api().BACKWARD, api().LEFT, api().RIGHT):
        allowed, reason = guard.check(action, scan())
        assert allowed, (action, reason)
        assert reason == 'clear'


def test_front_obstacle_blocks_forward_only():
    guard = api().ObstacleGuard(min_clearance_m=0.15)
    blocked = scan(front=0.10)
    assert guard.check(api().FORWARD, blocked) == (False, 'obstacle_in_path')
    assert guard.check(api().BACKWARD, blocked)[0] is True
    assert guard.check(api().LEFT, blocked)[0] is True


def test_back_obstacle_blocks_reverse():
    guard = api().ObstacleGuard(min_clearance_m=0.15)
    blocked = scan(back=0.10)
    assert guard.check(api().BACKWARD, blocked) == (False, 'obstacle_in_path')
    assert guard.check(api().FORWARD, blocked)[0] is True


def test_side_obstacle_blocks_the_matching_strafe():
    guard = api().ObstacleGuard(min_clearance_m=0.15)
    left_blocked = scan(left=0.10)
    assert guard.check(api().LEFT, left_blocked) == (False, 'obstacle_in_path')
    assert guard.check(api().RIGHT, left_blocked)[0] is True
    right_blocked = scan(right=0.10)
    assert guard.check(api().RIGHT, right_blocked) == (False, 'obstacle_in_path')


def test_search_spin_needs_clear_coverage_all_around():
    guard = api().ObstacleGuard(min_clearance_m=0.15)
    assert guard.check(api().SPIN, scan())[0] is True
    assert guard.check(api().SPIN, scan(front=0.10)) == (False, 'obstacle_in_path')
    assert guard.check(api().SPIN, scan(right=0.10)) == (False, 'obstacle_in_path')


def test_clearance_threshold_is_inclusive_of_the_boundary():
    guard = api().ObstacleGuard(min_clearance_m=0.15)
    assert guard.check(api().FORWARD, scan(front=0.15))[0] is True
    assert guard.check(api().FORWARD, scan(front=0.149)) == (False, 'obstacle_in_path')


def test_stale_scan_refuses_every_action():
    guard = api().ObstacleGuard(min_clearance_m=0.15, max_age_s=0.3)
    stale = scan(age=0.5)
    for action in (api().FORWARD, api().BACKWARD, api().LEFT, api().RIGHT, api().SPIN):
        allowed, reason = guard.check(action, stale)
        assert allowed is False
        assert reason == 'scan_stale'


def test_missing_scan_refuses_every_action():
    guard = api().ObstacleGuard(min_clearance_m=0.15)
    for action in (api().FORWARD, api().LEFT):
        assert guard.check(action, {}) == (False, 'no_scan')


def test_unknown_samples_inside_the_sector_block_the_action():
    """NaN or negative ranges must not be read as free space."""
    guard = api().ObstacleGuard(min_clearance_m=0.15)
    broken = scan()
    for i, raw in enumerate(broken['ranges']):
        angle = broken['angle_min'] + i * broken['angle_increment']
        if abs(math.degrees(angle)) <= 20:
            broken['ranges'][i] = float('nan')
            break
    allowed, reason = guard.check(api().FORWARD, broken)
    assert allowed is False
    assert reason == 'incomplete_coverage'


def test_partial_scan_leaves_uncovered_actions_blocked():
    guard = api().ObstacleGuard(min_clearance_m=0.15)
    partial = scan()
    # Keep only the front quadrant: a sideways strafe is now uncovered.
    keep = []
    for i, raw in enumerate(partial['ranges']):
        angle = partial['angle_min'] + i * partial['angle_increment']
        keep.append(raw if abs(math.degrees(angle)) <= 45 else float('nan'))
    partial['ranges'] = keep
    assert guard.check(api().FORWARD, partial)[0] is True
    allowed, reason = guard.check(api().LEFT, partial)
    assert allowed is False
    assert reason in ('no_coverage', 'incomplete_coverage')


def test_twist_gate_checks_every_implied_axis():
    guard = api().ObstacleGuard(min_clearance_m=0.15)
    blocked = scan(left=0.10)
    allowed, action, reason = guard.gate(0.08, 0.05, 0.0, blocked)
    assert allowed is False
    assert action == api().LEFT
    assert reason == 'obstacle_in_path'
    assert guard.gate(0.08, 0.0, 0.0, blocked)[0] is True


def test_pure_rotation_is_gated_as_a_spin():
    guard = api().ObstacleGuard(min_clearance_m=0.15)
    allowed, action, _ = guard.gate(0.0, 0.0, 0.12, scan(back=0.10))
    assert allowed is False
    assert action == api().SPIN


def test_idle_twist_needs_no_coverage():
    guard = api().ObstacleGuard(min_clearance_m=0.15)
    allowed, action, reason = guard.gate(0.0, 0.0, 0.0, {})
    assert allowed is True
    assert action == 'idle'


def test_plan_actions_maps_twist_components():
    plan = api().plan_actions
    assert plan(0.1, 0.0, 0.0) == [api().FORWARD]
    assert plan(-0.1, 0.0, 0.0) == [api().BACKWARD]
    assert plan(0.0, 0.1, 0.0) == [api().LEFT]
    assert plan(0.0, -0.1, 0.0) == [api().RIGHT]
    assert plan(0.1, 0.1, 0.1) == [api().SPIN, api().FORWARD, api().LEFT]
    assert plan(0.0, 0.0, 0.0) == []


def test_non_finite_twist_is_refused():
    with pytest.raises(ValueError):
        api().plan_actions(float('nan'), 0.0, 0.0)


def test_guard_configuration_is_validated():
    with pytest.raises(ValueError):
        api().ObstacleGuard(min_clearance_m=-1)
    with pytest.raises(ValueError):
        api().ObstacleGuard(min_clearance_m=float('nan'))
