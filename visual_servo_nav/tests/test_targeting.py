"""Same-colour target selection with anti-jump tracking."""
import importlib

import pytest


def api():
    return importlib.import_module('visual_servo_nav.targeting')


def box(x, y, w, h, color='red'):
    return {'color': color, 'box_xywh': [x, y, w, h], 'confidence': .5}


def test_first_frame_takes_the_nearest_candidate_by_bottom_edge():
    accepted = [box(40, 20, 30, 30), box(120, 100, 40, 40), box(250, 60, 20, 20)]
    chosen = api().select_target(accepted, 'red', None, 60)
    assert chosen['box_xywh'] == [120, 100, 40, 40]


def test_only_the_requested_colour_is_considered():
    accepted = [box(120, 100, 40, 40, color='blue'), box(40, 20, 30, 30, color='red')]
    chosen = api().select_target(accepted, 'red', None, 60)
    assert chosen['box_xywh'] == [40, 20, 30, 30]
    with pytest.raises(ValueError):      # colour is validated, never coerced
        api().select_target(accepted, 'green', None, 60)


def test_tracking_prefers_the_candidate_within_the_jump_radius():
    previous = box(120, 100, 40, 40)
    # A nearer distractor appears far away; the tracked box barely moved.
    accepted = [box(20, 200, 40, 40), box(130, 105, 40, 40)]
    chosen = api().select_target(accepted, 'red', previous, 60)
    assert chosen['box_xywh'] == [130, 105, 40, 40]


def test_tracking_ignores_candidates_beyond_the_jump_radius():
    previous = box(120, 100, 40, 40)
    accepted = [box(20, 200, 40, 40)]
    assert api().select_target(accepted, 'red', previous, 60) is None


def test_tracking_falls_back_to_the_nearest_when_the_radius_finds_nothing():
    """Loss of the tracked box must not silently re-acquire a distractor."""
    previous = box(120, 100, 40, 40)
    accepted = [box(20, 200, 40, 40)]
    assert api().select_target(accepted, 'red', previous, 60, reacquire=False) is None


def test_no_candidates_yields_none():
    assert api().select_target([], 'red', None, 60) is None


def test_malformed_candidates_are_refused_not_skipped():
    with pytest.raises(ValueError):
        api().select_target([{'color': 'red', 'box_xywh': [1, 2, 3]}], 'red', None, 60)
    with pytest.raises(ValueError):
        api().select_target('not-a-list', 'red', None, 60)


def test_jump_radius_must_be_a_positive_finite_radius():
    with pytest.raises(ValueError):
        api().select_target([box(1, 1, 5, 5)], 'red', None, -1)


def test_same_color_ambiguity_returns_none_instead_of_guessing():
    # Two equidistant red cubes on initial acquisition -> undecided (None)
    tied = [box(60, 80, 40, 40, 'red'), box(220, 82, 40, 40, 'red')]
    assert api().select_target(tied, 'red', None, 60) is None
    # Two red cubes equidistant from previous tracked position -> undecided (None)
    prev = box(140, 80, 40, 40, 'red')
    tied_track = [box(120, 80, 40, 40, 'red'), box(160, 80, 40, 40, 'red')]
    assert api().select_target(tied_track, 'red', prev, 60) is None

