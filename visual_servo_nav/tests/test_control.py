"""Two-stage mecanum IBVS law: APPROACH rotation, FINE_ALIGN strafe, hard caps."""
import importlib
import math

import pytest


def api():
    return importlib.import_module('visual_servo_nav.control')


def cfg(**overrides):
    import visual_servo_nav.config as config_module
    from pathlib import Path
    import json, tempfile
    payload = json.loads((Path(__file__).resolve().parents[2] / 'visual_servo_config.json')
                         .read_text(encoding='utf-8'))
    payload['calibrated'] = True
    for dotted, value in overrides.items():
        node, parts = payload, dotted.split('.')
        for part in parts[:-1]:
            node = node[part]
        node[parts[-1]] = value
    handle = tempfile.NamedTemporaryFile('w', suffix='.json', delete=False, encoding='utf-8')
    json.dump(payload, handle)
    handle.close()
    return config_module.load_config(Path(handle.name))


def law(**overrides):
    return api().ControlLaw(cfg(**overrides))


def test_far_target_rotates_toward_centre_and_drives_forward():
    control = law()
    out = control.compute(cx=260, y_bottom=60)
    assert out['state'] == 'APPROACH'
    assert out['omega'] < 0            # object right of centre -> clockwise
    assert out['vx'] > 0               # still far -> forward
    assert out['vy'] == 0.


def test_far_target_left_of_centre_rotates_the_other_way():
    control = law()
    out = control.compute(cx=60, y_bottom=60)
    assert out['state'] == 'APPROACH'
    assert out['omega'] > 0
    assert out['vx'] > 0


def test_near_target_switches_to_strafe_without_rotation():
    control = law()
    out = control.compute(cx=260, y_bottom=220)
    assert out['state'] == 'FINE_ALIGN'
    assert out['omega'] == 0.
    assert out['vy'] < 0               # object right -> strafe right
    # Slow reverse is permitted here, but only within the documented bound.
    assert -.04 <= out['vx'] <= control.config.max_vx_slow


def test_near_target_left_of_centre_strafes_left():
    control = law()
    out = control.compute(cx=60, y_bottom=220)
    assert out['vy'] > 0


def test_outputs_never_exceed_the_configured_caps():
    control = law()
    for cx, y_bottom in [(0, 0), (320, 0), (0, 240), (320, 240), (160, 200)]:
        out = control.compute(cx=cx, y_bottom=y_bottom)
        assert -control.config.max_omega <= out['omega'] <= control.config.max_omega
        # FINE_ALIGN may creep backwards by at most 4 cm/s; APPROACH never reverses.
        assert -.04 <= out['vx'] <= control.config.max_vx
        assert -control.config.max_vy <= out['vy'] <= control.config.max_vy


def test_deadband_zeroes_the_lateral_term_only_inside_tolerance():
    control = law(**{'limits.tol_x': 20})
    inside = control.compute(cx=160 + 10, y_bottom=220)
    assert inside['vy'] == 0.
    outside = control.compute(cx=160 + 40, y_bottom=220)
    assert outside['vy'] != 0.


def test_vertical_deadband_zeroes_the_forward_command():
    control = law(**{'limits.tol_y': 30})
    out = control.compute(cx=160, y_bottom=control.config.y_bottom_target - 5)
    assert out['vx'] == 0.


def test_forward_command_never_reverses_in_approach():
    control = law()
    out = control.compute(cx=160, y_bottom=0)
    assert out['vx'] >= 0.


def test_fine_align_allows_a_small_bounded_reverse():
    control = law()
    out = control.compute(cx=160, y_bottom=239)
    assert out['vx'] >= -.04


def test_hysteresis_keeps_fine_align_below_the_entry_threshold():
    control = law()
    entry = control.config.y_near_thresh
    control.compute(cx=160, y_bottom=entry)          # enter FINE_ALIGN
    stayed = control.compute(cx=160, y_bottom=entry - 15)  # below entry, above exit
    assert stayed['state'] == 'FINE_ALIGN'
    dropped = control.compute(cx=160, y_bottom=entry - 40)
    assert dropped['state'] == 'APPROACH'


def test_arrived_needs_consecutive_in_tolerance_frames():
    control = law()
    y = control.config.y_bottom_target
    for _ in range(control.config.arrived_confirm_frames - 1):
        out = control.compute(cx=control.config.cx_target, y_bottom=y)
        assert out['state'] != 'ARRIVED'
    final = control.compute(cx=control.config.cx_target, y_bottom=y)
    assert final['state'] == 'ARRIVED'
    assert (final['vx'], final['vy'], final['omega']) == (0., 0., 0.)


def test_arrived_counter_resets_when_the_error_grows():
    control = law()
    y = control.config.y_bottom_target
    for _ in range(max(1, control.config.arrived_confirm_frames - 1)):
        control.compute(cx=control.config.cx_target, y_bottom=y)
    control.compute(cx=control.config.cx_target + 120, y_bottom=10)
    out = control.compute(cx=control.config.cx_target, y_bottom=y)
    assert out['state'] != 'ARRIVED'


def test_arrived_is_latched_forever():
    control = law()
    y = control.config.y_bottom_target
    for _ in range(control.config.arrived_confirm_frames):
        control.compute(cx=control.config.cx_target, y_bottom=y)
    later = control.compute(cx=10, y_bottom=10)
    assert later['state'] == 'ARRIVED'
    assert later['latched'] is True
    assert (later['vx'], later['vy'], later['omega']) == (0., 0., 0.)


def test_sign_map_flips_each_axis_independently():
    normal = law().compute(cx=260, y_bottom=220)
    flipped = law(**{'signs.vy': -1}).compute(cx=260, y_bottom=220)
    assert flipped['vy'] == pytest.approx(-normal['vy'])
    assert flipped['vx'] == pytest.approx(normal['vx'])
    flipped_x = law(**{'signs.vx': -1}).compute(cx=260, y_bottom=220)
    assert flipped_x['vx'] == pytest.approx(-normal['vx'])


def test_flipped_vx_sign_preserves_approach_forward_magnitude():
    normal = law().compute(cx=160, y_bottom=60)
    flipped = law(**{'signs.vx': -1}).compute(cx=160, y_bottom=60)
    assert normal['state'] == 'APPROACH'
    assert normal['vx'] == pytest.approx(0.12)
    assert flipped['vx'] == pytest.approx(-normal['vx'])


def test_flipped_vx_sign_preserves_fine_align_forward_and_reverse_caps():
    normal_fwd = law().compute(cx=160, y_bottom=160)
    flipped_fwd = law(**{'signs.vx': -1}).compute(cx=160, y_bottom=160)
    assert normal_fwd['state'] == 'FINE_ALIGN'
    assert normal_fwd['vx'] == pytest.approx(0.06)
    assert flipped_fwd['vx'] == pytest.approx(-0.06)

    normal_rev = law().compute(cx=160, y_bottom=239)
    flipped_rev = law(**{'signs.vx': -1}).compute(cx=160, y_bottom=239)
    assert normal_rev['vx'] == pytest.approx(-0.04)
    assert flipped_rev['vx'] == pytest.approx(0.04)


def test_law_refuses_a_non_finite_feature():
    control = law()
    with pytest.raises(ValueError):
        control.compute(cx=float('nan'), y_bottom=10)
