"""Static contract for the chassis power test page.

The page is the operator's only control surface, so its shape is part of the
safety contract: no port selector, no raw protocol, no editable speed limits, and
every hold-to-jog control must be releasable.
"""
from pathlib import Path

import pytest

PAGE = Path(__file__).resolve().parents[2] / 'designs' / 'c26-chassis-power' / 'index.html'


def page():
    assert PAGE.is_file(), 'the chassis power page must ship with the package'
    return PAGE.read_text(encoding='utf-8')


def test_page_is_well_formed_utf8_html():
    text = page()
    assert text.lower().startswith('<!doctype html>')
    assert '<html lang="zh-CN">' in text
    assert '<meta charset="utf-8">' in text
    assert text.count('<script>') == 1 and text.count('</script>') == 1
    assert '\ufffd' not in text, 'no replacement characters: the page must be clean UTF-8'


def test_all_six_directions_and_stop_controls_exist():
    text = page()
    for control in ('forward', 'backward', 'left', 'right',
                    'turn_left', 'turn_right', 'stop', 'stop_button', 'unlock'):
        assert f'id="{control}"' in text, f'missing #{control}'


def test_no_serial_selector_or_mode_switch_is_exposed():
    text = page().lower()
    assert '<select' not in text, 'the page must not offer a port or mode selector'
    assert '/dev/serial' not in text, 'no device path may be typed into the page'


def test_no_raw_protocol_is_reachable_from_the_page():
    text = page()
    for frame in ('$Car:', '$C26ARM', '$DST!', '$C26STATUS'):
        assert frame not in text, f'raw protocol {frame} must not appear in the page'


def test_speed_limits_are_displayed_not_editable():
    text = page()
    # Limits come from the backend snapshot; there is no numeric input for them.
    assert 'type="number"' not in text
    assert 'linear_limit' in text and 'yaw_limit' in text


def test_measured_wheel_speed_is_presented_as_unknown():
    text = page()
    assert '实测轮速' in text
    assert '未知' in text


def test_tethered_and_power_cutoff_confirmations_are_required_inputs():
    text = page()
    assert 'id="tethered"' in text
    assert 'id="powercut"' in text
    assert "e('power_cutoff')" not in text, 'stale element ID must not be queried'
    assert 'power_cutoff_confirmed' in text
    assert 'id="feedback"' in text
    assert '物理断电' in text
    assert '离地' in text


def test_release_paths_are_wired():
    """Pointer up/leave/cancel, blur, visibilitychange and pagehide must all stop."""
    text = page()
    for event in ('pointerup', 'pointerleave', 'pointercancel',
                  'blur', 'visibilitychange', 'pagehide'):
        assert event in text, f'{event} handler missing'
    assert 'KEY_DIRS' in text and "ev.code==='Space'" in text


def test_page_shows_that_direction_must_be_confirmed_visually():
    text = page()
    assert '逐轮' in text
    assert '现场验收表' in text


def test_no_arm_or_vision_controls_are_imported_into_this_page():
    text = page()
    for forbidden in ('机械臂', '夹爪', '视觉导航'):
        # These may appear only as explicit exclusions in the footer.
        if forbidden in text:
            assert '不接' in text or '不做' in text
