"""Dual-mode coordinator tests: SEARCH spin, brake-before-switch, warmup discard, grasp handoff."""
import importlib
import json
from pathlib import Path

import pytest


def api():
    return importlib.import_module('visual_servo_nav.dual_mode')


def _servo_config(tmp_path, calibrated=True):
    from visual_servo_nav.config import load_config
    payload = json.loads((Path(__file__).resolve().parents[2] / 'visual_servo_config.json')
                         .read_text(encoding='utf-8'))
    payload['calibrated'] = calibrated
    p = tmp_path / 'servo.json'
    p.write_text(json.dumps(payload), encoding='utf-8')
    return load_config(p)


class FakeLink:
    def __init__(self, armed=True):
        self.armed = armed
        self.twists = []
        self.stops = 0
        self.servo_calls = []

    def submit_twist(self, vx, vy, omega):
        self.twists.append((vx, vy, omega))
        return True

    def stop(self):
        self.stops += 1
        self.armed = False
        return True

    def send_servos(self, targets, time_ms):
        self.servo_calls.append((dict(targets), time_ms))
        return True


def _det(cx, y_bottom, color='red'):
    w, h = 24.0, 24.0
    return {'color': color, 'box_xywh': [cx - w / 2.0, y_bottom - h, w, h]}


def _frame(now, boxes, *, mode='H', age=0.0, color='red'):
    return {
        'captured_at': now,
        'age_s': age,
        'mode': mode,
        'detections': {'accepted': [_det(cx, yb, color) for cx, yb in boxes], 'rejected': []},
    }


def test_dual_mode_config_rejects_unsafe_search_omega():
    with pytest.raises(ValueError):
        api().DualModeConfig(search_omega=0.5)
    with pytest.raises(ValueError):
        api().DualModeConfig(y_switch_thresh=210.0)


def test_search_spin_rotates_slowly_and_latches_on_search_timeout(tmp_path):
    cfg = _servo_config(tmp_path)
    link = FakeLink()
    dm_cfg = api().DualModeConfig(enable_search_spin=True, search_omega=0.18, search_timeout_s=2.0)
    coord = api().DualModeCoordinator(cfg, dm_cfg, link, motion_enabled=True, switch_mode=lambda m: True)

    r1 = coord.update(_frame(0.0, [], mode='H'))
    assert r1['phase'] == 'SEARCH_HIGH_RES'
    assert r1['state'] == 'SEARCH_SPIN'
    assert r1['vx'] == 0.0 and r1['vy'] == 0.0
    assert r1['omega'] == pytest.approx(0.18)

    r2 = coord.update(_frame(2.1, [], mode='H'))
    assert r2['state'] == 'FAULT_STOP'
    assert r2['reason'] == 'search_timeout'
    assert r2['latched'] is True
    assert link.stops == 1


def test_search_requires_consecutive_confirm_frames_before_driving_toward_target(tmp_path):
    cfg = _servo_config(tmp_path)
    link = FakeLink()
    dm_cfg = api().DualModeConfig(enable_search_spin=False, search_confirm_frames=2)
    coord = api().DualModeCoordinator(cfg, dm_cfg, link, motion_enabled=True, switch_mode=lambda m: True)

    # Single-frame flash -> must NOT move yet
    r1 = coord.update(_frame(0.0, [(200, 80)], mode='H'))
    assert r1['state'] == 'SEARCH_CONFIRM'
    assert (r1['vx'], r1['vy'], r1['omega']) == (0.0, 0.0, 0.0)
    # Second consecutive frame -> locked and approaches
    r2 = coord.update(_frame(0.2, [(200, 82)], mode='H'))
    assert r2['state'] == 'APPROACH'
    assert r2['vx'] > 0.0


def test_brake_switch_stops_chassis_switches_mode_discards_warmup_then_arrives(tmp_path):
    cfg = _servo_config(tmp_path)
    link = FakeLink()
    switched = []
    dm_cfg = api().DualModeConfig(
        search_confirm_frames=1,
        y_switch_thresh=140.0,
        brake_settle_s=0.3,
        warmup_discard_frames=2,
    )
    coord = api().DualModeCoordinator(
        cfg, dm_cfg, link, motion_enabled=True,
        switch_mode=lambda m: (switched.append(m), True)[1],
    )

    # 1) Far target in H mode -> APPROACH
    r0 = coord.update(_frame(0.0, [(160, 100)], mode='H'))
    assert r0['phase'] == 'SEARCH_HIGH_RES'
    assert r0['vx'] > 0.0

    # 2) Reaches relay threshold -> BRAKE_SWITCH, immediate zero speed, NOT switched yet
    r1 = coord.update(_frame(0.2, [(160, 145)], mode='H'))
    assert r1['phase'] == 'BRAKE_SWITCH'
    assert (r1['vx'], r1['vy'], r1['omega']) == (0.0, 0.0, 0.0)
    assert switched == []

    # 3) After brake_settle_s -> triggers mode switch 'L', still zero speed
    r2 = coord.update(_frame(0.55, [(160, 145)], mode='H'))
    assert r2['phase'] == 'BRAKE_SWITCH'
    assert switched == ['L']
    assert (r2['vx'], r2['vy'], r2['omega']) == (0.0, 0.0, 0.0)

    # 4) First 2 'L' frames are discarded as AE/AWB warmup (even if empty!)
    w1 = coord.update(_frame(0.7, [], mode='L'))
    w2 = coord.update(_frame(0.8, [], mode='L'))
    assert w1['phase'] == 'BRAKE_SWITCH' and w1['reason'] == 'warmup_discard'
    assert w2['phase'] == 'BRAKE_SWITCH' and w2['reason'] == 'warmup_discard'
    assert link.stops == 0

    # 5) Next 'L' frames enter GRASP_HIGH_FPS and arrive after 5 confirmed frames
    out = None
    for i in range(cfg.arrived_confirm_frames):
        out = coord.update(_frame(0.9 + i * 0.1, [(cfg.cx_target, cfg.y_bottom_target)], mode='L'))
    assert out['phase'] == 'GRASP_HIGH_FPS'
    assert out['state'] == 'ARRIVED'
    assert out['latched'] is True
    assert link.stops == 1


def test_failed_mode_switch_latches_fault_stop(tmp_path):
    cfg = _servo_config(tmp_path)
    link = FakeLink()
    dm_cfg = api().DualModeConfig(search_confirm_frames=1, y_switch_thresh=140.0, brake_settle_s=0.1)

    def broken_switch(_mode):
        raise ValueError('serial disconnected')

    coord = api().DualModeCoordinator(cfg, dm_cfg, link, motion_enabled=True, switch_mode=broken_switch)
    coord.update(_frame(0.0, [(160, 145)], mode='H'))
    fault = coord.update(_frame(0.2, [(160, 145)], mode='H'))
    assert fault['state'] == 'FAULT_STOP'
    assert fault['reason'] == 'mode_switch_failed'
    assert fault['latched'] is True
    assert link.stops == 1


def test_command_arm_cruise_pose_requires_motion_enabled_and_armed(tmp_path):
    cfg = _servo_config(tmp_path)
    link = FakeLink(armed=True)
    # Dry-run never sends servos
    assert api().command_arm_cruise_pose(link, cfg, motion_enabled=False) is False
    assert link.servo_calls == []
    # Armed sends all 6 channels from arm_cruise_pwm
    assert api().command_arm_cruise_pose(link, cfg, motion_enabled=True, duration_ms=800) is True
    assert link.servo_calls == [(cfg.arm_cruise_pwm, 800)]


def test_dual_mode_cli_defaults_to_dry_run_and_refuses_uncalibrated_armed(tmp_path):
    cli = importlib.import_module('visual_servo_nav.dual_mode_cli')
    args = cli.build_parser().parse_args([
        '--search-runtime', 's.json', '--grasp-runtime', 'g.json',
    ])
    assert args.dry_run is True
    assert args.enable_search_spin is False

    cfg = _servo_config(tmp_path, calibrated=False)
    armed_args = cli.build_parser().parse_args([
        '--search-runtime', 's.json', '--grasp-runtime', 'g.json',
        '--armed', '--port', '/dev/serial/by-id/usb-stm32',
    ])
    with pytest.raises(SystemExit):
        cli._guard_arming(armed_args, cfg)
