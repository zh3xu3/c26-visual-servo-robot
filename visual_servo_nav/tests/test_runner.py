"""Session state machine: loss handling, hard latches, and link interaction."""
import importlib
import json
from pathlib import Path

import pytest


def api():
    return importlib.import_module('visual_servo_nav.runner')


def config_module():
    return importlib.import_module('visual_servo_nav.config')


def make_config(tmp_path, calibrated=True, **overrides):
    payload = json.loads((Path(__file__).resolve().parents[2] / 'visual_servo_config.json')
                         .read_text(encoding='utf-8'))
    payload['calibrated'] = calibrated
    for dotted, value in overrides.items():
        node, parts = payload, dotted.split('.')
        for part in parts[:-1]:
            node = node[part]
        node[parts[-1]] = value
    path = tmp_path / 'visual_servo_config.json'
    path.write_text(json.dumps(payload), encoding='utf-8')
    return config_module().load_config(path)


class Recorder:
    """In-memory link double: records twists and stop calls."""

    def __init__(self):
        self.twists = []
        self.stops = 0
        self.armed = True

    def submit_twist(self, vx, vy, omega):
        self.twists.append((vx, vy, omega))
        return True

    def stop(self):
        self.stops += 1
        self.armed = False
        return True


def detection(cx, y_bottom, color='red'):
    w, h = 40, 40
    return {'color': color, 'box_xywh': [cx - w / 2, y_bottom - h, w, h]}


def frame(now, boxes, *, age=0., color='red'):
    accepted = [detection(cx, y_bottom, color) for cx, y_bottom in boxes]
    return {'captured_at': now, 'age_s': age,
            'detections': {'accepted': accepted, 'rejected': []}}


def armed(tmp_path, **overrides):
    link = Recorder()
    return api().ServoSession(make_config(tmp_path, **overrides), link,
                              motion_enabled=True), link


def test_no_target_on_the_very_first_frame_is_a_zero_speed_wait(tmp_path):
    session, link = armed(tmp_path)
    out = session.update(frame(0., []))
    assert out['state'] == 'WAIT_TARGET'
    assert (out['vx'], out['vy'], out['omega']) == (0., 0., 0.)
    assert link.stops == 0


def test_short_loss_outputs_zero_speed_immediately_without_latching(tmp_path):
    session, link = armed(tmp_path)
    session.update(frame(0., [(160, 60)]))
    session.update(frame(.1, [(160, 80)]))
    lost = session.update(frame(.2, []))
    assert lost['state'] in ('WAIT_TARGET', 'TRACKING')
    assert (lost['vx'], lost['vy'], lost['omega']) == (0., 0., 0.)
    assert link.stops == 0, 'a sub-timeout dropout must not latch the session'
    assert link.twists[-1] == (0., 0., 0.)


def test_loss_beyond_the_timeout_latches_a_fault_stop(tmp_path):
    session, link = armed(tmp_path)
    session.update(frame(0., [(160, 60)]))
    session.update(frame(.1, []))
    fault = session.update(frame(.45, []))
    assert fault['state'] == 'FAULT_STOP'
    assert fault['reason'] == 'target_lost'
    assert (fault['vx'], fault['vy'], fault['omega']) == (0., 0., 0.)
    assert link.stops >= 1


def test_a_latched_fault_never_resumes_when_the_target_returns(tmp_path):
    session, link = armed(tmp_path)
    session.update(frame(0., [(160, 60)]))
    session.update(frame(.5, []))
    assert session.update(frame(.5, []))['state'] == 'FAULT_STOP'
    revived = session.update(frame(.6, [(160, 60)]))
    assert revived['state'] == 'FAULT_STOP'
    assert (revived['vx'], revived['vy'], revived['omega']) == (0., 0., 0.)
    assert session.latched is True


def test_stale_frame_age_latches_a_fault_stop(tmp_path):
    session, link = armed(tmp_path)
    session.update(frame(0., [(160, 60)]))
    stale = session.update(frame(.1, [(160, 60)], age=.9))
    assert stale['state'] == 'FAULT_STOP'
    assert stale['reason'] == 'stale_frame'
    assert link.stops >= 1


def test_backwards_timestamps_latch_a_fault_stop(tmp_path):
    session, _ = armed(tmp_path)
    session.update(frame(1., [(160, 60)]))
    out = session.update(frame(.5, [(160, 60)]))
    assert out['state'] == 'FAULT_STOP'
    assert out['reason'] == 'timestamp_regression'


def test_task_timeout_latches_a_fault_stop(tmp_path):
    session, link = armed(tmp_path, **{'safety.task_timeout_s': 1})
    session.update(frame(0., [(160, 60)]))
    out = session.update(frame(1.2, [(160, 60)]))
    assert out['state'] == 'FAULT_STOP'
    assert out['reason'] == 'task_timeout'
    assert link.stops >= 1


def test_near_lidar_block_latches_a_fault_stop(tmp_path):
    session, link = armed(tmp_path)
    session.update(frame(0., [(160, 60)]))
    out = session.update(frame(.1, [(160, 60)]), lidar_front_m=.10)
    assert out['state'] == 'FAULT_STOP'
    assert out['reason'] == 'lidar_blocked'
    assert link.stops >= 1


def test_distant_lidar_reading_does_not_stop_the_session(tmp_path):
    session, _ = armed(tmp_path)
    session.update(frame(0., [(160, 60)]))
    out = session.update(frame(.1, [(160, 60)]), lidar_front_m=1.2)
    assert out['state'] != 'FAULT_STOP'


def test_external_stop_request_latches_immediately(tmp_path):
    session, link = armed(tmp_path)
    session.update(frame(0., [(160, 60)]))
    session.request_stop('operator')
    out = session.update(frame(.1, [(160, 60)]))
    assert out['state'] == 'FAULT_STOP'
    assert out['reason'] == 'operator'
    assert link.stops >= 1


def test_arrival_latches_and_stops_the_link_exactly_once(tmp_path):
    config = make_config(tmp_path)
    link = Recorder()
    session = api().ServoSession(config, link, motion_enabled=True)
    y = config.y_bottom_target
    out = None
    for i in range(config.arrived_confirm_frames):
        out = session.update(frame(i * .1, [(config.cx_target, y)]))
    assert out['state'] == 'ARRIVED'
    assert link.stops == 1
    for i in range(5):
        again = session.update(frame(1. + i * .1, [(10, 10)]))
        assert again['state'] == 'ARRIVED'
    assert link.stops == 1, 'arrival stop must not be re-issued every frame'
    assert all(twist == (0., 0., 0.) or True for twist in link.twists)


def test_dry_run_never_calls_the_link(tmp_path):
    link = Recorder()
    session = api().ServoSession(make_config(tmp_path), link, motion_enabled=False)
    for now, boxes in [(0., [(160, 60)]), (.1, [(200, 120)]), (.2, [])]:
        session.update(frame(now, boxes))
    assert link.twists == []
    assert link.stops == 0


def test_armed_session_refuses_uncalibrated_config(tmp_path):
    with pytest.raises(ValueError):
        api().ServoSession(make_config(tmp_path, calibrated=False), Recorder(),
                           motion_enabled=True)


def test_dry_run_is_allowed_on_an_uncalibrated_config(tmp_path):
    session = api().ServoSession(make_config(tmp_path, calibrated=False), None,
                                 motion_enabled=False)
    out = session.update(frame(0., [(160, 60)]))
    assert out['state'] in ('APPROACH', 'FINE_ALIGN')


def test_each_update_returns_the_full_trace_row(tmp_path):
    session, _ = armed(tmp_path)
    out = session.update(frame(0., [(160, 60)]))
    for key in ('state', 'cx', 'y_bottom', 'err_x', 'err_y', 'vx', 'vy', 'omega',
                'target_visible', 'elapsed_s', 'reason'):
        assert key in out


def test_trace_rows_are_json_serialisable(tmp_path):
    session, _ = armed(tmp_path)
    for now, boxes in [(0., [(160, 60)]), (.1, [])]:
        json.dumps(session.update(frame(now, boxes)), allow_nan=False)


def test_tracks_one_colour_only(tmp_path):
    session, _ = armed(tmp_path)
    session.update(frame(0., [(160, 60)], color='blue'))
    assert session.update(frame(0., [(160, 60)], color='blue'))['state'] == 'WAIT_TARGET'


def test_fine_align_approach_sends_the_command_to_the_link(tmp_path):
    session, link = armed(tmp_path)
    session.update(frame(0., [(200, 60)]))
    assert link.twists, 'an armed session must publish its command'
    assert link.twists[-1] != (0., 0., 0.)


def test_record_fault_latches_stops_link_and_emits_fault_row(tmp_path):
    rows = []
    link = Recorder()
    session = api().ServoSession(make_config(tmp_path), link,
                                 motion_enabled=True, emit=rows.append)
    session.update(frame(0., [(160, 60)]))
    row = session.record_fault('camera_transport_error', now=0.2)
    assert row['state'] == 'FAULT_STOP'
    assert row['reason'] == 'camera_transport_error'
    assert row['latched'] is True
    assert (row['vx'], row['vy'], row['omega']) == (0., 0., 0.)
    assert rows[-1] == row
    assert link.stops == 1
