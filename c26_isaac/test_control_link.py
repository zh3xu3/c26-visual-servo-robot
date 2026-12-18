"""Transport tests use memory wires only; no serial or ROS imports."""
import importlib
import ast
from pathlib import Path

import pytest


def api():
    assert Path(__file__).with_name('control_link.py').exists(), 'missing shared safe transport'
    return importlib.import_module('c26_isaac.control_link')


class Wire:
    def __init__(self):
        self.frames = []
        self.rx = b''
        self.fail = False

    @property
    def in_waiting(self):
        return len(self.rx)

    def read(self, n):
        data, self.rx = self.rx[:n], self.rx[n:]
        return data

    def reset_input_buffer(self):
        self.rx = b''

    def write(self, data):
        if self.fail:
            raise OSError('disconnected')
        self.frames.append(data)
        return len(data)

    def close(self):
        self.closed = True


def make(**kwargs):
    now, wire = [0.0], Wire()
    link = api().MotionLink(wire, clock=lambda: now[0], **kwargs)
    return link, wire, now


def arm(link, wire):
    assert link.request_arm()
    assert not link.armed
    wire.rx = b'@C26:ARMED:1!'
    link.tick()
    assert link.armed


def test_signed_metric_encoding_and_geometry():
    m = api()
    assert m.encode_wheels([0]*4) == b'$Car:0.000000,0.000000,0.000000,0.000000!'
    assert m.wheel_speeds(.1, 0, 0, .225, .205, .3) == pytest.approx([.1]*4)
    assert m.wheel_speeds(-.1, 0, 0, .225, .205, .3) == pytest.approx([-.1]*4)
    assert m.wheel_speeds(0, 0, 1, .225, .205, .3) == pytest.approx([-.215,.215,-.215,.215])
    for values in ([float('nan')]*4, [float('inf')]*4, [1.6]*4):
        with pytest.raises(ValueError):
            m.encode_wheels(values)


def test_fresh_identical_commands_refresh_and_expiry_latches():
    link,w,t = make(wheel_base=.225, track_width=.205, max_speed=.3)
    arm(link,w)
    for i in range(1,11):
        t[0] = i*.05
        assert link.submit_twist(.1,0,0)
        link.tick()
    assert sum(f == b'$Car:0.100000,0.100000,0.100000,0.100000!' for f in w.frames) == 10
    t[0] += .301
    link.tick()
    assert w.frames[-1] == b'$DST!'
    assert not link.submit_twist(.1,0,0)
    assert not link.armed
    n=len(w.frames); link.tick(); assert len(w.frames)==n


def test_start_reconnect_close_and_unsolicited_ack_never_arm_or_home():
    link,w,t = make()
    assert not w.frames
    w.rx=b'@C26:ARMED:1!'; link.tick(); assert not link.armed
    arm(link,w)
    w.fail=True; t[0]=.1; link.tick(); assert not link.armed
    replacement=Wire(); link.replace_wire(replacement)
    replacement.rx=b'@C26:ARMED:1!';link.tick(); assert not link.armed
    assert not link.submit_twist(.1,0,0)
    link.close()
    assert replacement.frames == [b'$DST!']
    assert all(b'DJR' not in f and b'P1500' not in f for f in w.frames+replacement.frames)


def test_arm_timeout_short_write_and_missing_geometry_fail_closed():
    link,w,t=make();link.request_arm();t[0]=.301;link.tick();assert not link.armed
    arm(link,w)
    with pytest.raises(ValueError):link.submit_twist(.1,0,0)
    assert not link.armed
    link,w,t=make();w.write=lambda data: 1
    assert not link.request_arm();assert not link.armed


def test_servo_requires_installation_channels_and_limits_and_records_target_only():
    link,w,t=make();arm(link,w)
    with pytest.raises(ValueError):link.send_servos({0:1600},100)
    config={'installation_id':'bench-draft','channels':{0:[1200,1800],5:[1000,1700]}}
    link,w,t=make(servo_config=config);arm(link,w)
    assert link.send_servos({0:1600,5:1100},100)
    assert w.frames[-1]==b'{#000P1600T0100!#005P1100T0100!}'
    assert link.feedback()['measured_positions'] is None
    assert link.feedback()['command_targets']=={0:1600,5:1100}
    for values in ({0:1900},{6:1500},{255:1500}):
        with pytest.raises(ValueError):link.send_servos(values,100)
    assert not link.armed


def test_legacy_entries_have_no_implicit_home_or_auto_port_fallback():
    root=Path(__file__).parent
    for rel in ('cmd_vel_car_bridge.py','scripts/c26_full_pipeline.py',
                'desktop/c26_nav_control_server.py','desktop/web_control.py'):
        text=(root/rel).read_text(encoding='utf-8')
        assert '$DJR!' not in text, rel
    text=(root/'desktop/web_control.py').read_text(encoding='utf-8')
    assert 'arm.send_all([PWM_CENTER]' not in text
    assert '_find_ch340' not in text


def entry_class(relative, name, **namespace):
    path=Path(__file__).parent/relative
    tree=ast.parse(path.read_text(encoding='utf-8'))
    node=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==name)
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),namespace)
    return namespace[name]


def test_both_chassis_entry_paths_use_shared_metric_link():
    from types import SimpleNamespace
    link,w,t=make(wheel_base=.225,track_width=.205,max_speed=.3)
    bridge=entry_class('cmd_vel_car_bridge.py','CmdVelCarBridge',Node=object)
    obj=object.__new__(bridge);obj.link=link
    direct=entry_class('scripts/c26_full_pipeline.py','CmdVelSerial')(link=link)
    assert not direct.send(.1,0,0)
    arm(link,w)
    for i in range(1,5):
        t[0]=i*.05
        if i%2:
            obj._cb(SimpleNamespace(linear=SimpleNamespace(x=.1,y=0),angular=SimpleNamespace(z=0)))
        else:
            direct.send(.1,0,0)
        link.tick()
    assert w.frames[-4:] == [b'$Car:0.100000,0.100000,0.100000,0.100000!']*4


def test_arm_entry_points_preserve_lock_and_target_feedback_boundary():
    link,w,t=make(servo_config={'installation_id':'test','channels':{0:[1400,1700]}})
    def opener(port,**kwargs):
        assert port=='verified-test-port'
        return link
    cls=entry_class('desktop/c26_nav_control_server.py','ArmController',open_link=opener)
    obj=cls('verified-test-port')
    assert not w.frames
    with pytest.raises(ValueError):obj.set_single(0,1600)
    arm(link,w);assert obj.set_single(0,1600)
    assert link.feedback()['measured_positions'] is None
    obj.close()
    assert w.frames[-1]==b'$DST!'


def test_locked_parser_accepts_only_complete_stop_frames():
    # Firmware checks are executed in stm32_flash; this guards host lifecycle only.
    link,w,t=make()
    assert not link.submit_twist(.1,0,0)
    with pytest.raises(ValueError):link.send_servos({0:1500},100)
    link.stop();assert w.frames==[b'$DST!']


def test_arm_traffic_cannot_extend_an_old_nonzero_chassis_command():
    link,w,t=make(wheel_base=.225,track_width=.205,max_speed=.3,
                  servo_config={'installation_id':'test','channels':{0:[1400,1700]}})
    arm(link,w);link.submit_twist(.1,0,0)
    for instant in (.1,.2,.31):
        t[0]=instant;link.send_servos({0:1600},100);link.tick()
    assert not link.armed
    assert w.frames[-1]==b'$DST!'


def test_legacy_server_does_not_report_failed_wire_write_as_success():
    from types import SimpleNamespace
    cls=entry_class('desktop/c26_nav_control_server.py','ControlServer')
    obj=object.__new__(cls)
    obj.arm=SimpleNamespace(set_servos=lambda *a:False,set_single=lambda *a:False)
    assert obj._process_command({'type':'arm_pwm','channel':0,'pwm':1600})['success'] is False
    assert obj._process_command({'type':'arm_preset','pwms':[1600]})['success'] is False


def test_c26_diag_parsing_and_wheel_feedback_into_post_zero_stop_gate():
    from visual_servo_nav.stopping import PostZeroStopGate
    m = api()
    raw = (b'C26DIAG build=c26-20261123-f01f02 armed=0 locked=1 timeout=0 '
           b'last=2 reason=3 age_ms=120 commits=4 '
           b'tg_mmps=0,0,0,0 rt_mmps=5,-4,3,-2 pwm=0,0,0,0!')
    parsed = m.parse_c26_diag(raw)
    assert parsed is not None
    assert parsed['build'] == 'c26-20261123-f01f02'
    assert parsed['locked'] is True and parsed['armed'] is False
    assert parsed['rt_mps'] == pytest.approx([0.005, -0.004, 0.003, -0.002])
    assert m.parse_c26_diag(b'C26DIAG tg_mmps=,,, rt_mmps=,,,') is None
    assert m.parse_c26_diag(b'GARBAGE') is None

    link, w, t = make()
    assert link.wheel_feedback() is None
    assert link.request_diag()
    assert w.frames == [b'$C26DIAG!']
    assert not link.armed

    gate = PostZeroStopGate(required_samples=3, max_speed=0.01)
    gate.arm(0.0)
    for i in range(1, 4):
        t[0] = i * 0.05
        w.rx = raw
        link.tick()
        fb = link.wheel_feedback()
        assert fb is not None and fb['seq'] == i and fb['clock'] == 'monotonic'
        assert link.feedback()['measured_positions'] is None
        confirmed = gate.update(fb, received_at=t[0] + 0.005)
        assert confirmed is (i == 3)


def test_multi_servo_frame_holds_periodic_car_quiet_window():
    config = {'installation_id': 'bench-draft',
              'channels': {0: [1200, 1800], 1: [1200, 1800],
                           2: [1200, 1800], 3: [1200, 1800], 5: [1000, 1700]}}
    link, w, t = make(servo_config=config)
    arm(link, w)
    assert link.quiet_window_s == pytest.approx(0.08)
    assert link.send_servos({0: 1600, 1: 1600, 2: 1600, 3: 1600}, 100)
    assert w.frames[-1] == (
        b'{#000P1600T0100!#001P1600T0100!#002P1600T0100!#003P1600T0100!}')
    car_before = sum(1 for f in w.frames if f.startswith(b'$Car:'))
    t[0] = 0.06
    link.tick()
    assert sum(1 for f in w.frames if f.startswith(b'$Car:')) == car_before
    t[0] = 0.08
    link.tick()
    assert sum(1 for f in w.frames if f.startswith(b'$Car:')) == car_before + 1
    assert w.frames[-1] == b'$Car:0.000000,0.000000,0.000000,0.000000!'


def test_bare_single_frame_holds_periodic_car_quiet_window():
    config = {'installation_id': 'bench-draft', 'channels': {0: [1200, 1800]}}
    link, w, t = make(servo_config=config)
    arm(link, w)
    assert link.send_servos({0: 1600}, 100, bare_single=True)
    assert w.frames[-1] == b'#000P1600T0100!'
    car_before = sum(1 for f in w.frames if f.startswith(b'$Car:'))
    t[0] = 0.05
    link.tick()
    assert sum(1 for f in w.frames if f.startswith(b'$Car:')) == car_before
    t[0] = 0.09
    link.tick()
    assert sum(1 for f in w.frames if f.startswith(b'$Car:')) == car_before + 1
    assert w.frames[-1] == b'$Car:0.000000,0.000000,0.000000,0.000000!'


def test_repeated_servo_send_extends_quiet_window_from_latest_frame():
    config = {'installation_id': 'bench-draft', 'channels': {0: [1200, 1800]}}
    link, w, t = make(servo_config=config)
    arm(link, w)
    assert link.send_servos({0: 1600}, 100)
    t[0] = 0.05
    assert link.send_servos({0: 1650}, 100)
    car_before = sum(1 for f in w.frames if f.startswith(b'$Car:'))
    t[0] = 0.10
    link.tick()
    assert sum(1 for f in w.frames if f.startswith(b'$Car:')) == car_before
    t[0] = 0.13
    link.tick()
    assert sum(1 for f in w.frames if f.startswith(b'$Car:')) == car_before + 1
    assert w.frames[-1] == b'$Car:0.000000,0.000000,0.000000,0.000000!'


def test_zero_quiet_window_sends_car_immediately():
    config = {'installation_id': 'bench-draft', 'channels': {0: [1200, 1800]}}
    link, w, t = make(servo_config=config, quiet_window_s=0.0)
    arm(link, w)
    assert link.send_servos({0: 1600}, 100)
    car_before = sum(1 for f in w.frames if f.startswith(b'$Car:'))
    t[0] = 0.05
    link.tick()
    assert sum(1 for f in w.frames if f.startswith(b'$Car:')) == car_before + 1
    assert w.frames[-1] == b'$Car:0.000000,0.000000,0.000000,0.000000!'


def test_send_servos_quiet_window_keyword_overrides_default():
    config = {'installation_id': 'bench-draft', 'channels': {0: [1200, 1800]}}
    link, w, t = make(servo_config=config)
    arm(link, w)
    assert link.send_servos({0: 1600}, 100, quiet_window_s=0.0)
    car_before = sum(1 for f in w.frames if f.startswith(b'$Car:'))
    t[0] = 0.05
    link.tick()
    assert sum(1 for f in w.frames if f.startswith(b'$Car:')) == car_before + 1


@pytest.mark.parametrize('bad', [-0.01, float('nan'), float('inf'), 'fast'])
def test_quiet_window_s_must_be_non_negative_finite(bad):
    with pytest.raises(ValueError):
        make(quiet_window_s=bad)
