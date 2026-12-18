import importlib
import io
from PIL import Image
import pytest


def api():
    return importlib.import_module('visual_alignment.manual_capture_server')


def profile():
    return {'verified_by': 'operator', 'channels': [0, 1, 2, 3, 4], 'gripper': 5,
            'limits_us': [[1400, 1600]] * 5, 'initial_us': [1500] * 5}


def test_default_has_no_motion_or_assumed_joint_positions():
    controller = api().ManualController()
    assert controller.snapshot()['motion_enabled'] is False
    assert controller.snapshot()['commands_us'] is None
    with pytest.raises(ValueError):
        controller.move(0, 1505, 0)


def test_one_joint_only_bounded_command_and_stop():
    writes = []
    controller = api().ManualController(profile(), writes.append)
    controller.move(2, 1505, .01)
    assert writes == [b'#002P1505T0300!']
    assert controller.snapshot()['commands_us'] == [1500, 1500, 1505, 1500, 1500]
    controller.stop()
    assert writes[-1] == b'$DST!'
    with pytest.raises(ValueError):
        controller.move(2, 1510, .01)


@pytest.mark.parametrize('channel,pwm,age', [(5, 1505, .01), (0, 1700, .01),
    (0, 1550, .01), (0, 1505, 2), (True, 1505, .01)])
def test_invalid_move_sends_nothing(channel, pwm, age):
    writes = []
    controller = api().ManualController(profile(), writes.append)
    with pytest.raises(ValueError):
        controller.move(channel, pwm, age)
    assert writes == []


def test_recording_has_image_and_command_origin_without_encoder_claim(tmp_path):
    buffer = io.BytesIO()
    Image.new('RGB', (320, 240), 'blue').save(buffer, format='JPEG')
    controller = api().ManualController()
    saved = api().save_sample(tmp_path, buffer.getvalue(), controller.snapshot(), .02, 'blue-aligned')
    assert (tmp_path / saved['image']).is_file()
    assert saved['measured_joint_angles'] is None
    assert saved['commands_us'] is None
    assert saved['rotation_degrees'] == 180
    with pytest.raises(ValueError):
        api().save_sample(tmp_path, buffer.getvalue(), controller.snapshot(), 2, 'stale')


def test_serial_write_failure_disables_motion_and_discards_command_estimate():
    def failed(command):
        raise IOError('write failed')
    controller = api().ManualController(profile(), failed)
    with pytest.raises(IOError):
        controller.move(0, 1505, .01)
    assert controller.snapshot()['motion_enabled'] is False
    assert controller.snapshot()['commands_us'] is None
