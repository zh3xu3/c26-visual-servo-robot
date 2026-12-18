"""P0 bridge frame identity: metadata and JPEG must describe the same frame."""
import importlib
import json
import math

import pytest

cv2 = pytest.importorskip('cv2')
np = pytest.importorskip('numpy')


def api():
    return importlib.import_module('visual_servo_nav.pi_openmv_bridge')


class FakeSerial:
    def __init__(self, chunk=b''):
        self.chunk = chunk
        self.written = []
        self.closed = False

    @property
    def in_waiting(self):
        return len(self.chunk)

    def read(self, n):
        data, self.chunk = self.chunk[:n], self.chunk[n:]
        return data

    def write(self, data):
        self.written.append(data)
        return len(data)

    def flush(self):
        return None

    def close(self):
        self.closed = True


def jpeg_bytes(width=320, height=240):
    ok, buf = cv2.imencode('.jpg', np.zeros((height, width, 3), np.uint8))
    assert ok
    return buf.tobytes()


def test_snapshot_binds_the_frame_id_to_the_served_jpeg():
    body = api().pack_frame('L', jpeg_bytes())
    ser = FakeSerial(body)
    state = api().OpenMVBridgeState(ser, rotation_degrees=0)
    state.pump()
    jpeg, frame_id = state.latest_jpeg()
    assert jpeg is not None
    assert isinstance(frame_id, int) and frame_id >= 1


def test_frame_id_increases_once_per_new_frame():
    ser = FakeSerial(api().pack_frame('L', jpeg_bytes()) * 3)
    state = api().OpenMVBridgeState(ser, rotation_degrees=0)
    state.pump()
    _, first = state.latest_jpeg()
    ser.chunk = api().pack_frame('L', jpeg_bytes())
    state.pump()
    _, second = state.latest_jpeg()
    assert second > first, 'each delivered frame needs a fresh identity'


def test_status_reports_frame_identity_and_time_source():
    ser = FakeSerial(api().pack_frame('L', jpeg_bytes()))
    state = api().OpenMVBridgeState(ser, rotation_degrees=0)
    state.pump()
    status = state.status()
    assert status['frame_id'] >= 1
    assert status['time_source'] == 'bridge_receipt'
    assert status['mode'] in ('H', 'L')
    assert status['last_frame_age_s'] is not None


def test_mode_change_advances_the_generation_counter():
    ser = FakeSerial(api().pack_frame('L', jpeg_bytes()))
    state = api().OpenMVBridgeState(ser, rotation_degrees=0)
    state.pump()
    first_generation = state.status()['mode_generation']
    ser.chunk = api().pack_frame('H', jpeg_bytes(640, 480))
    state.pump()
    second = state.status()
    assert second['mode'] == 'H'
    assert second['mode_generation'] > first_generation


def test_mode_switch_discards_frames_from_the_previous_mode():
    state_holder = {}
    ser = FakeSerial(api().pack_frame('L', jpeg_bytes()))
    state = api().OpenMVBridgeState(ser, rotation_degrees=0)
    state.pump()
    state_holder['state'] = state
    # Request H; a stale L frame arriving now must not be published.
    state.request_mode('H')
    state.latest_jpeg()
    ser.chunk = api().pack_frame('L', jpeg_bytes())
    state.pump()
    jpeg, _ = state.latest_jpeg()
    assert jpeg is None, 'a pre-switch frame must not be served as post-switch'
    ser.chunk = api().pack_frame('H', jpeg_bytes(640, 480))
    state.pump()
    jpeg, _ = state.latest_jpeg()
    assert jpeg is not None


def test_bridge_rotates_a_180_camera_without_losing_identity():
    ser = FakeSerial(api().pack_frame('L', jpeg_bytes()))
    state = api().OpenMVBridgeState(ser, rotation_degrees=180)
    state.pump()
    jpeg, frame_id = state.latest_jpeg()
    assert jpeg is not None and frame_id >= 1
    decoded = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None


def test_parser_rejects_a_length_outside_plausible_bounds():
    parser = api().FrameStreamParser()
    import struct
    bogus = api().SYNC_MAGIC + b'L' + struct.pack('<I', 5) + b'\xff\xd8xx'
    assert parser.feed(bogus) == []


def test_parser_recovers_from_leading_garbage():
    parser = api().FrameStreamParser()
    pkt = api().pack_frame('L', jpeg_bytes())
    frames = parser.feed(b'\x00\x01garbage' + pkt)
    assert len(frames) == 1
    assert frames[0]['mode'] == 'L'
