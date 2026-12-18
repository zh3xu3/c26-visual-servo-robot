"""OpenMV firmware call compatibility (repo-only; not board-validated here).

The native probe on a real OpenMV v4.5.9 raised ``Image.compressed``
``AttributeError``: that firmware exposes ``Image.compress``, a JPEG object with
``size()`` and ``bytearray()``, and ``USB_VCP.send``. The board path is Codex's
to validate; this suite pins the exact call shapes so the copied file cannot
silently regress to the old API.

Legacy default stays ``b'L'`` for the deployed dual-mode behaviour; the Pi
persistent script selects fixed VGA (``b'F'``) explicitly.
"""
import importlib
import sys
import types
from pathlib import Path

import pytest

MODULE = 'visual_servo_nav.openmv_dual_mode_firmware'


class FakeLED:
    def on(self):
        pass

    def off(self):
        pass


def _install_fake_board(monkeypatch):
    sensor = types.ModuleType('sensor')
    sensor.VGA, sensor.QVGA, sensor.RGB565 = 'VGA', 'QVGA', 'RGB565'
    sensor.reset = lambda: None
    sensor.set_pixformat = lambda *_a, **_k: None
    sensor.set_framesize = lambda *_a, **_k: None
    sensor.snapshot = lambda: None
    sensor.skip_frames = lambda **_k: None

    pyb = types.ModuleType('pyb')
    pyb.LED = lambda _n: FakeLED()
    pyb.USB_VCP = type('USB_VCP', (), {'send': lambda self, _b: len(_b),
                                       'write': lambda self, _b: len(_b),
                                       'any': lambda self: False,
                                       'read': lambda self, _n: b''})
    monkeypatch.setitem(sys.modules, 'sensor', sensor)
    monkeypatch.setitem(sys.modules, 'pyb', pyb)
    monkeypatch.delitem(sys.modules, MODULE, raising=False)
    return importlib.import_module(MODULE)


class JpegV459:
    """Object shape returned by OpenMV 4.5.9 ``Image.compress``."""

    def __init__(self, data):
        self._data = data

    def size(self):
        return len(self._data)

    def bytearray(self):
        return bytearray(self._data)


class JpegLegacy:
    """Older ``Image.compressed`` returned a bytes-like object."""

    def __init__(self, data):
        self._data = bytes(data)

    def __bytes__(self):
        return self._data

    def __len__(self):
        return len(self._data)


class ImageV459:
    def __init__(self, data=b'\xff\xd8payload\xff\xd9'):
        self.data = data
        self.quality = None

    def compress(self, *, quality):
        self.quality = quality
        return JpegV459(self.data)


class ImageLegacy:
    def __init__(self, data=b'\xff\xd8legacy\xff\xd9'):
        self.data = data
        self.quality = None

    def compressed(self, *, quality):
        self.quality = quality
        return JpegLegacy(self.data)


def test_v459_compress_size_and_bytearray_are_used(monkeypatch):
    fw = _install_fake_board(monkeypatch)
    img = ImageV459()
    jpeg = fw.encode_jpeg(img, 80)
    assert img.quality == 80
    assert fw.jpeg_size(jpeg) == len(img.data)
    assert bytes(fw.jpeg_payload(jpeg)) == img.data


def test_legacy_compressed_object_still_works(monkeypatch):
    fw = _install_fake_board(monkeypatch)
    img = ImageLegacy()
    jpeg = fw.encode_jpeg(img, 75)
    assert img.quality == 75
    assert fw.jpeg_size(jpeg) == len(img.data)
    assert bytes(fw.jpeg_payload(jpeg)) == img.data


def test_firmware_sends_header_then_payload_via_usb_send():
    src = (Path(__file__).resolve().parents[1] /
           'openmv_dual_mode_firmware.py').read_text(encoding='utf-8')
    assert 'usb.send(header)' in src
    assert 'usb.send(jpeg_payload(jpeg))' in src
    assert 'usb.write(' not in src, 'USB_VCP.send is the validated v4.5.9 call'
    assert 'jpeg = encode_jpeg(img, params[' in src, 'main loop must use the helper'
    assert 'jpeg_size(jpeg)' in src


def test_default_mode_stays_legacy_l_and_fixed_vga_is_opt_in():
    src = (Path(__file__).resolve().parents[1] /
           'openmv_dual_mode_firmware.py').read_text(encoding='utf-8')
    assert "current_mode = b'L'" in src, 'deployed legacy default must not change'
    assert 'FIXED_VGA = b' in src and "b'F'" in src
    assert 'packet_mode(current_mode)' in src
