"""Board diagnostics: read-only enumeration with explicit missing items."""
import pytest

from c26_test_hub.diagnostics import Diagnostics


def collector(**overrides):
    values = {
        'disk': {'total_gb': 117.0, 'used_gb': 13.0, 'free_gb': 100.0,
                 'used_percent': 12.0},
        'devices': {'openmv': {'present': True,
                               'path': '/dev/serial/by-id/usb-OpenMV_385932673131-if00'},
                    'stm32': {'present': False, 'path': None}},
        'feedback': {'wheel_speed': {'connected': False,
                                     'detail': '本协议无轮速遥测'},
                     'obstacle': {'connected': False,
                                  'detail': '无 LiDAR / ToF 接入'}},
        'models': [{'name': 'runtime.json', 'path': '/x/runtime.json',
                    'sha256': 'a' * 64, 'bytes': 297}],
        'host': {'machine': 'aarch64', 'python': '3.12.3',
                 'temperature_c': 46.85, 'load_1m': 0.4},
    }
    values.update(overrides)
    return values


def test_diagnostics_reports_every_required_section():
    diag = Diagnostics(collector=collector)
    report = diag.report()
    assert set(report) >= {'disk', 'models', 'devices', 'feedback', 'host',
                           'missing', 'motion_enabled', 'hardware_io',
                           'generated_utc'}
    assert report['motion_enabled'] is False
    assert report['hardware_io'] is False


def test_missing_devices_and_feedback_are_explicit():
    report = Diagnostics(collector=collector).report()
    assert 'stm32' in report['missing']
    assert 'wheel_speed_feedback' in report['missing']
    assert 'obstacle_feedback' in report['missing']
    assert report['devices']['openmv']['present'] is True


def test_device_enumeration_is_read_only():
    calls = []

    def collector_fn(**kwargs):
        calls.append(kwargs)
        return collector()

    Diagnostics(collector=collector_fn).report()
    assert calls and all(not v for v in calls[0].values())


def test_no_openmv_or_stm32_serial_port_is_opened():
    """The diagnostics must never import serial or open a device."""
    import sys

    before = set(sys.modules)
    Diagnostics(collector=collector).report()
    newly = set(sys.modules) - before
    assert 'serial' not in newly


def test_missing_models_are_reported_without_inventing_hashes():
    report = Diagnostics(collector=lambda: collector(models=[])).report()
    assert report['models'] == []
    assert 'models' in report['missing']


def test_ch340_usb_serial_is_recognized_as_stm32_device(monkeypatch):
    from c26_test_hub import diagnostics

    monkeypatch.setattr(
        diagnostics.glob, 'glob',
        lambda pattern: [
            '/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0',
            '/dev/serial/by-id/usb-OpenMV_385932673131-if00',
        ],
    )
    monkeypatch.setattr(diagnostics.os.path, 'realpath', lambda p: p)
    devices = diagnostics._devices()
    assert devices['stm32']['present'] is True
    assert 'usb-1a86_USB_Serial' in devices['stm32']['path']
    assert devices['openmv']['present'] is True
