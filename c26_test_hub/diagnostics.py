"""Board diagnostics: read-only inventory with every gap made explicit.

Nothing here opens a serial port or writes to a device. ``glob``/``read_text``
on ``/dev/serial/by-id`` only resolves symlink names, and the feedback section
reports "not connected" unless a real producer exists.
"""
import glob
import hashlib
import json
import os
import time
from pathlib import Path

OPENMV_PREFIX = 'usb-OpenMV_'
STM32_HINTS = ('usb-STMicroelectronics', 'usb-STM', 'usb-0483', 'usb-1a86_')
MODEL_ROOTS = ('/home/zh3/c26_deploy/models',
               '/home/zh3/c26_deploy/releases/readiness-v12-r5-20261021')
MODEL_NAMES = ('runtime.json', 'model.onnx', 's2_ff_target.onnx')


def _disk(path='/home'):
    try:
        usage = os.statvfs(path)
    except OSError:
        return {'detail': 'unavailable'}
    total = usage.f_blocks * usage.f_frsize
    free = usage.f_bavail * usage.f_frsize
    used = total - free
    return {
        'path': path,
        'total_gb': round(total / 1e9, 1),
        'used_gb': round(used / 1e9, 1),
        'free_gb': round(free / 1e9, 1),
        'used_percent': round(100.0 * used / total, 1) if total else None,
    }


def _devices():
    by_id = {}
    for link in sorted(glob.glob('/dev/serial/by-id/*')):
        by_id[os.path.basename(link)] = os.path.realpath(link)
    openmv = [name for name in by_id if name.startswith(OPENMV_PREFIX)]
    stm32 = [name for name in by_id
             if any(hint in name for hint in STM32_HINTS)]
    return {
        'openmv': {'present': bool(openmv),
                   'path': f'/dev/serial/by-id/{openmv[0]}' if openmv else None,
                   'enumerated': len(openmv)},
        'stm32': {'present': bool(stm32),
                  'path': f'/dev/serial/by-id/{stm32[0]}' if stm32 else None,
                  'enumerated': len(stm32)},
        'enumerated_total': len(by_id),
    }


def _models():
    found = []
    for root in MODEL_ROOTS:
        for name in MODEL_NAMES:
            path = Path(root) / name
            if not path.is_file():
                continue
            try:
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
            except OSError:
                digest = None
            found.append({'name': name, 'path': str(path), 'sha256': digest,
                          'bytes': path.stat().st_size})
    return found


def _host():
    host = {'machine': os.uname().machine if hasattr(os, 'uname') else 'unknown'}
    try:
        host['python'] = __import__('platform').python_version()
    except Exception:                                      # noqa: BLE001
        host['python'] = None
    try:
        host['temperature_c'] = round(
            int(Path('/sys/class/thermal/thermal_zone0/temp').read_text().strip()) / 1000.0, 2)
    except (OSError, ValueError):
        host['temperature_c'] = None
    try:
        load = os.getloadavg()
        host['load_1m'], host['load_5m'], host['load_15m'] = (round(v, 2) for v in load)
    except (OSError, AttributeError):
        host['load_1m'] = host['load_5m'] = host['load_15m'] = None
    return host


def _feedback():
    """No wheel-speed or obstacle producer exists in this round's scope."""
    return {
        'wheel_speed': {'connected': False,
                        'detail': '本协议无轮速遥测；假串口测点不产生真实轮速'},
        'obstacle': {'connected': False,
                     'detail': '无 LiDAR / ToF 接入；未订阅障碍反馈'},
    }


def collect():
    return {'disk': _disk(), 'devices': _devices(), 'feedback': _feedback(),
            'models': _models(), 'host': _host()}


class Diagnostics:
    def __init__(self, collector=collect):
        self._collector = collector

    def report(self):
        raw = self._collector()
        missing = []
        devices = raw.get('devices') or {}
        if not (devices.get('stm32') or {}).get('present'):
            missing.append('stm32')
        if not (devices.get('openmv') or {}).get('present'):
            missing.append('openmv')
        feedback = raw.get('feedback') or {}
        if not (feedback.get('wheel_speed') or {}).get('connected'):
            missing.append('wheel_speed_feedback')
        if not (feedback.get('obstacle') or {}).get('connected'):
            missing.append('obstacle_feedback')
        models = raw.get('models') or []
        if not models:
            missing.append('models')
        disk = raw.get('disk') or {}
        if disk.get('used_percent') is not None and disk['used_percent'] >= 90:
            missing.append('disk_pressure')
        return {
            'module': 'diagnostics',
            'generated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            'disk': disk,
            'models': models,
            'devices': devices,
            'feedback': feedback,
            'host': raw.get('host') or {},
            'missing': missing,
            'motion_enabled': False,
            'hardware_io': False,
            'scope': 'read-only enumeration; no device is opened and no motion is sent',
        }
