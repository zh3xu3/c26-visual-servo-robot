"""Preprocess real vendor headers and overlays instead of defining stub channel counts."""
import os
from pathlib import Path
import re
import shutil
import subprocess
import zipfile

import pytest

ROOT = Path(__file__).resolve().parent


@pytest.fixture
def firmware_headers(tmp_path):
    with zipfile.ZipFile('D:/c26_isaac/stm32_complete_project.zip') as archive:
        for name in archive.namelist():
            relative = Path(name)
            assert not relative.is_absolute() and '..' not in relative.parts
        archive.extractall(tmp_path)
    for source in (ROOT / 'overrides').rglob('*'):
        if source.is_file():
            target = tmp_path / source.relative_to(ROOT / 'overrides')
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    for name in ('y_servo.c', 'y_servo.h'):
        shutil.copy2(ROOT / name, tmp_path / 'User/Components/y_servo' / name)
    return tmp_path


@pytest.mark.parametrize('entry', ['y_global/y_global.h', 'y_servo/y_servo.h'])
def test_command_channels_and_eeprom_layout_are_include_order_independent(firmware_headers, entry):
    compiler = os.environ.get('CC', 'C:/msys64/mingw64/bin/gcc.exe')
    base = [compiler, '-E', '-x', 'c', '-DSTM32F10X_HD', '-DUSE_STDPERIPH_DRIVER']
    for directory in ('Libraries/CMSIS', 'Libraries/FWlib/inc', 'User', 'User/Components'):
        base += ['-I', str(firmware_headers / directory)]
    text = ('#include "%s"\nC26_COMMAND_CHANNELS SERVO_NUM\n' % entry).encode('ascii')
    env = dict(os.environ)
    env['PATH'] = str(Path(compiler).parent) + os.pathsep + env.get('PATH', '')
    result = subprocess.run(base + ['-'], input=text, capture_output=True, env=env)
    assert result.returncode == 0, result.stderr.decode('utf-8', errors='replace')
    expanded = result.stdout.decode('utf-8', errors='replace')
    assert re.search(r'C26_COMMAND_CHANNELS\s+6\b', expanded), \
        'parser and six-element servo storage disagree on the accepted channel count'
    size = re.search(r'dj_bias_pwm\s*\[\s*(\d+)\s*\+\s*(\d+)\s*\]', expanded)
    assert size and sum(map(int, size.groups())) == 9, 'legacy EEPROM field capacity must stay nine'
