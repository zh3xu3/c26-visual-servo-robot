"""README and integration contract for the delivered hub."""
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]


def readme():
    for name in ('README-C26-TestHub.md', 'c26_test_hub/README.md'):
        path = REPO / name
        if path.is_file():
            return path.read_text(encoding='utf-8')
    pytest.fail('a Chinese README must ship with the hub')


def test_readme_covers_install_start_ports_logs_restart_and_uninstall():
    text = readme()
    for heading in ('安装', '启动', '端口', '日志', '重启', '卸载'):
        assert heading in text, f'README is missing the {heading} section'
    for port in ('8100', '8092', '8097', '8098', '8099', '8101', '8102'):
        assert port in text
    assert 'Start-C26-TestHub.ps1' in text
    assert 'install-c26-test-hub.sh' in text


def test_readme_states_the_limits_of_this_round():
    text = readme()
    for phrase in ('假串口', '离线回放', '无动力'):
        assert phrase in text
    for phrase in ('未验证', '不构成'):
        assert phrase in text, 'the README must not overclaim hardware evidence'


def test_readme_documents_model_configuration():
    text = readme()
    assert 'runtime.json' in text
    assert 'runtime_search_640.json' in text
    assert 'model_search_640.onnx' in text


def _package_text():
    root = REPO / 'c26_test_hub'
    return '\n'.join(path.read_text(encoding='utf-8')
                     for path in sorted(root.glob('*.py')))


def test_hub_reuses_existing_modules_instead_of_forking_them():
    """Frozen detector, VGA source, camera client and jog page stay single-source.

    The detector panel takes an injected factory so it imports without
    onnxruntime; the concrete reuse lives in the service entry points. Checking
    the whole package keeps both facts honest.
    """
    text = _package_text()
    assert 'visual_alignment.onnx_detection' in text
    assert 'visual_servo_nav.sources' in text
    assert 'chassis_power_web' in text
    # No re-implementation of the frozen model decoder may appear here.
    assert 'def decode(' not in text
    assert 'def preprocess(' not in text
