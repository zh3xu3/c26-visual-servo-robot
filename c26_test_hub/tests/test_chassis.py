"""Chassis panel: reuse the deployed page and keep the fake-serial contract."""
import json
import threading
import urllib.error
import urllib.request

import pytest

from c26_test_hub import catalog
from c26_test_hub.chassis import ChassisPanel, adapt_page


def test_panel_uses_the_existing_page_and_controller():
    panel = ChassisPanel(port=0, journal=None, clock=lambda: 1000.0)
    server = panel.server()
    thread = threading.Thread(target=server.serve_forever,
                              kwargs={'poll_interval': 0.02}, daemon=True)
    thread.start()
    base = f'http://127.0.0.1:{server.server_port}'
    try:
        with urllib.request.urlopen(base + '/', timeout=5) as response:
            text = response.read().decode('utf-8')
        assert 'C26' in text
        assert '<html lang="zh-CN">' in text
        assert '\u5047\u4e32\u53e3' in text
        with urllib.request.urlopen(base + '/state', timeout=5) as response:
            state = json.loads(response.read())
        assert state['mode_label'] == 'fake_serial'
        assert state['locked'] is True
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_panel_is_fake_serial_only():
    panel = ChassisPanel(port=0, journal=None, clock=lambda: 1000.0)
    assert panel.hardware is False
    with pytest.raises(ValueError):
        ChassisPanel(port=0, journal=None, hardware=True,
                     clock=lambda: 1000.0)


def test_panel_refuses_a_non_loopback_bind():
    with pytest.raises(ValueError):
        ChassisPanel(port=0, journal=None, host='0.0.0.0')


def test_state_snapshot_marks_fake_serial_and_unknown_wheel_speed():
    panel = ChassisPanel(port=0, journal=None, clock=lambda: 1000.0)
    snapshot = panel.state()
    assert snapshot['mode_label'] == 'fake_serial'
    assert snapshot['hardware_mode'] is False
    assert snapshot['measured_wheels_known'] is False
    assert snapshot['locked'] is True


def test_page_rewrite_makes_every_endpoint_relative():
    """Under /tests/chassis/ an absolute '/state' would hit the hub root."""
    import pathlib
    original = pathlib.Path(
        pathlib.Path(catalog.__file__).resolve().parents[1],
        'designs', 'c26-chassis-power', 'index.html').read_text(encoding='utf-8')
    page = adapt_page(original)
    for endpoint in ('session', 'unlock', 'jog', 'stop', 'state'):
        assert f"'/{endpoint}'" not in page, endpoint
        assert f"'{endpoint}'" in page, endpoint
    assert '\u5047\u4e32\u53e3' in page, 'the fake-wire label must survive'
    assert page.count('<script>') == 1


def test_adapt_page_refuses_a_page_it_cannot_safely_rewrite():
    with pytest.raises(ValueError):
        adapt_page('<!doctype html><html><body>no endpoints</body></html>')
