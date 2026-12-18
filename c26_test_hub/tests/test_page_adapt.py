"""Page rewrite: absolute module paths become prefix-relative, safely."""
from pathlib import Path

import pytest

from c26_test_hub import page_adapt
from c26_test_hub.chassis import adapt_page
from visual_servo_nav.capture_vga import INDEX_HTML as CAPTURE_HTML

CHASSIS_HTML = Path(__file__).resolve().parents[2] / 'designs' / 'c26-chassis-power' / 'index.html'


def test_chassis_page_loses_every_absolute_endpoint():
    text = adapt_page(CHASSIS_HTML.read_text(encoding='utf-8'))
    for endpoint in page_adapt.PAGE_PREFIXES['chassis']:
        assert f"'{endpoint}'" not in text
    for endpoint in ('state', 'session', 'unlock', 'jog', 'stop'):
        assert f"'{endpoint}'" in text
    assert 'href="/tests/chassis/"' in text
    assert 'href="/"' in text


def test_capture_page_rewrite_handles_query_and_body_paths():
    text = page_adapt.rewrite_paths(CAPTURE_HTML, 'capture')
    assert "fetch('status'" in text
    assert "fetch('capture'" in text
    assert "'frame?t='" in text
    for absolute in ("'/status'", "'/capture'", "'/frame?t='"):
        assert absolute not in text
    assert 'href="/tests/capture/"' in text
    assert 'href="/"' in text


def test_rewrite_does_not_touch_urls_or_other_literals():
    text = "fetch('/status'); const u='http://127.0.0.1:8092/status'; x='/stateful';"
    out = page_adapt.rewrite_paths(text, 'capture')
    assert "fetch('status')" in out
    assert "'http://127.0.0.1:8092/status'" in out, 'absolute URLs must survive'
    assert "'/stateful'" in out, 'a prefix match must not eat a longer path'


def test_rewrite_refuses_a_page_with_no_allow_listed_calls():
    with pytest.raises(ValueError):
        page_adapt.rewrite_paths('<html>nothing</html>', 'capture')
    with pytest.raises(ValueError):
        page_adapt.rewrite_paths('x', 'nope')
    with pytest.raises(ValueError):
        page_adapt.rewrite_paths(None, 'capture')
