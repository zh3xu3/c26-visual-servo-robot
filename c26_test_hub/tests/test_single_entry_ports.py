"""Single-entry contract: the operator only ever uses port 8100.

The chassis service keeps its own loopback port as an internal backend, but no
document or script may tell the operator to open or forward that port. Before
this was enforced, `chassis_power_web/README.md` instructed
``ssh -N -L 8099:...`` and ``http://127.0.0.1:8099/``, which contradicts the
single-forwarding rule enforced everywhere else.
"""
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
CHASSIS_README = REPO / 'chassis_power_web' / 'README.md'
HUB_README = REPO / 'README-C26-TestHub.md'


def _operator_facing_lines(text):
    """Yield lines that tell a human what to open, excluding process output.

    The service itself prints ``{"url": "http://127.0.0.1:8099/", ...}`` as a
    readiness signal. That is machine output quoted inside a fenced block, not
    an instruction to the operator, so it must not be treated as an entry point.
    """
    in_fence = False
    for number, line in enumerate(text.splitlines(), 1):
        if line.strip().startswith('```'):
            in_fence = not in_fence
            continue
        if in_fence and line.strip().startswith('{'):
            # A JSON readiness object, not prose for the operator.
            continue
        yield number, line


def test_chassis_readme_does_not_advertise_a_second_entry_port():
    text = CHASSIS_README.read_text(encoding='utf-8')
    assert '-L 8099:127.0.0.1:8099' not in text, \
        'only 8100 may be forwarded; show the hub URL instead'

    offenders = []
    for number, line in _operator_facing_lines(text):
        for url in re.findall(r'http://[\w.]+:\d+[^\s`)"\']*', line):
            if ':8100' not in url and ':8099' in url:
                offenders.append((number, url, line.strip()[:70]))
    assert offenders == [], \
        f'documentation points the operator at a non-hub port: {offenders}'


def test_chassis_readme_names_the_hub_route():
    text = CHASSIS_README.read_text(encoding='utf-8')
    assert '/tests/chassis/' in text, \
        'the README must state the same-origin route the hub serves'


def test_chassis_readme_keeps_the_backend_port_as_internal_detail():
    """The port still exists; it just is not an operator entry point."""
    text = CHASSIS_README.read_text(encoding='utf-8')
    assert '8099' in text, 'the backend port must stay documented for operators'
    # It must be described as internal/backend rather than "open this".
    assert re.search(r'(内部|后端|回环|仅监听|managed|unit)', text), \
        'the port must be presented as an internal backend detail'


def test_hub_readme_and_launcher_agree_on_the_single_forwarded_port():
    hub = HUB_README.read_text(encoding='utf-8')
    launcher = (REPO / 'Start-C26-TestHub.ps1').read_text(encoding='utf-8')
    assert '8100' in hub and '8100' in launcher
    # The launcher forwards exactly one port and it is 8100.
    forwards = re.findall(r"-L',\s*'([\d.:]+)'", launcher)
    assert forwards == ['8100:127.0.0.1:8100'], forwards


def test_backend_port_is_not_the_hub_port():
    """A collision would make the hub fail to bind and could hijack the page."""
    from c26_test_hub import catalog
    chassis = catalog.module('chassis')
    assert chassis.port != catalog.HUB_PORT
    assert chassis.port == 8099
    # Nothing may be advertised on the hub port by a module entry.
    for module in catalog.MODULES:
        if module.id != 'diagnostics':
            assert module.port != catalog.HUB_PORT, module.id


def test_chassis_page_uses_only_relative_paths():
    """The page must work unchanged under /tests/chassis/ on port 8100."""
    page = (REPO / 'designs' / 'c26-chassis-power' / 'index.html').read_text(
        encoding='utf-8')
    assert '8099' not in page and '8100' not in page, \
        'the page must not know any port: it is served through one origin'
    for call in ("fetch('/state'", "fetch('/session'", "fetch('/jog'",
                 "fetch('/stop'", "fetch('/unlock'"):
        assert call not in page, f'absolute endpoint survives: {call}'
