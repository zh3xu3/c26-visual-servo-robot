"""Regression: every probe must call the opener through ``.open``.

``build_opener`` returns an ``OpenerDirector``, which is not callable. A mistaken
``opener(url)`` swallows into the broad ``except`` in a probe and silently reports
"not ready" for a healthy service — exactly the kind of false negative that hid
behind the Pi's start timeout.
"""
import ast
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[1]


def _iterator_calls(path):
    tree = ast.parse(path.read_text(encoding='utf-8'))
    offenders = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if not isinstance(node.func, ast.Name):
            continue
        if node.func.id not in ('opener', 'OPENER'):
            continue
        offenders.append((path.name, node.lineno, node.func.id))
    return offenders


def test_no_module_calls_an_opener_directly():
    offenders = []
    for path in sorted(PACKAGE.glob('*.py')):
        offenders.extend(_iterator_calls(path))
    assert offenders == [], f'call .open() instead: {offenders}'


def test_every_opener_user_goes_through_open():
    users = [path for path in PACKAGE.glob('*.py')
             if 'build_opener' in path.read_text(encoding='utf-8')]
    assert users, 'the probes must use a real opener'
    for path in users:
        text = path.read_text(encoding='utf-8')
        assert '.open(' in text, f'{path.name} builds an opener but never calls .open'
