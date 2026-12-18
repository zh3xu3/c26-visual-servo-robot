"""Keep this directory importable under the importlib test import mode.

calibration/tests/test_cli.py imports its sibling test_core by the bare module
name, which the legacy "prepend" import mode used to satisfy implicitly. Stating
it here keeps the suite runnable in the single-invocation acceptance baseline.
"""
import sys
from pathlib import Path

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
