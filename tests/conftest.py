"""Helpers: import a project's modules by path without name clashes.

Each project folder is self-contained (its own ``synthetic.py`` etc.), so
modules are loaded with the project folder at the front of ``sys.path`` and
then dropped from ``sys.modules`` again.
"""
import importlib
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@contextmanager
def project(name: str):
    d = ROOT / "projects" / name
    before = set(sys.modules)
    sys.path.insert(0, str(d))
    try:
        yield lambda mod: importlib.import_module(mod)
    finally:
        sys.path.remove(str(d))
        for m in set(sys.modules) - before:
            f = getattr(sys.modules[m], "__file__", None) or ""
            if f.startswith(str(d)):
                del sys.modules[m]


@pytest.fixture
def load():
    return project
