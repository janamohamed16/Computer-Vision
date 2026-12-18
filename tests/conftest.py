"""Helpers: import a project's modules by path without name clashes.

Each project folder is self-contained (its own ``synthetic.py`` etc.), so
modules (including the project's own ``cvcommon/`` copy) are loaded with the
project folder at the front of ``sys.path`` and dropped from ``sys.modules``
again afterwards.
"""
import importlib
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def project(name: str):
    d = ROOT / "projects" / name
    path_before = list(sys.path)
    _drop_project_modules()  # each project ships its own cvcommon/ copy
    sys.path.insert(0, str(d))
    try:
        yield lambda mod: importlib.import_module(mod)
    finally:
        sys.path[:] = path_before
        _drop_project_modules()


def _drop_project_modules():
    proj = str(ROOT / "projects")
    for m in list(sys.modules):
        f = getattr(sys.modules[m], "__file__", None) or ""
        if f.startswith(proj):
            del sys.modules[m]


@pytest.fixture
def load():
    return project
