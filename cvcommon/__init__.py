"""Small shared helpers used by several capstone projects.

Every project folder under ``projects/`` puts the repository root on
``sys.path`` (see the two-line bootstrap at the top of each script), so these
modules work without installing anything. ``pip install -e .`` also works.
"""

__all__ = ["geometry", "calib", "io", "dl"]
