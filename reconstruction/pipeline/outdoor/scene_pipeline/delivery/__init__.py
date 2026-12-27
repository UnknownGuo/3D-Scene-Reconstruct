"""Outdoor geometry, native Blender export and independent readback checks."""

import sys


def load_style(outdoor):
    """Resolve the project's V5 Blender adapter only when a Blender entry is invoked."""
    directory = str(outdoor.parent / "src/v5p")
    if not sys.path or sys.path[0] != directory:
        sys.path.insert(0, directory)
    import style

    return style
