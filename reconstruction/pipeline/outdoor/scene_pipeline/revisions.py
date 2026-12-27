"""Bind nested production modules to the same revision records as legacy scripts."""

from pathlib import Path


def package_hashes(root, sha):
    """Return hashes keyed by POSIX paths relative to the outdoor source directory."""
    root = Path(root)
    package = root / "scene_pipeline"
    if not (package / "__init__.py").is_file():
        raise FileNotFoundError(package / "__init__.py")
    return {p.relative_to(root).as_posix(): sha(p) for p in sorted(package.rglob("*.py"))}
