"""Tie model-image bytes to the exact camera model used for dense stereo."""

from coreio import load, require, sha


def calibration(mvs):
    folder = mvs / "sparse"
    files = {
        p.name: sha(p)
        for p in sorted(folder.iterdir())
        if p.is_file() and p.suffix in (".txt", ".bin")
    }
    require(
        any(
            all(name + suffix in files for name in ("cameras", "images", "points3D"))
            for suffix in (".bin", ".txt")
        ),
        "incomplete undistorted calibration",
    )
    return files


def verify_calibration(root):
    receipt = load(root / "undistorted.json")
    require(
        receipt.get("calibration") and receipt["calibration"] == calibration(root / "mvs"),
        "missing or changed undistorted calibration, use a new batch",
    )


def dense_sources(root):
    return {name: sha(root / name) for name in ("undistorted.json", "depth.json")}
