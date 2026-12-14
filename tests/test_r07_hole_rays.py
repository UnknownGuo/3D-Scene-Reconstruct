#!/usr/bin/env python3
"""R07/R08: hole candidates carry the original pixel and a consistent ray."""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "pipeline"))
sys.path.insert(0, str(REPO / "tests"))
import l0_scene  # noqa: E402


def test_hole_pixel_and_ray_agree():
    root = Path(tempfile.mkdtemp(prefix="r07_"))
    root, manifest, table, face_label, V, F, poses = l0_scene.write_scene(
        root, ground_box=(-2, 10, -6, 6))
    # Find pixels whose ray misses the mesh entirely for camera c0.
    pose = poses["miniA"]["frames"]["c0.jpg"]
    R = np.asarray(pose["R_wc"]); C = np.asarray(pose["C"])
    uu, vv = np.meshgrid(np.arange(l0_scene.W) + 0.5, np.arange(l0_scene.H) + 0.5)
    fi = l0_scene.cast(V, F, C, R, uu, vv)
    flat = fi.reshape(-1)
    # A hole ray must miss the mesh, point downward, and land on the ground
    # raster so the local-ground stage can support it.
    K = poses["miniA"]["K"]
    dd = np.stack([(uu.reshape(-1) + 0.0 - K[2]) / K[0],
                   (vv.reshape(-1) + 0.0 - K[3]) / K[1],
                   np.ones(l0_scene.W * l0_scene.H)], axis=-1) @ R
    dd = dd / np.linalg.norm(dd, axis=1, keepdims=True)
    t = (-2.0 - C[2]) / dd[:, 2]
    px = C[0] + t * dd[:, 0]; py = C[1] + t * dd[:, 1]
    lo, hi = V.min(0), V.max(0)
    ok = (flat < 0) & (dd[:, 2] < -0.05) & np.isfinite(t) & (t > 0) & \
         (px > lo[0] + 0.5) & (px < hi[0] - 0.5) & (py > lo[1] + 0.5) & (py < hi[1] - 0.5)
    miss = np.where(ok)[0]
    assert len(miss) > 10, len(miss)
    pick = miss[miss > 100][:20]  # force a non-zero array position j != pixel
    assert len(pick) >= 5 and pick[0] != np.where(miss == pick[0])[0][0], "need j != pixel"
    p = root / "seg" / "miniA" / "seg_100.npz"
    z = dict(np.load(p))
    lm = z["label_map"].reshape(-1).copy()
    cf = z["conf_map"].reshape(-1).copy()
    lm[pick] = 6  # water, a hole-diagnostic class in macro7
    cf[pick] = 1.0
    z["label_map"] = lm.reshape(l0_scene.H, l0_scene.W)
    z["conf_map"] = cf.reshape(l0_scene.H, l0_scene.W)
    np.savez_compressed(p, **z)
    l0_scene.seal_frame(p)
    proc = l0_scene.run_vote(root, manifest,
                             extra_env={"HOLE_MIN_FRAMES": "1", "HOLE_MARGIN": "0"})
    assert proc.returncode == 0, proc.stdout + proc.stderr
    kept = json.loads((root / "out" / "miniA_03_hole_candidates.json").read_text())
    assert kept, "no hole candidates produced"
    K = poses["miniA"]["K"]
    for c in kept:
        px = int(c["pixel"])
        assert px in set(int(v) for v in pick), px
        u = px % l0_scene.W + 0.5
        v = px // l0_scene.W + 0.5
        d = np.array([(u - K[2]) / K[0], (v - K[3]) / K[1], 1.0])
        d = d @ R
        d = d / np.linalg.norm(d)
        assert np.allclose(c["ray_dir"], d, atol=1e-5), (c["ray_dir"], d)
        origin = np.asarray(c["ray_origin"])
        point = np.asarray(c["ground_point"])
        t = float(np.dot(point - origin, d))
        assert t > 0, t
        assert np.linalg.norm(origin + t * d - point) < 0.05, (origin + t * d, point)
        assert -3.0 <= point[2] <= 0.5, point
    print("PASS hole_ray_consistency", len(kept), "candidates")


if __name__ == "__main__":
    test_hole_pixel_and_ray_agree()
    print("ALL_PASS")
