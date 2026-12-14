#!/usr/bin/env python3
"""C01 regression: camera rays must be back-projected with R_wc, not R_wc.T.

The production contract in `pipeline/gate3_vote.py` is:
    R_wc maps world -> camera (x_cam = R_wc @ x_world)
    a row-vector camera direction d_cam maps to world as d_world = d_cam @ R_wc

This test has two layers:
1. unit: direct check of the production `camera_dirs_to_world` helper.
2. e2e: a tiny synthetic wall+floor scene is voted end-to-end.  With the correct
   back-projection the wall faces get label 1 and the floor faces label 2; with
   the old `dirs @ R_wc.T` all rays miss and every face stays unknown (0).

Run:
    python tests/test_gate3_vote_rotation.py          # both
    python tests/test_gate3_vote_rotation.py e2e      # e2e only (old-code check)
    python tests/test_gate3_vote_rotation.py unit     # unit only

Set GATE3_VOTE=/path/to/other/gate3_vote.py to test a different copy.
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
VOTE = Path(os.environ.get("GATE3_VOTE", REPO / "pipeline" / "gate3_vote.py")).resolve()


def test_unit_backprojection():
    sys.path.insert(0, str(VOTE.parent))
    import gate3_vote as v  # noqa: E402

    # Camera at origin, +z_cam forward, looking along world +X.
    R = np.array([[0.0, 1.0, 0.0],
                  [0.0, 0.0, -1.0],
                  [1.0, 0.0, 0.0]], dtype=np.float64)
    d = np.array([[0.0, 0.0, 1.0],
                  [0.0, 1.0, 0.0],
                  [0.0, -1.0, 0.0]], dtype=np.float64)
    got = v.camera_dirs_to_world(d, R)
    want = d @ R
    assert np.allclose(got, want), (got, want)
    # The optical axis must be the third row of R_wc.
    assert np.allclose(got[0], R[2, :]), (got[0], R[2, :])

    # And the production ray generator's centre pixel must land on that axis.
    K = [100.0, 100.0, 50.0, 50.0, 0.0, 0.0, 0.0, 0.0]
    dirs = v.ray_dirs(K, K[4:8], 50, 50, 0.5)
    axis = v.camera_dirs_to_world(dirs[25, 25], R)
    axis = axis / np.linalg.norm(axis)
    # pixel centres are at +0.5, so the exact optical axis sits between pixels;
    # 0.01 in normalized coordinates is expected for a 50x50 grid.
    assert np.allclose(axis, R[2, :], atol=2e-2), (axis, R[2, :])
    print("PASS unit_backprojection")


def _write_scene(root: Path):
    (root / "terra" / "MINIA").mkdir(parents=True)
    (root / "gate" / "gate2").mkdir(parents=True)
    (root / "gate" / "gate3").mkdir(parents=True)
    (root / "seg" / "miniA").mkdir(parents=True)
    (root / "out").mkdir(parents=True)

    # Wall x=10, z in [0, 5]; floor z=-2, x in [2, 12].
    # Faces 0-1 wall, faces 2-3 floor (same order is preserved by lean_obj).
    obj = """v 10 -5 0
v 10 5 0
v 10 5 5
v 10 -5 5
v 2 -5 -2
v 12 -5 -2
v 12 5 -2
v 2 5 -2
f 1 2 3
f 1 3 4
f 5 6 7
f 5 7 8
"""
    (root / "terra" / "MINIA" / "MINIA.obj").write_text(obj, encoding="utf-8")
    (root / "gate" / "gate3" / "need_blocks.txt").write_text("miniA MINIA\n", encoding="utf-8")

    vocab = {
        "vocab_metadata": {"version": "c01-test"},
        "classes": [
            {"label": "wall", "prompt": "wall", "threshold": 0.3,
             "area_cap": 0.95, "priority": 10},
            {"label": "floor", "prompt": "floor", "threshold": 0.3,
             "area_cap": 0.95, "priority": 10},
            {"label": "water_pond", "prompt": "water pond", "threshold": 0.4,
             "area_cap": 0.95, "priority": 10},
            {"label": "building_facade_glass", "prompt": "glass facade",
             "threshold": 0.4, "area_cap": 0.5, "priority": 30},
        ],
    }
    (root / "gate" / "gate2" / "01_scene_vocab.json").write_text(
        json.dumps(vocab, ensure_ascii=False), encoding="utf-8")

    poses = {
        "miniA": {
            "K": [100.0, 100.0, 50.0, 50.0, 0.0, 0.0, 0.0, 0.0],
            "wh": [100, 100],
            "frames": {
                "synthetic.jpg": {
                    "R_wc": [[0.0, 1.0, 0.0],
                             [0.0, 0.0, -1.0],
                             [1.0, 0.0, 0.0]],
                    "C": [0.0, 0.0, 0.0],
                    "global_index": 1,
                    "split": "train",
                }
            },
        }
    }
    (root / "gate" / "gate3" / "poses_local.json").write_text(
        json.dumps(poses), encoding="utf-8")

    # 50x50 segmentation at half of the 100px full image:
    # upper half = wall, lower half = floor.
    lm = np.zeros((50, 50), np.uint8)
    lm[:25, :] = 1
    lm[25:, :] = 2
    cf = np.ones((50, 50), np.float32)
    np.savez(root / "seg" / "miniA" / "seg_1.npz",
             label_map=lm, conf_map=cf, score_map=cf)
    (root / "frames.csv").write_text(
        "global_index,filename,flight,split,region\n"
        "1,synthetic.jpg,,train,miniA\n", encoding="utf-8")

    cfg = {
        "project": {
            "stage1_sem": str(root / "gate"),
            "terra_dir": str(root / "terra"),
            "gate1_dir": str(root / "gate1"),
        },
        "paths": {
            "pilot_seg": str(root / "seg"),
            "pilot_vote": str(root / "out"),
            "vocab": str(root / "gate" / "gate2" / "01_scene_vocab.json"),
        },
        "gate3": {
            "vote": {
                "vocab_profile": "legacy20",
                "frames_selected": str(root / "frames.csv"),
                "d0": 80.0,
                "horizontal_classes": ["floor"],
                "vertical_classes": ["wall"],
                "horizontal_abs_nz_gt": 0.5,
                "vertical_abs_nz_lt": 0.5,
                "observed_min_views": 3,
                "observed_min_class_views": 2,
                "hole_margin": 20.0,
                "hole_vox": 0.5,
                "hole_min_frames": 2,
                "hole_max_per_frame": 500,
            }
        },
    }
    (root / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")


def test_e2e_vote():
    root = Path(tempfile.mkdtemp(prefix="c01_rotation_"))
    _write_scene(root)
    env = os.environ.copy()
    env.update({
        "GATE_CONFIG": str(root / "config.yaml"),
        "GATE_DIR": str(root / "gate"),
        "TERRA_DIR": str(root / "terra"),
        "SEG_OUT": str(root / "seg"),
        "VOTE_OUT": str(root / "out"),
        "VOTE_REGIONS": "miniA",
        "VOTE_VOCAB_PROFILE": "legacy20",
        "PYTHONPATH": str(VOTE.parent) + os.pathsep + env.get("PYTHONPATH", ""),
    })
    proc = subprocess.run([sys.executable, str(VOTE)], cwd=str(root), env=env,
                          capture_output=True, text=True)
    if proc.returncode != 0:
        raise AssertionError("vote failed\n" + proc.stdout + proc.stderr)
    z = np.load(root / "out" / "miniA_04_mesh_attributes.npz")
    lab = z["label_id"]
    assert len(lab) == 4, lab.tolist()
    assert lab[:2].tolist() == [1, 1], ("wall", lab.tolist(), proc.stdout)
    assert lab[2:].tolist() == [2, 2], ("floor", lab.tolist(), proc.stdout)
    print("PASS e2e_vote wall=1 floor=2 labels=", lab.tolist())
    print("scene:", root)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "unit"):
        test_unit_backprojection()
    if which in ("all", "e2e"):
        test_e2e_vote()
    print("ALL_PASS")
