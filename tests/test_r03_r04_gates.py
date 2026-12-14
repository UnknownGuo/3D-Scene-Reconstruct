#!/usr/bin/env python3
"""R03/R04/R12: frozen frame identity, empty-result blocking, failure records."""
import csv
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "pipeline"))
sys.path.insert(0, str(REPO / "tests"))
import l0_scene  # noqa: E402


def _scene():
    root = Path(tempfile.mkdtemp(prefix="r03_"))
    return l0_scene.write_scene(root)


def _expect_fail(root, manifest, needle, env=None):
    proc = l0_scene.run_vote(root, manifest, extra_env=env)
    out = proc.stdout + proc.stderr
    assert proc.returncode != 0, "vote unexpectedly succeeded\n" + out
    assert needle in out, (needle, out[-2000:])
    return proc


def test_real_frozen_frame_counts():
    import csv as _csv
    p = REPO / "reports" / "audit_20261214_r2" / "frozen" / "frames.csv"
    if not p.exists():
        print("SKIP real_frozen_counts (frozen copy absent)")
        return
    rows = list(_csv.DictReader(open(p, encoding="utf-8")))
    from collections import Counter
    c = Counter(r["split"] for r in rows)
    assert len(rows) == 1451 and c == {"train": 1175, "val": 136, "test": 140}, c
    by = {int(r["global_index"]): r for r in rows}
    assert by[994]["filename"] == "DJI_20260730085940_0995.JPG" and by[994]["split"] == "train"
    assert by[995]["split"] == "val" and by[995]["filename"] != by[994]["filename"]
    assert len({r["filename"] for r in rows}) == 1451
    print("PASS real_frozen_counts", dict(c))


def test_cross_split_npz_blocked():
    root, manifest, table, *_ = _scene()
    l0_scene.write_scene(root, n_frames=5, include_val_npz=True)
    _expect_fail(root, manifest, "outside the frozen train selection")
    print("PASS cross_split_blocked")


def test_missing_planned_npz_blocked():
    root, manifest, *_ = _scene()
    (root / "seg" / "miniA" / "seg_100.npz").unlink()
    _expect_fail(root, manifest, "missing planned train frames")
    print("PASS missing_npz_blocked")


def test_missing_pose_blocked():
    root, manifest, *_ = _scene()
    p = json.loads((root / "gate" / "gate3" / "poses_local.json").read_text())
    p["miniA"]["frames"].pop("c0.jpg")
    (root / "gate" / "gate3" / "poses_local.json").write_text(json.dumps(p))
    _expect_fail(root, manifest, "missing pose")
    print("PASS missing_pose_blocked")


def test_duplicate_global_index_blocked():
    root, manifest, *_ = _scene()
    rows = list(csv.DictReader(open(root / "frames.csv")))
    with open(root / "frames.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows + [rows[0]])
    _expect_fail(root, manifest, "duplicate global_index")
    print("PASS duplicate_gi_blocked")


def test_unknown_label_and_bad_confidence_blocked():
    root, manifest, *_ = _scene()
    p = root / "seg" / "miniA" / "seg_100.npz"
    z = dict(np.load(p))
    z["label_map"] = np.where(z["label_map"] > 0, 99, 0).astype(np.uint8)
    np.savez_compressed(p, **z)
    _expect_fail(root, manifest, "not in vocabulary")
    root, manifest, *_ = _scene()
    p = root / "seg" / "miniA" / "seg_100.npz"
    z = dict(np.load(p))
    cf = z["conf_map"].copy(); cf[0, 0] = np.nan
    z["conf_map"] = cf
    np.savez_compressed(p, **z)
    _expect_fail(root, manifest, "non-finite confidence")
    print("PASS invalid_votes_blocked")


def test_all_unknown_blocked():
    root, manifest, table, *_ = _scene()
    for p in (root / "seg" / "miniA").glob("seg_*.npz"):
        z = dict(np.load(p))
        z["label_map"] = np.zeros_like(z["label_map"])
        z["conf_map"] = np.zeros_like(z["conf_map"])
        np.savez_compressed(p, **z)
        if "vocab_sha256" in z:
            l0_scene.seal_frame(p)
    _expect_fail(root, manifest, "no positive-weight vote")
    print("PASS all_unknown_blocked")


def test_wrong_vocab_digest_blocked():
    root, manifest, *_ = _scene()
    p = root / "seg" / "miniA" / "seg_100.npz"
    z = dict(np.load(p))
    z["vocab_sha256"] = np.array(["0" * 64])
    np.savez_compressed(p, **z)
    _expect_fail(root, manifest, "vocab sha mismatch")
    print("PASS wrong_vocab_blocked")


def test_success_records_counters():
    root, manifest, table, face_label, V, F, poses = _scene()
    proc = l0_scene.run_vote(root, manifest)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    stats = json.loads((root / "out" / "miniA_04_stats.json").read_text())
    fr = stats["frames"]
    assert fr["planned_frames"] == 5 and fr["read_frames"] == 5, fr
    assert fr["valid_frames"] >= 3, fr
    assert stats["frames_used"] == fr["valid_frames"]
    z = np.load(root / "out" / "miniA_04_mesh_attributes.npz")
    vis = z["visible_view_count"].astype(int)
    val = z["valid_view_count"].astype(int)
    cls = z["class_view_count"].astype(int)
    assert (cls <= val).all() and (val <= vis).all()
    assert vis.max() == 5, vis
    # A face seen by only one frame must not be observed (needs 3 valid, 2 class).
    single = vis == 1
    assert int((z["evidence_type"][single] == 1).sum()) == 0
    meta = json.loads((root / "out" / "run_meta.json").read_text())
    assert meta["extra"]["state"] == "complete"
    assert meta["inputs"]["frames_csv"].endswith("frames.csv")
    print("PASS success_counters", fr, vis.tolist())


if __name__ == "__main__":
    test_real_frozen_frame_counts()
    test_cross_split_npz_blocked()
    test_missing_planned_npz_blocked()
    test_missing_pose_blocked()
    test_duplicate_global_index_blocked()
    test_unknown_label_and_bad_confidence_blocked()
    test_all_unknown_blocked()
    test_wrong_vocab_digest_blocked()
    test_success_records_counters()
    print("ALL_PASS")
