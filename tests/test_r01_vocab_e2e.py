#!/usr/bin/env python3
"""R01 + L0-A: one macro7 class table through segmentation/vote/export."""
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "pipeline"))
sys.path.insert(0, str(REPO / "tests"))
import common  # noqa: E402
import mesh_io  # noqa: E402
import l0_scene  # noqa: E402


def test_generic_tables_with_gap_and_22_classes():
    tables = common.ClassTable.__new__(common.ClassTable)
    base = json.load(open(REPO / "configs" / "scene_vocab_macro7.json"))
    gap = json.loads(json.dumps(base))
    gap["classes"] = [c for c in gap["classes"] if c["class_id"] != 6]
    t = common.class_table(gap)
    assert t.ids == [1, 2, 3, 4, 5, 7], t.ids
    assert t.n_slots == 8
    assert t.id2label[7] == "vehicle"
    assert t.palette().shape == (8, 3)
    assert t.validate(require_contiguous=False) == []
    assert any("contiguous" in e for e in t.validate(require_contiguous=True))
    big = {"classes": [{"label": f"c{i}", "class_id": i, "prompt": f"class {i}",
                        "rgb": [i % 256, 0, 0]} for i in range(1, 23)]}
    tb = common.class_table(big)
    assert tb.n_slots == 23 and tb.palette().shape == (23, 3)
    assert tb.id2label[22] == "c22"
    print("PASS generic_tables", t.ids, tb.n_slots)


def test_disabled_water_keeps_id6():
    v = json.load(open(REPO / "configs" / "scene_vocab_macro7.json"))
    for c in v["classes"]:
        if c["label"] == "water":
            c["enabled"] = False
    t = common.class_table(v)
    assert t.enabled["water"] is False
    assert t.id2label[6] == "water"
    assert t.palette().shape == (8, 3) and t.palette()[6].tolist() == [60, 110, 200]
    print("PASS disabled_water_keeps_id6")
    print("PASS generic_tables_sentinel")


def test_production_rejects_incomplete_table():
    base = json.load(open(REPO / "configs" / "scene_vocab_macro7.json"))
    bad = json.loads(json.dumps(base))
    bad["classes"] = [c for c in bad["classes"] if c["class_id"] != 6]
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "bad.json"
        p.write_text(json.dumps(bad))
        out = Path(td) / "r.json"
        rc = subprocess.run([sys.executable, str(REPO / "pipeline" / "vocab_validate.py"),
                             "--vocab", str(p), "--require-rgb", "--report", str(out)],
                            capture_output=True, text=True)
        assert rc.returncode != 0, rc.stdout + rc.stderr
        rep = json.loads(out.read_text())
        assert not rep["ok"] and any("contiguous" in e for e in rep["errors"]), rep
        print("PASS incomplete_table_rejected", rep["errors"][:2])


def test_self_validation_rejected():
    v = REPO / "configs" / "scene_vocab_macro7.json"
    rc = subprocess.run([sys.executable, str(REPO / "pipeline" / "vocab_validate.py"),
                         "--vocab", str(v), "--expected", str(v)],
                        capture_output=True, text=True)
    assert rc.returncode != 0 and "itself" in (rc.stdout + rc.stderr)
    print("PASS self_validation_rejected")


def test_macro7_e2e_scene():
    root = Path(tempfile.mkdtemp(prefix="r01_e2e_"))
    root, manifest, table, face_label, V, F, poses = l0_scene.write_scene(root)
    proc = l0_scene.run_vote(root, manifest)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    z = np.load(root / "out" / "miniA_04_mesh_attributes.npz")
    lab = z["label_id"]
    # Every face that received a label must match the synthetic truth.
    got = lab.astype(np.int64)
    truth = face_label.astype(np.int64)
    known = got > 0
    wrong = int((known & (got != truth)).sum())
    assert wrong == 0, f"{wrong} faces mislabeled: {(got != truth).sum()}"
    # ID 1 keeps both roof and walls; ID 2 does not enter a vertical face.
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    nz = fn[:, 2] / np.linalg.norm(fn, axis=1)
    building = truth == 1
    # Unseen faces may stay unknown; a labelled building face must stay ID 1.
    assert (got[building & known] == 1).all(), "building face changed class"
    assert (got[truth == 2] == 2).all(), "hard_ground missing"
    assert int((got[building] == 2).sum()) == 0, "hard_ground leaked onto building"
    assert int(((nz > 0.5) & building & (got == 1)).sum()) > 0, "no roof kept"
    assert int(((np.abs(nz) < 0.5) & building & (got == 1)).sum()) > 0, "no wall kept"
    # Colour read-back: face RGB equals the one palette.
    m = mesh_io.load_mesh(str(root / "out" / "miniA_04_mesh_semantic.ply"))
    pal = table.palette()
    want = pal[lab]
    assert np.array_equal(m["face_colors"], want), "PLY colours != class palette"
    # Vocabulary provenance is recorded per vote and per frame.
    assert z["vocab_sha256"].tolist()[0] == table.digest
    meta = json.loads((root / "out" / "run_meta.json").read_text())
    assert meta["extra"]["state"] == "complete"
    assert meta["extra"]["summary"]["vocab"]["sha256"] == table.digest
    seg = np.load(root / "seg" / "miniA" / "seg_100.npz")
    assert seg["vocab_sha256"].tolist()[0] == table.digest
    print("PASS macro7_e2e", got.tolist(), "wrong", wrong)


if __name__ == "__main__":
    test_generic_tables_with_gap_and_22_classes()
    test_disabled_water_keeps_id6()
    test_production_rejects_incomplete_table()
    test_self_validation_rejected()
    test_macro7_e2e_scene()
    print("ALL_PASS")
