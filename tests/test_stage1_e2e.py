#!/usr/bin/env python3
"""T13 L0 smoke: real vote entry, attributes readback and missing-input stop.

This uses the existing synthetic wall/floor scene, then checks the new T10/T12
contract fields.  It is deliberately small and never touches production data.
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
TESTS = REPO / "tests"
sys.path.insert(0, str(TESTS))
from test_gate3_vote_rotation import _write_scene  # noqa: E402

VOTE = REPO / "pipeline" / "gate3_vote.py"


def _run(root):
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
    return subprocess.run([sys.executable, str(VOTE)], cwd=str(root), env=env,
                          capture_output=True, text=True)


def test_l0_e2e_and_readback():
    root = Path(tempfile.mkdtemp(prefix="l0_e2e_"))
    _write_scene(root)
    p = _run(root)
    assert p.returncode == 0, p.stdout + p.stderr
    z = np.load(root / "out" / "miniA_04_mesh_attributes.npz")
    for key in ("label_id", "valid_view_count", "propagated_weight",
                "visible_view_count", "class_view_count", "evidence_type"):
        assert key in z.files, (key, z.files)
    assert len(z["label_id"]) == 4
    assert (root / "out" / "miniA_gate_rejections.csv").exists()
    assert (root / "out" / "run_meta.json").exists()
    print("PASS l0_e2e", z["label_id"].tolist(), z["valid_view_count"].tolist())


def test_missing_input_blocks():
    root = Path(tempfile.mkdtemp(prefix="l0_missing_"))
    _write_scene(root)
    (root / "seg" / "miniA" / "seg_1.npz").unlink()
    p = _run(root)
    assert p.returncode != 0, "missing segmentation was accepted"
    print("PASS missing_input_blocked", p.returncode)


if __name__ == "__main__":
    test_l0_e2e_and_readback()
    test_missing_input_blocks()
    print("ALL_PASS")
