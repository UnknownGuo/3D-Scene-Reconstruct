"""Tiled visibility and resume must agree with an uninterrupted macro7 vote."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"pipeline"))
sys.path.insert(0, str(ROOT/"tests"))
from vote_blocks import plan_blocks
from l0_scene import build_scene, run_vote, write_scene, seal_frame


def test_tile_ownership():
    v, f, _ = build_scene()
    plan = plan_blocks(v, f, 4)
    assert len(plan) > 2
    np.testing.assert_array_equal(np.sort(np.concatenate([ids for _,ids in plan])), np.arange(len(f)))
    for bad in (0, -1, np.inf, np.nan):
        with pytest.raises(ValueError):
            plan_blocks(v, f, bad)


def test_block_vote_resumes_and_rechecks(tmp_path):
    root, manifest, *_ = write_scene(tmp_path)
    kwargs = dict(VOTE_TILE_M="5", VOTE_CHECKPOINT_EVERY="2")
    baseline = run_vote(root, manifest)
    assert baseline.returncode == 0, baseline.stderr
    attrs = root/"out"/"miniA_04_mesh_attributes.npz"
    stats = root/"out"/"miniA_04_stats.json"
    with np.load(attrs) as z:
        before = dict(z)
    trial = run_vote(root, manifest, extra_env=kwargs)
    assert trial.returncode == 0, trial.stderr
    counts = json.loads(stats.read_text())
    assert len(counts["tiling"]["blocks"]) > 1
    assert sum(t["hits"] for t in counts["tiling"]["blocks"]) == counts["frames"]["pixel_hits"]
    with np.load(attrs) as z:
        tiled = dict(z)
    for key in ("label_id","evidence_type","valid_view_count","visible_view_count",
                "geometry_view_count","matched_view_count",
                "direct_class_view_count","face_order_sha1","all_class_view_count"):
        np.testing.assert_array_equal(before[key], tiled[key])
    np.testing.assert_allclose(before["class_weight"], tiled["class_weight"], atol=1e-6)
    assert np.all(tiled["all_class_view_count"] <= tiled["valid_view_count"][:,None])
    resume = run_vote(root, manifest, extra_env=kwargs)
    assert resume.returncode == 0, resume.stderr
    assert json.loads(stats.read_text())["checkpoint"]["restored"] == 5
    with np.load(attrs) as z:
        for k in z.files:
            np.testing.assert_array_equal(tiled[k],z[k])
    bad = run_vote(root, manifest, extra_env=dict(kwargs, VOTE_TILE_M="6"))
    assert bad.returncode != 0 and "checkpoint input" in bad.stderr
    done = next((root/"seg"/"miniA").glob("*.done.json"))
    original = done.read_bytes()
    done.write_bytes(original+b" ")
    bad = run_vote(root, manifest, extra_env=kwargs)
    assert bad.returncode != 0 and "checkpoint prefix" in bad.stderr
    done.write_bytes(original)
    file = next((root/"out"/"checkpoints"/"miniA").glob("*.npz"))
    file.write_bytes(file.read_bytes()[:-1])
    bad = run_vote(root, manifest, extra_env=kwargs)
    assert bad.returncode != 0 and "checkpoint prefix" in bad.stderr


def test_first_hits_independent_of_semantic_masks(tmp_path):
    root, manifest, *_ = write_scene(tmp_path)
    baseline = run_vote(root, manifest)
    assert baseline.returncode == 0, baseline.stderr
    attrs = root/"out"/"miniA_04_mesh_attributes.npz"
    with np.load(attrs) as z:
        before = dict(z)
    for i in [100, 101]:
        path = root/"seg"/"miniA"/f"seg_{i}.npz"
        with np.load(path) as z:
            data = dict(z)
        for key in ("label_map", "conf_map", "score_map"):
            data[key][:] = 0
        np.savez_compressed(path, **data)
        seal_frame(path)
    trial = run_vote(root, manifest, extra_env=dict(VOTE_TILE_M="5", VOTE_CHECKPOINT_EVERY="2"))
    assert trial.returncode == 0, trial.stderr
    with np.load(attrs) as z:
        g, v = z["geometry_view_count"], z["visible_view_count"]
        np.testing.assert_array_equal(g, before["geometry_view_count"])
        assert g.dtype == np.uint16 and g.max() <= int(z["matched_view_count"][0]) == 5
        assert (g >= v).all() and (v < before["visible_view_count"]).any()
        assert (v <= 3).all() and (g > v).any()
        stats = json.loads((root/"out"/"miniA_04_stats.json").read_text())["ray_coverage"]
        assert stats["no_first_hit_faces"] == int((g == 0).sum())
        assert stats["first_hit_unlabelled_only_faces"] == int(((g > 0) & (v == 0)).sum())
        assert stats["labelled_hit_faces"] == int((v > 0).sum())
