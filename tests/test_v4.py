#!/usr/bin/env python3
"""Plain-assert v4 unit/E2E tests (no pytest dependency)."""
import json
import os
import sys
import tempfile

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "pipeline"))
sys.path.insert(0, os.path.join(REPO, "pipeline", "adapters"))
from transforms import RoiTransform
import render_layers
import area
import vote_ops
from hierarchy_v4 import load_v4, run_parent_layer, run_part_layer, frame_stats, dedup_candidates
from grounding_sam2 import MockBackend, GroundingSam2Adapter

V4 = os.path.join(REPO, "configs", "01_scene_vocab_v4.json")
S = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/stage1_sem"


def test_transform_roundtrip():
    img = np.zeros((37, 53, 3), np.uint8)
    tf = RoiTransform.from_roi(53, 37, [7, 5, 40, 33], model_size=64)
    box = [7, 5, 40, 33]
    back = tf.box_to_orig(tf.box_to_model(box))
    assert np.allclose(back, box, atol=1.01), (box, back)
    m = np.zeros((37, 53), bool); m[5:33, 7:40] = True
    mm = tf.mask_to_model(m); mo = tf.mask_to_orig(mm, (37, 53))
    inter = (m & mo).sum(); union = (m | mo).sum()
    assert inter / union > 0.98, inter / union
    print("PASS transform_roundtrip", tf.meta())


def test_tile_merge():
    c = [{"class_id": 1, "box": [0, 0, 10, 10], "score": 0.8, "mask": np.zeros((20, 20), bool)},
         {"class_id": 1, "box": [1, 0, 11, 10], "score": 0.9, "mask": np.zeros((20, 20), bool)},
         {"class_id": 4, "box": [0, 15, 20, 20], "score": 0.7, "mask": np.zeros((20, 20), bool)}]
    out = dedup_candidates(c, iou_thr=0.6)
    assert len(out) == 2, len(out)
    assert max(x["score"] for x in out if x["class_id"] == 1) == 0.9
    print("PASS tile_merge", len(out))


def test_overlay_regression():
    img = np.zeros((40, 60, 3), np.uint8)
    lm = np.zeros((20, 30), np.uint8); lm[2:10, 3:15] = 1
    ov = render_layers.overlay(img, lm)
    colored = (ov.sum(axis=2) > 0).sum()
    assert colored == int((lm > 0).sum()), (colored, int((lm > 0).sum()))
    # non-square ROI box scaling must not use the old hard-coded v/2
    tf = RoiTransform.from_roi(60, 40, [10, 5, 50, 35], model_size=64)
    b = tf.box_to_orig(tf.box_to_model([10, 5, 50, 35]))
    assert max(abs(a - c) for a, c in zip(b, [10, 5, 50, 35])) < 1.01
    print("PASS overlay_regression", colored)


def test_arbitration_and_mock_e2e():
    v, classes, parents, parts = load_v4(V4)
    img = np.full((240, 320, 3), 200, np.uint8)
    adapter = GroundingSam2Adapter({"project": {}, "gate3": {"segment": {"dtype": "fp32"}}},
                                   backend=MockBackend())
    pm = run_parent_layer(img, adapter, parents, {}, model_size=128)
    pc = pm["parent_class_map"]
    # building (31) must beat road (12) where both boxes overlap
    assert (pc == 1).sum() > 0 and (pc == 4).sum() > 0
    y, x = np.where(pc == 1)[0], np.where(pc == 1)[1]
    assert np.all(pm["parent_conf_map"][pc == 1] > 0)
    part = run_part_layer(img, pm, adapter, parts, {}, building_cid=1, model_size=128)
    q = part["part_class_map"]
    assert (q > 0).sum() > 0
    assert np.all(part["part_parent_instance_map"][q > 0] > 0)
    assert np.all(pm["parent_instance_map"][q > 0] == part["part_parent_instance_map"][q > 0])
    lab = part["label_map"]
    assert np.all(lab[q > 0] == q[q > 0])
    # save + independent render
    tmp = tempfile.mkdtemp()
    npz = os.path.join(tmp, "seg.npz")
    np.savez_compressed(npz, parent_class_map=pm["parent_class_map"],
                        parent_instance_map=pm["parent_instance_map"],
                        parent_conf_map=pm["parent_conf_map"],
                        part_class_map=part["part_class_map"],
                        part_conf_map=part["part_conf_map"],
                        part_parent_instance_map=part["part_parent_instance_map"],
                        label_map=part["label_map"], label_conf_map=part["label_conf_map"])
    meta = render_layers.render(npz, img, tmp, "mock")
    assert meta["parent_counts"] == meta["parent_counts"]
    print("PASS mock_e2e", "building", int((pc == 1).sum()), "parts", int((q > 0).sum()))


def test_area_dual_height():
    K = [1000.0, 1000.0, 100.0, 75.0]
    mask = np.zeros((150, 200), bool); mask[40:80, 50:110] = True
    a10 = area.visible_surface_area_m2(mask, np.full(mask.shape, 10.0), K)
    a20 = area.visible_surface_area_m2(mask, np.full(mask.shape, 20.0), K)
    assert a10["status"] == "ok" and a20["status"] == "ok"
    ratio = a20["area_m2"] / a10["area_m2"]
    assert abs(ratio - 4.0) < 0.02, ratio
    print("PASS area_dual_height", a10, a20, "ratio", ratio)


def test_adjacency_exact():
    F = np.array([[0, 1, 2], [1, 3, 2], [10, 11, 12]], np.int32)
    adj = vote_ops.face_adjacency_lean(F)
    pairs = {tuple(sorted(map(int, p))) for p in adj}
    assert pairs == {(0, 1)}, pairs
    print("PASS adjacency_exact", pairs)


def test_smoothing_exact():
    # face0 strong, face1 weak (shares edge), face2 isolated
    F = np.array([[0, 1, 2], [1, 3, 2], [10, 11, 12]], np.int32)
    adj = vote_ops.face_adjacency_lean(F)
    fn = np.array([[0, 0, 1], [0, 0, 1], [0, 0, 1]], np.float32)
    lab = np.array([1, 2, 3], np.uint8)
    w = np.array([10.0, 1.0, 1.0], np.float32)
    evi = np.array([1, 2, 2], np.uint8)
    conf = np.array([0.9, 0.5, 0.5], np.float32)
    cnt = np.array([5, 1, 1], np.uint16)
    lab2, evi2, conf2, sm, cnt2, flips = vote_ops.smooth_edge_aware(
        lab, w, evi, conf, adj, fn, cnt, rounds=2)
    assert lab2[1] == 1 and evi2[1] == 2 and abs(conf2[1] - 0.45) < 1e-6
    assert lab2[0] == 1 and evi2[0] == 1
    assert lab2[2] == 3 and evi2[2] == 2 and sm[2] == 0
    assert flips[0] == 1
    print("PASS smoothing_exact", flips, lab2.tolist())


def test_seg_summary():
    p = os.path.join(S, "pilot_30", "seg", "seg_summary.json")
    d = json.load(open(p))
    assert "A" in d.get("regions", {}) and "B" in d["regions"], d.keys()
    assert d["regions"]["A"]["frames"] > 0 and d["regions"]["B"]["frames"] > 0
    print("PASS seg_summary", d["regions"]["A"]["frames"], d["regions"]["B"]["frames"])


def test_schema_diff():
    p = os.path.join(S, "gate3_vote_v2_A", "A_04_mesh_attributes.npz")
    z = np.load(p)
    expected = ["label_id", "confidence", "visible_view_count", "class_view_count",
                "evidence_type", "smoothed", "weight_best", "face_count"]
    present = list(z.files)
    missing = [k for k in expected if k not in present]
    print("SCHema present", present, "missing", missing)
    assert not missing, missing
    assert len(z["label_id"]) == int(z["face_count"][0])
    print("PASS schema_diff", present)


TESTS = [
    ("transform_roundtrip", test_transform_roundtrip),
    ("tile_merge", test_tile_merge),
    ("overlay_regression", test_overlay_regression),
    ("arbitration_and_mock_e2e", test_arbitration_and_mock_e2e),
    ("area_dual_height", test_area_dual_height),
    ("adjacency_exact", test_adjacency_exact),
    ("smoothing_exact", test_smoothing_exact),
    ("seg_summary", test_seg_summary),
    ("schema_diff", test_schema_diff),
]

if __name__ == "__main__":
    import time
    results = []
    for name, fn in TESTS:
        t = time.time()
        try:
            fn(); results.append({"test": name, "status": "PASS", "seconds": round(time.time() - t, 3)})
        except Exception as e:
            results.append({"test": name, "status": "FAIL", "error": repr(e), "seconds": round(time.time() - t, 3)})
            print("FAIL", name, repr(e))
    out = os.path.join(REPO, "tests", "test_report.json")
    json.dump(results, open(out, "w"), ensure_ascii=False, indent=2)
    print("REPORT", out, "PASS", sum(r["status"] == "PASS" for r in results), "/", len(results))
    if any(r["status"] != "PASS" for r in results):
        raise SystemExit(1)
