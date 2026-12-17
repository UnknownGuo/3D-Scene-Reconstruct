"""First-hit and multiview counterexamples for private instance QA."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest


def isolated(target, *args):
    # A native renderer loaded here would invalidate the lazy-import check.
    from importlib.util import find_spec
    from multiprocessing import get_context
    if not find_spec("open3d"):
        pytest.skip("Open3D not installed")
    proc = get_context("spawn").Process(target=target, args=args)
    proc.start()
    proc.join()
    assert proc.exitcode == 0


def test_front_triangle_occludes_same_projection_even_outside_candidate():
    isolated(_check_occlusion)


def _check_occlusion():
    from scratch.m3.qa import instance_tracks as tr

    front = np.array([[-1, -1, 2], [1, -1, 2], [0, 1, 2]], float)
    v = np.vstack([front, front * 2])
    scene = tr.ray_scene(v, np.arange(6).reshape(2, 3))
    points = np.array([[0, 0, 2], [0, 0, 4], [0, 0, -2], [30, 0, 2]], float)
    mat = np.array([[50, 0, 50], [0, 50, 50], [0, 0, 1]], float)
    cam = (1, "train", np.zeros(3), np.eye(3), mat, np.zeros(4), np.array([100, 100]))
    uv, inside, hits = tr.project_hits(scene, cam, points, np.array([0, 1, 0, 0]))
    np.testing.assert_allclose(uv[:2], [[50, 50], [50, 50]])
    assert inside.tolist() == [True, True, False, False]
    assert hits.tolist() == [0]


def detection(label, score, box, truncated=False):
    return dict(label=label, score=score, box=box, truncated=truncated, sam=0.9, cap=True)


def test_pixel_proxy_needs_box_class_unique_score_and_correct_scales():
    from scratch.m3.qa import instance_tracks as tr

    boxes = {4: detection(1, 0.48, [0, 0, 5, 4]), 9: detection(7, 0.48, [0, 0, 5, 4])}
    xy = np.array([[3, 2], [5, 2], [9, 2], [13, 2], [17, 2]], float)
    labels = np.array([[1, 7, 1, 1, 1]], dtype="u1")
    scores = np.array([[0.48, 0.48, 0.42, 0.48, 0.48]], dtype="f2")
    args = (xy, [20, 4], [10, 4], labels, scores, boxes)
    lab, pix, owners = tr.proxy(*args)
    assert lab.tolist() == [1, 7, 1, 1, 1]
    assert pix.tolist() == [0, 1, 2, 3, 4]
    assert owners.tolist() == [4, 9, -1, -1, -1]
    boxes[10] = detection(1, 0.480001, [0, 0, 5, 4])  # same float16
    assert tr.proxy(*args)[2].tolist() == [-2, 9, -1, -1, -1]


def view(gi, angle, groups, other=None, visible=20):
    from scratch.m3.qa import instance_tracks as tr

    direction = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle)), 0.0])
    return tr.View(gi, direction, visible, groups, other or {})


LEFT, RIGHT = (1 << 10) - 1, ((1 << 10) - 1) << 10
BOTH = LEFT | RIGHT


def test_cross_view_link_requires_same_samples_and_diverse_directions():
    from scratch.m3.qa import instance_tracks as tr

    views = [view(1, 0, {0: LEFT}), view(2, 1, {0: LEFT}), view(3, 35, {0: RIGHT})]
    assert tr.trace(views)["track_views"] == 0
    assert "unconfirmed" in tr.trace(views)["flags"]
    views.append(view(4, 25, {8: LEFT}))
    row = tr.trace(views)
    assert row["track_views"] == 3
    assert row["best_link"]["common"] == 10
    assert "unconfirmed" not in row["flags"]
    assert "unconfirmed" in tr.trace([])["flags"]
    with pytest.raises(ValueError):
        tr.trace([views[0], views[0]])


def test_multibox_must_recur_on_both_parts_not_just_one_view():
    from scratch.m3.qa import instance_tracks as tr

    a = view(1, 0, {1: LEFT, 2: RIGHT})
    b = view(2, 30, {2: LEFT, 1: RIGHT})  # local IDs swap
    c = view(3, 55, {3: BOTH})
    row = tr.trace([a, b])
    assert "glue_suspect" in row["flags"] and "inconsistent" not in row["flags"]
    assert row["glue"]["boxes"] == [[1, 2], [2, 1]]
    assert len(row["matches"]) == 2
    changed = tr.trace([a, c])
    assert "glue_suspect" not in changed["flags"]
    assert "inconsistent" in changed["flags"]
    assert changed["partition_change"]["gi"] == [1, 3]


def test_spatially_distinct_labels_are_not_a_same_surface_conflict():
    from scratch.m3.qa import instance_tracks as tr

    a = view(1, 0, {1: LEFT})
    b = view(2, 30, {}, {2: RIGHT})
    c = view(3, 55, {}, {3: LEFT})
    assert "inconsistent" not in tr.trace([a, b])["flags"]
    assert tr.trace([a, c])["class_conflict"]["other_label"] == 3
    assert set(tr.trace([a, c])["flags"]) == {"unconfirmed", "inconsistent"}


def test_shared_box_requires_repeated_majority_for_both_candidates():
    from scratch.m3.qa import instance_tracks as tr

    a = [view(1, 0, {5: BOTH}), view(2, 30, {7: BOTH}), view(3, 50, {7: BOTH})]
    b = [view(1, 0, {5: BOTH}), view(2, 30, {7: BOTH}), view(3, 50, {3: BOTH})]
    rows = tr.review_pairs({"V001": a, "V002": b, "V003": [view(4, 0, {5: BOTH})]})
    assert len(rows) == 1
    assert rows[0]["codes"] == ["V001", "V002"]
    assert rows[0]["shared"] == 2 and rows[0]["separate"] == 1
    assert rows[0]["split"]["gi"] == [1, 2]
    assert rows[0]["contradiction"]["gi"] == [1, 3]
    weak = [b[0], view(2, 30, {7: RIGHT})]
    row = tr.review_pairs({"V001": a, "V002": weak})[0]
    assert row["split"] is None and row["shared"] == 2


def test_weak_or_truncated_and_repeated_pixel_hits_remain_auditable():
    from scratch.m3.qa import instance_tracks as tr

    boxes = {1: detection(1, 0.48, [0, 0, 8, 8], True),
             2: detection(1, 0.52, [8, 0, 16, 8])}
    ids = np.arange(20)
    owners = np.repeat([1, 2], 10)
    labels = np.ones(20, dtype=int)
    args = (1, np.array([0, 0, 1]), 1, ids, ids, labels)
    view1, detail = tr.observe(*args, ids, owners, boxes)
    assert view1.links == {2: RIGHT} and not view1.other
    assert detail["boxes"][0]["quality"] is False
    assert detail["boxes"][1]["samples"] == hex(RIGHT)
    view2, _ = tr.observe(*args, ids % 3, owners, boxes)
    assert not view2.links
    labels[:10] = 0
    labels[10:] = 2
    view3, _ = tr.observe(*args, ids, owners, boxes)
    assert not view3.links and view3.other == {2: RIGHT}


def scene_inputs(root):
    from scratch.m3.qa.instance_scene import options, sha

    def put(p, **data):
        p.write_text(json.dumps(data))
        return sha(p)

    prod, bodies = root / "product", root / "bodies"
    seg = root / "semantic/verified_seg"
    for d in [prod, bodies, root / "bodies2", seg / "A"]:
        d.mkdir(parents=True)
    # One rejected core facing both cameras; a vehicle entirely behind it.
    square = np.array([[-2, -2], [2, -2], [2, 2], [-2, 2], [0, 0]])
    v = np.vstack((np.c_[square, np.full(5, 6)], np.c_[square / 10, np.full(5, 8)]))
    f = np.array([[i, (i + 1) % 4, 4] for i in range(4)], "<i4")
    f = np.vstack([f, f + 5])
    classes = options()["class_names"]
    palette = [list(bytes.fromhex(c)) for c in options()["semantic"]]
    labels = np.repeat([1, 7], 4)
    with (prod / "macro7.ply").open("wb") as fp:
        fp.write(b"ply\nformat binary_little_endian 1.0\nelement vertex 10\nproperty float x\n"
                 b"property float y\nproperty float z\nelement face 8\n"
                 b"property list uchar int vertex_indices\nproperty uchar red\n"
                 b"property uchar green\nproperty uchar blue\nend_header\n")
        fp.write(v.astype("<f4").tobytes())
        for face, label in zip(f, labels):
            fp.write(bytes([3]) + face.tobytes() + bytes(palette[label]))
    np.savez(prod / "faces.npz", label_id=labels, evidence_type=np.ones(8, int),
             vehicle_candidate_id=(labels == 7).astype(int), building_instance_id=np.zeros(8, int),
             source_f_sha1=hashlib.sha1(f.tobytes()).hexdigest(), source_face_count=8,
             matrix=np.eye(4), classes=classes[1:], vocab_sha256="vocab")
    np.savez(bodies / "cores.npz", candidate=(labels == 1).astype(int))
    table = root / "A.csv"
    table.write_text("global_index,flight,relative_path,filename,split,region\n"
                     "1,f,f/a.jpg,a.jpg,train,A\n2,f,f/b.jpg,b.jpg,train,A\n")
    index = dict(frames=2, table_sha256=sha(table), config_sha256="cfg",
                 vocab_sha256="vocab", receipts={})
    poses = dict(K=[60, 60, 50, 50, 0, 0, 0, 0], wh=[100, 100], frames={})
    for gi, name, x in [(1, "a.jpg", -1), (2, "b.jpg", 1)]:
        poses["frames"][name] = dict(C=[x, 0, 0], R_wc=np.eye(3).tolist(),
                                     global_index=gi, split="train")
        common = dict(global_index=gi, image="f/" + name, source_sha256="src",
                      vocab_sha256="vocab", config_sha256="cfg")
        key = f"seg_{gi}"
        prefix = seg / "A" / key
        np.savez(prefix.with_suffix(".npz"), **common, classes=classes[1:],
                 label_map=np.ones((50, 50), "u1"), score_map=np.full((50, 50), 0.42, "f2"))
        jf = put(prefix.with_suffix(".json"), **common, boxes=1, box_labels=["building"],
                 box_scores=[0.42], box_xyxy=[[1, 1, 99, 99]], source_wh=[100, 100],
                 model_wh=[100, 100], label_wh=[50, 50], mask_quality=[{
                     "class": "building", "score": 0.42, "cap_ok": True,
                     "truncated": False, "sam_predicted_iou": 0.92}])
        index["receipts"][key] = put(prefix.with_suffix(".done.json"), **common,
                                     status="complete", json_sha256=jf,
                                     npz_sha256=sha(prefix.with_suffix(".npz")))
    put(root / "poses.json", A=poses)
    binding = dict(frame_index=put(seg / "index.json", **index))
    catalog = dict(binding=binding, sha256=sha(bodies / "cores.npz"), candidates=[
        dict(core=1, building=None, gate="reject:small", faces=4)])
    put(root / "bodies2/catalog.json", **catalog)
    put(prod / "manifest.json", vertices=10, faces=8, classes=classes, palette=palette,
        frame="terra_local_metric (poses_local.json)", unit="m", up="z", binding=binding,
        source_to_local=np.eye(4).tolist(),
        inputs={"bodies/catalog.json": put(bodies / "catalog.json", **catalog)},
        outputs={p: sha(prod / p) for p in ["macro7.ply", "faces.npz"]})
    return table


def test_complete_train_audit_keeps_occluded_and_rejected(tmp_path):
    isolated(_check_train, tmp_path)


def _check_train(tmp_path):
    monkeypatch = pytest.MonkeyPatch()
    from scratch.m3.qa import instance_tracks as tr

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "pipeline"))
    table = scene_inputs(tmp_path)
    out = tmp_path / "out"
    tr.run(tmp_path, table, tmp_path / "poses.json", out)
    report = json.loads((out / "summary.json").read_text())
    assert report["frames"] == 2
    a, b = report["rows"]
    assert (a["code"], a["track_views"], a["gate"]) == ("C01", 2, "reject:small")
    assert (b["code"], b["in_frame_views"], b["visible_views"]) == ("V001", 2, 0)
    assert b["flags"] == ["unconfirmed"]
    with pytest.raises(FileExistsError):
        tr.run(tmp_path, table, tmp_path / "poses.json", out)
    (tmp_path / "semantic/verified_seg/A/seg_1.json").write_text("{}")
    with pytest.raises(ValueError, match="payload"):
        tr.run(tmp_path, table, tmp_path / "poses.json", tmp_path / "bad")
    assert not (tmp_path / "bad/summary.json").exists()
    table.write_text(table.read_text().replace("train", "test"))
    with pytest.raises(ValueError, match="unbound source views"):
        tr.run(tmp_path, table, tmp_path / "poses.json", tmp_path / "heldout")
