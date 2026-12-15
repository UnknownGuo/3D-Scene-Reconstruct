import json
import numpy as np
import pytest

from scratch.m3.qa import class_blend as scene


def test_all_classes_distinct_even_if_their_simulation_material_is_shared():
    opt = scene.io.options()
    active = scene.classes(np.arange(8), opt)
    assert active[2] == "hard_ground" and active[4] == "grass"
    text = scene.legend(active, opt, True)
    for cid, key in active.items():
        code = opt["semantic"][cid]
        color, title = scene.STYLE[key]
        assert text.count("#" + code) == 1
        assert f"{color}  {title}  #{code}" in text
    assert "深绿  树木灌丛" in text and "浅绿  草地" in text
    assert "灰  道路与铺装" in text and "简化" in text
    assert "白  无网格  #FFFFFF" in text and "黑  未判定  #000000" in text
    assert "未出现" not in text and "材质" not in text
    assert "轻量" not in scene.legend(active, opt, False)
    partial = scene.legend(scene.classes(np.array([2, 4]), opt), opt, False)
    assert partial.count("未出现") == 6


@pytest.mark.parametrize(
    "change", ["negative", "outside", "merged", "empty", "order", "missing"]
)
def test_class_palette_fails_closed(change):
    opt = scene.io.options()
    labels = np.arange(8)
    if change == "negative":
        labels[0] = -1
    if change == "outside":
        labels[2] = 8
    if change == "merged":
        opt["semantic"][4] = opt["semantic"][2]
    if change == "empty":
        opt["empty"] = opt["semantic"][0]
    if change == "order":
        opt["class_names"].reverse()
    if change == "missing":
        opt["semantic"].pop()
    with pytest.raises(ValueError):
        scene.classes(labels, opt)


def test_export_requires_whole_area_and_current_mesh_without_rf_dependency(tmp_path):
    def write(file, value):
        p = tmp_path / file
        p.parent.mkdir(exist_ok=True)
        p.write_text(json.dumps(value))
        return scene.io.sha(p)

    q = dict(label_id=np.array([2, 4]))
    info = dict(inputs={}, unit="m", up="z", frame="local", faces=2)

    def bind(region):
        meta = dict(
            meshes=dict(A=dict(provenance=dict(region=region), target_frame="local"))
        )
        info["inputs"]["bound/mesh_manifest.json"] = write(
            "bound/mesh_manifest.json", meta
        )
        return write("product/manifest.json", info)

    with pytest.raises(ValueError):
        scene.check_product(tmp_path, q, bind("L2"))
    digest = bind("A")
    scene.check_product(tmp_path, q, digest)
    write("bound/mesh_manifest.json", {})
    with pytest.raises(ValueError):
        scene.check_product(tmp_path, q, digest)
    info["phase"] = "layout_draft_only"
    with pytest.raises(ValueError):
        scene.check_product(tmp_path, q, bind("A"))


def test_small_surfaces_retained_and_portrait_frame_fits():
    v = np.array(
        [
            [0, 0, 0],
            [0.1, 0, 0],
            [0, 0.1, 0],
            [0, 8, 1],
            [0.1, 8, 1],
            [0, 8.2, 1],
            [0, 3, 0],
            [0.1, 3, 0],
            [0, 3.1, 0],
        ],
        "f",
    )
    f = np.arange(9, dtype="i4").reshape(3, 3)
    q = dict(
        label_id=np.array([2, 6, 2]),
        evidence_type=np.ones(3, dtype=int),
        building_instance_id=np.zeros(3, dtype=int),
        vehicle_candidate_id=np.zeros(3, dtype=int),
    )
    _, cx, cy, _, w, h, *_ = scene.frame(v)
    assert h > w and np.all(np.abs(v[:, :2] - [cx, cy]) < [w / 2, h / 2])
    assert scene.simplified(v, f, q) is None
    _, (x, y, pack, ids) = scene.simplified(v, f, q, 2)
    np.testing.assert_array_equal(pack["label_id"], [2, 6])
    np.testing.assert_array_equal(x[y], v[f[ids]])
    np.testing.assert_array_equal(ids, [0, 1])
