import json
from pathlib import Path
import xml.etree.ElementTree as xml
import numpy as np
import pytest

from scratch.m3.rf.layers import LAYERS, partition, variants, write_xml, compact


def config():
    return json.loads(
        (
            Path(__file__).resolve().parents[1] / "scratch/m3/rf/scene_spec.json"
        ).read_text()
    )


def test_assign_every_face_once_and_keep_unknown_separate():
    lab = np.array([1, 1, 2, 3, 3, 4, 5, 6, 7, 0, 0, 0])
    up = np.array([1.0, 0.1, 1.0, 0.2, 0.8, 1.0, 1.0, 1.0, 0.1, 0.8, 0.1, 0.5])
    wood = np.arange(len(lab)) == 4
    near = np.arange(len(lab)) == 11
    m = partition(lab, up, near * 5.0, wood, near, config())
    assert list(m) == list(LAYERS)
    for i, key in enumerate(m):
        assert np.flatnonzero(m[key]).tolist() == [i]
    with pytest.raises(ValueError):
        partition(lab, up, near * 5.0, near, wood, config())


def test_only_specified_layer_can_change_in_controls():
    opts = config()
    registry = {**LAYERS, "coarse_crown": "wood", "inferred_ground": "ground"}
    base = variants(LAYERS, registry, {})
    cases = {k: variants(LAYERS, registry, c) for k, c in opts["scenarios"].items()}
    assert (
        len(cases["no_vehicle"]) == len(base) - 1
        and "vehicle" not in cases["no_vehicle"]
    )
    assert cases["simple_crown"]["crown"]["layer"] == "coarse_crown"
    assert cases["glass"]["facade"]["material"] == "glass"
    assert cases["glass"]["building"] == base["building"]
    assert set(base) - set(cases["open_unknown"]) == {
        "unknown_low",
        "unknown_high",
        "unknown_near_crown",
    }
    assert set(cases["understory"]) - set(base) == {"inferred_ground"}
    assert not set(base) & {"coarse_crown", "inferred_ground"}
    with pytest.raises(ValueError):
        variants(LAYERS, registry, {"drop": ["ghost"]})
    with pytest.raises(ValueError):
        variants(LAYERS, registry, {"replace": {"crown": "woody"}})


def test_xml_contains_thickness_and_own_material(tmp_path):
    cfg = config()
    registry = {k: dict(file=f"meshes/{k}.ply", faces=1) for k in LAYERS}
    plan = variants(LAYERS, registry, {})
    p = tmp_path / "base.xml"
    row = write_xml(p, registry, cfg["materials"], plan)
    root = xml.parse(p)
    assert len(root.findall("shape")) == row["faces"] == len(LAYERS)
    for layer, key in LAYERS.items():
        mat = root.find(f"shape[@id='sm_{layer}']/bsdf")
        assert mat.attrib["id"] == "mat-slot_" + layer
        assert (
            float(mat.find('float[@name="thickness"]').attrib["value"])
            == cfg["materials"][key]["thickness_m"]
        )
    v = np.eye(3)
    f = np.array([[2, 0, 1]])
    local, tri = compact(v, f)
    assert np.array_equal(local[tri], v[f])
