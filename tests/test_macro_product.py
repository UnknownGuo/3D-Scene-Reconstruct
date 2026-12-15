import numpy as np
import pytest

from scratch.m3.refine.macro_product import provenance


def known():
    data = dict(
        source_label_id=np.array([7, 2, 2, 4, 5, 4, 2]),
        source_evidence_type=np.ones(7),
        roof_inferred=np.array([0, 1, 0, 0, 0, 0, 0], bool),
        roof_abstained=np.array([0, 0, 1, 0, 0, 0, 0], bool),
        label_id=np.array([7, 1, 0, 4, 5, 4, 2]),
        building_instance_id=np.array([0, 4, 0, 0, 0, 0, 0]),
        vehicle_instance_id=np.array([1, 0, 0, 0, 0, 0, 0]),
    )
    earlier = dict(
        label_id=np.array([7, 1, 0, 3, 5, 4, 2]),
        evidence_type=np.array([1, 2, 0, 2, 1, 1, 1]),
    )
    updated = dict(
        label_id=np.array([7, 1, 0, 3, 3, 1, 0]),
        evidence_type=np.array([1, 2, 0, 2, 2, 2, 0]),
        changed_faces=np.arange(4, 7),
    )
    return data, earlier, updated


def test_explicit_reasons_and_protected_objects():
    a, b, c = known()
    assert provenance(a, b, c).tolist() == list(range(7))
    c["evidence_type"][4] = 1
    with pytest.raises(ValueError):
        provenance(a, b, c)
    a, b, c = known()
    a["vehicle_instance_id"][2] = 5
    with pytest.raises(ValueError):
        provenance(a, b, c)


def test_edits_cannot_disappear():
    a, b, c = known()
    c["changed_faces"] = np.array([4, 5])
    with pytest.raises(ValueError):
        provenance(a, b, c)
    a, b, c = known()
    c["label_id"][4] = 7
    with pytest.raises(ValueError):
        provenance(a, b, c)
    a, b, c = known()
    c["changed_faces"] = np.arange(3, 7)
    with pytest.raises(ValueError):
        provenance(a, b, c)


@pytest.mark.parametrize("coarse", [True, False])
def test_catalog_scope_and_stale_inputs(tmp_path, coarse):
    import json
    from scratch.m3.refine.macro_product import catalogs, digest

    bodies = tmp_path / "bodies"
    bodies.mkdir()
    cores = bodies / "cores.npz"
    cores.write_bytes(b"bound")
    (bodies / "catalog.json").write_text(
        json.dumps(dict(binding="b", sha256=digest(cores), summary={"accepted": 2}))
    )

    def check():
        return catalogs(tmp_path, "b", "p", coarse)

    if coarse:
        assert check() == ({"accepted": 2}, None, ())
    else:
        with pytest.raises(FileNotFoundError):
            check()
    columns = tmp_path / "columns"
    columns.mkdir()
    col = columns / "columns.json"
    col.write_text(json.dumps({"patch": "p"}))
    trees = tmp_path / "trees"
    trees.mkdir()
    (trees / "units").write_bytes(b"unit")
    (trees / "catalog.json").write_text(
        json.dumps(
            dict(
                columns=digest(col),
                outputs={"units": digest(trees / "units")},
                summary={"candidates": 3},
            )
        )
    )
    if coarse:
        assert check() == ({"accepted": 2}, None, ())
    else:
        assert check() == (
            {"accepted": 2},
            {"candidates": 3},
            ("trees/catalog.json", "columns/columns.json"),
        )
        (trees / "units").write_bytes(b"drift")
        with pytest.raises(ValueError, match="crown"):
            check()
    cores.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="structure"):
        check()
