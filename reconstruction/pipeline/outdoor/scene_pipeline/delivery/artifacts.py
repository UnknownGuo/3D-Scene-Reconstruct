"""Metadata exchanged by the assembly writer and reopened scene."""

import hashlib
import json

import numpy as np


EVIDENCE_FILES = (
    "inventory.json",
    "land.npz",
    "solids.npz",
    "domain.json",
    "water.json",
    "vehicle_audit.json",
    "evidence.json",
    "camera.json",
    "facades.json",
    "materials.json",
    "materials.npz",
    "coarse.json",
)


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def read(f):
    return json.loads(f.read_text())


def set_metadata(scene, site, batch, path, pipeline):
    xmin, xmax, ymin, ymax = read(path / "domain.json")["extent"]
    alignment = read(path.parent / "alignment.json")
    geo = alignment["projection"]
    scene.name = site + " · Outdoor"
    scene["site"] = site
    scene["status"] = "DEVELOPMENT ONLY • 未验收"
    scene["local_to_flight_translation_m"] = [float(xmin), float(ymin), 0.0]
    scene["flight_to_local_translation_m"] = [float(-xmin), float(-ymin), 0.0]
    scene["axis"] = "X east | Y north | Z up | m"
    scene["vertical"] = geo["source"] + " " + geo["alt"] + "; no external vertical check"
    scene["local_rect_m"] = [float(t) for t in (xmin, xmax, ymin, ymax)]
    scene["geographic_origin"] = geo["latlon"]
    scene["projection_json"] = json.dumps(geo)
    scene["sfm_to_flight_sim3"] = json.dumps(alignment["transform"])
    scene["source_digest"] = alignment["source"]
    scene["evidence_path"] = str(path.relative_to(pipeline)) + "/"
    scene["evidence_sha256"] = json.dumps(
        {name: digest(path / name) for name in EVIDENCE_FILES if (path / name).exists()}
    )
    framing = read(path / "camera.json")["chosen"]
    scene["overview_degrees"] = [float(framing[n]) for n in ("bearing", "elevation")]
    scene["variant"] = "Outdoor / " + batch
    scene["mode_notes"] = "浏览显示已确认存在的对象。编辑默认隐藏待核和补面。证据显示全部候选。"


def verified_inventory(scene, path):
    """Verify the saved coordinate transforms and provenance against the assembly."""
    assert scene.unit_settings.system == "METRIC" and scene.unit_settings.scale_length == 1.0
    assert np.allclose(
        np.array(scene["local_to_flight_translation_m"])
        + np.array(scene["flight_to_local_translation_m"]),
        0,
    )
    assert np.isfinite(np.array(scene["local_rect_m"])).all()
    for name, expected in json.loads(scene["evidence_sha256"]).items():
        assert digest(path / name) == expected
    alignment = read(path.parent / "alignment.json")
    assert alignment["projection"] == json.loads(scene["projection_json"])
    assert alignment["source"] == scene["source_digest"]
    assert np.allclose(json.loads(scene["sfm_to_flight_sim3"]), alignment["transform"])
    assert np.allclose(scene["geographic_origin"], alignment["projection"]["latlon"], atol=1e-5)
    inventory = {row["id"]: row for row in read(path / "inventory.json")}
    allowed = set(read(path / "domain.json")["views"])
    assert allowed == set(read(path.parent / "undistorted.json")["images"])
    assert allowed <= {
        row["name"] for row in read(path.parent / "source.json")["files"] if row["role"] == "model"
    }
    assert set(inventory) == {
        ob.name for ob in scene.objects if ob["cls"] in ("building", "vehicle", "tree")
    }
    return inventory, allowed
