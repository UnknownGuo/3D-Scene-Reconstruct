"""Offline API smoke test. No sites, arrays, emitters, path solver or receiver grid are configured."""

import importlib.metadata as packages
import json
import os
import sys
from pathlib import Path

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import mitsuba as mi

mi.set_variant("llvm_ad_mono_polarized")
import drjit as dr

dr.set_thread_count(2)
import sionna.rt as rt


def run(root):
    p = json.loads((root / "manifest.json").read_text())
    sc = rt.load_scene(str((root / "scene.xml").resolve()), merge_shapes=False)
    assert not sc.transmitters and not sc.receivers
    expected = {q["name"]: q for q in p["objects"].values()}
    assert set(sc.objects) == set(expected), (len(sc.objects), len(expected))
    total = 0
    for name, d in expected.items():
        obj = sc.objects[name]
        mesh = obj.mi_mesh
        assert mesh.face_count() == d["check"]["triangles"], name
        assert mesh.vertex_count() == d["check"]["vertices"], name
        total += mesh.face_count()
        assert obj.radio_material.name == d["material_proxy"], (name, obj.radio_material.name)
        assert d["source"] in ("observed", "inferred") and d["variant"] in ("common", "core")
        if d["role"] == "vehicle":
            assert d["check"]["closed"]
        box = mesh.bbox()
        assert np.allclose(
            [list(box.min), list(box.max)], d["bounds_m"], rtol=0.0, atol=0.000025
        ), name
    report = dict(
        package=packages.version("sionna-rt"),
        mitsuba=mi.__version__,
        variant=mi.variant(),
        objects=len(expected),
        triangles=total,
        source=p["summary"]["sources"],
        merged=False,
        solver_calls=0,
        tx=0,
        rx=0,
        verified="id, material, vertices, faces, bounds",
    )
    assert total == p["summary"]["faces"]
    (root / "load_check.json").write_text(json.dumps(report, indent=1))
    print("SIONNA_OK", report)


if __name__ == "__main__":
    run(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("rt"))
