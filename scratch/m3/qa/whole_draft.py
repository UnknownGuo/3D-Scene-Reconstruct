"""Bind the older whole-region mesh as an explicitly separate browsing draft.

Do not mix this with the later donor-isolated dense run or promote any
of these IDs to the final inventory. No current or future voting input.
"""

import argparse
from pathlib import Path
import hashlib
import numpy as np

from scratch.m3.qa import scene_bundle, instance_scene
from scratch.m3.refine.macro_product import ply
from scratch.m3.rf.solve import publish, load_json
from scratch.m3.train_workspace import digest


def run(root, out):
    path = root / "mesh_manifest.json"
    folder = root / "codex"
    source = scene_bundle.read(path, folder)
    for name, sha in load_json(folder / "complete.json")["outputs"].items():
        if digest(folder / name) != sha:
            raise ValueError("incomplete draft")
    if source.entry["provenance"]["region"] != "fullA":
        raise ValueError("not a full-A draft")
    q = source.data
    values = dict(
        label_id=q["label_id"],
        evidence_type=q["evidence_type"],
        building_instance_id=q["building_instance_id"],
        vehicle_candidate_id=q["vehicle_instance_id"],
        source_f_sha1=np.array(
            [hashlib.sha1(source.f.astype("<i4").tobytes()).hexdigest()]
        ),
    )
    instance_scene.grouping(values)
    d = out / "product"
    d.mkdir(parents=True, exist_ok=False)
    pal = source.table.palette()
    ply(d / "macro7.ply", source, pal[values["label_id"]])
    np.savez_compressed(d / "faces.npz", **values)
    m = dict(
        phase="layout_draft_only",
        code=digest(Path(__file__)),
        binding=source.binding,
        provenance=source.entry["provenance"],
        faces=len(source.f),
        vertices=len(source.v),
        classes=["unknown", *source.table.classes],
        palette=pal.tolist(),
        outputs={k: digest(d / k) for k in ("macro7.ply", "faces.npz")},
        note="Historical COLMAP mesh, not the donor-isolated production scene. Training references alone do not verify source-view separation.",
    )
    publish(d / "manifest.json", m)
    v, f, check, _ = instance_scene.load_product(out)
    if (
        not np.array_equal(source.v, v)
        or not np.array_equal(source.f, f)
        or any(not np.array_equal(values[k], a) for k, a in check.items())
    ):
        raise ValueError("draft geometry or ID drift")
    print(m["phase"], len(f), source.binding["manifest"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    run(**vars(p.parse_args()))
