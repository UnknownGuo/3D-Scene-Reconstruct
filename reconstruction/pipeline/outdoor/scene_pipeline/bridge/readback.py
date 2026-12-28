"""Check the immutable structure revision and account for every reopened triangle."""

from collections import Counter

import numpy as np

from coreio import load, outputs_match, require, sha

from ..contracts import STRUCTURE_OUTPUTS
from ..receipts import successful

KINDS = ("building", "tree", "vehicle")
EXTRA = (
    "timeline/structure.json",
    "alignment.json",
    "undistorted.json",
    "geometry/extent.json",
    "assembly/domain.json",
    "assembly/coarse.json",
)


def receipts(root):
    hashes = {name: sha(root / name) for name in EXTRA}
    receipt = load(root / "timeline/structure.json")
    require(successful(receipt.get("execution")), "failed structure stage")
    require(outputs_match(root, receipt.get("sha"), STRUCTURE_OUTPUTS), "structure outputs changed")
    hashes.update(receipt["sha"])
    run = load(root / "structure.json")
    if run["applied"] is True:
        name = "assembly/section_evidence.npz"
        hashes[name] = sha(root / name)
        require(
            [run["demotion_map"], run["output_inventory"], run["ground"]]
            == [hashes[name], hashes["assembly/inventory.json"], hashes["assembly/land.npz"]],
            "structure revision mismatch",
        )
    else:
        require(
            run["applied"] is False and run["old_scene"] == hashes["assembly/Scene.blend"],
            "unchanged scene mismatch",
        )
    out = root / "assembly"
    coarse = load(out / "coarse.json")
    require(
        [coarse["inventory"], coarse["height"], coarse["mesh_sha"]]
        == [
            hashes["assembly/inventory.json"],
            hashes["assembly/land.npz"],
            hashes["assembly/solids.npz"],
        ],
        "coarse hashes",
    )
    qa = load(out / "qa.json")
    require(
        qa["errors"] == []
        and qa["sha"] == hashes["assembly/Scene.blend"]
        and qa["size"] == (out / "Scene.blend").stat().st_size,
        "failed Blender readback",
    )
    return hashes, run, coarse, qa


def inventory(rows, views, coarse, qa):
    keys = set()
    whole, visible, summary = Counter(), Counter(), Counter()
    vehicles = set()
    for row in rows:
        key, kind, status = row["id"], row["cls"], row["status"]
        require(
            key not in keys
            and key != "Terrain"
            and kind in KINDS
            and status in ("main", "review", "candidate"),
            "invalid inventory row",
        )
        keys.add(key)
        refs = set(row["frames"]) | set(row.get("mask_frames", []))
        require(
            refs <= views and (status == "candidate" or len(refs) >= 2),
            "invalid view support " + key,
        )
        whole[kind] += 1
        summary[kind + "_" + status] += 1
        if status != "candidate":
            visible[kind] += 1
            if kind == "vehicle":
                vehicles.add(key)
    for field, counts in (("whole", whole), ("visible", visible)):
        require(coarse[field] == {k: counts[k] for k in KINDS}, "inventory " + field)
    require(
        dict(summary) == qa["summary"] and vehicles == qa["contact"].keys(), "readback inventory"
    )
    return sum(whole.values()) - sum(visible.values())


class Render:
    def __init__(self, archive, objects):
        self.archive = archive
        self.xyz = archive["xyz"]
        self.layer = archive["layer"]
        keys, index = archive["id"].tolist(), archive["index"]
        n = len(self.xyz)
        require(
            len(set(keys)) == len(keys) == objects
            and self.xyz.shape == (n, 3, 3)
            and n > 0
            and self.xyz.dtype == np.float32
            and index.shape == self.layer.shape == (n,)
            and index.dtype.kind in "iu"
            and self.layer.dtype.kind in "iu",
            "invalid render tables",
        )
        breaks = np.r_[0, np.flatnonzero(index[1:] != index[:-1]) + 1, n]
        require(np.array_equal(index[breaks[:-1]], np.arange(len(keys))), "invalid render index")
        self.pending = {key: slice(start, end) for key, start, end in zip(keys, breaks, breaks[1:])}
        require(len(set(archive.files)) == len(archive.files), "duplicate render field")
        self.optional = set(archive.files) - {"id", "index", "layer", "xyz", "rgb"}

    def take(self, key, layer):
        require(key in self.pending, "missing readback " + key)
        s = self.pending.pop(key)
        require(
            (self.layer[s] == layer).all() and np.isfinite(self.xyz[s]).all(),
            "invalid readback " + key,
        )
        return self.xyz[s]

    def instance(self, key):
        fields = (key + "_f", key + "_matrix")
        if not any(f in self.optional for f in fields):
            return None
        require(all(f in self.optional for f in fields), "partial instance " + key)
        self.optional.difference_update(fields)
        parts = key + "_parts"
        if parts in self.optional:
            self.optional.remove(parts)
            return self.archive[fields[0]], self.archive[fields[1]], self.archive[parts]
        return self.archive[fields[0]], self.archive[fields[1]], None

    def finish(self):
        require(not self.pending and not self.optional, "unaccounted readback")
