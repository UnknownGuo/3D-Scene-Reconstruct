"""Validated Outdoor batch -> immutable R5 LoD1 exchange."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from coreio import load, outputs_match, require, save, sha

from ..contact import point_summary
from ..lod22.snapshot import Inputs, resolve
from .coordinates import chart
from .readback import Render, inventory, receipts
from .solids import write_solids
from .terrain import write_terrain


def _inputs(root, site, title):
    return Inputs(
        site, title, root / "terrain", root / "base", root / "objects", root / "geo_transform.json"
    )


def _assemble(root, stage, inputs):
    hashes, run, coarse, qa = receipts(root)
    folder = root / "assembly"
    rows = load(folder / "inventory.json")
    with np.load(folder / "land.npz") as archive:
        land = {key: archive[key] for key in ("src", "w", "h", "level", "cls")}
    spec, views = chart(root, inputs.site, run, land["src"].shape)
    omitted = inventory(rows, views, coarse, qa)
    save(inputs.geo_transform, spec)
    with np.load(folder / "render.npz") as archive, np.load(folder / "solids.npz") as solids:
        render = Render(archive, qa["objects"] - omitted)
        ground, counts, n = write_terrain(inputs, land, render, coarse["height"])
        base, objects, candidates, polygons = write_solids(inputs, rows, coarse, solids, render)
        render.finish()
        triangles = len(render.xyz)
        require(n + sum(r["faces"] for r in base + objects) == triangles, "triangle ledger")
    del render, land
    counts.update(polygons)
    # Candidate vehicles do not appear in render.npz or solids.npz. Keep their
    # aggregate polygon count explicit; no estimate enters the visible denominator.
    missing = qa["faces"].get("vehicle", 0) - counts["vehicle"]
    excluded = sum(r["kind"] == "vehicle" for r in candidates)
    require(missing >= excluded if excluded else missing == 0, "candidate vehicle ledger")
    counts["vehicle"] += missing
    require(dict(+counts) == qa["faces"], "readback face denominator")
    terrain_sha = sha(ground)
    save(ground.parent / "ready.json", {"site": inputs.site, "sha256": terrain_sha, "faces": n})
    for directory, items in ((inputs.base, base), (inputs.objects, objects)):
        book = dict(site=inputs.site, terrain_sha=terrain_sha, n=len(items), objects=items)
        if directory == inputs.objects:
            book["vehicle_contacts"] = point_summary(qa)
        save(directory / inputs.site / "ready.json", book)
    snapshot = resolve(inputs)
    save(
        stage / "exchange.json",
        {
            "site": inputs.site,
            "stage": inputs.stage,
            "inputs": hashes,
            "receipts": snapshot.receipts,
            "geo_sha": snapshot.geo_sha,
            "whole": coarse["whole"],
            "visible": coarse["visible"],
            "candidates": candidates,
            "candidate_vehicle_polygons": missing,
            "triangles": triangles,
            "terrain_faces": n,
        },
    )
    require(outputs_match(root, hashes, hashes), "coarse batch changed during conversion")


def build_exchange(coarse: Path, dest: Path, site: str, title: str) -> Inputs:
    """Publish all three receipts together. Read modelling metadata, never photo paths."""
    require(not Path(dest).is_symlink(), "fresh exchange directory required")
    root, dest = Path(coarse).resolve(strict=True), Path(dest).resolve()
    require(
        not dest.exists()
        and not dest.is_relative_to(root)
        and not dest.is_relative_to((root / "assembly").resolve()),
        "fresh exchange directory required",
    )
    result = _inputs(dest, site, title)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent, prefix=".exchange-") as temporary:
        stage = Path(temporary) / "ready"
        _assemble(root, stage, _inputs(stage, site, title))
        stage.rename(dest)
    return result
