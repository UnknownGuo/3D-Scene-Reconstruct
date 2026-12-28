"""Check the welded Sionna API, coordinate transforms and in-memory family removal.

Usage: python -I smoke.py <candidate>/rt <report.json>
This optional check does not run the propagation path solver.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np


def _check(ok, reason):
    if not ok:
        raise ValueError(reason)


def _source_api():
    """Import only the reader installed beside this script, never from a scene."""
    source = Path(__file__).resolve().parent
    if __package__:
        from . import scene_tools as api
    else:
        # Python -I omits the script directory from the import path.
        sys.path.insert(0, str(source))
        try:
            import scene_tools as api
        finally:
            sys.path.pop(0)
    _check(api.HERE == source, "unexpected source path")
    return api


def _roundtrip(api, folder, point):
    geo = folder / "geo_transform.json"
    xyz = api.to_local(*api.from_local(*point, source=geo), source=geo)
    enu = api.enu_to_local(*api.to_enu(*point, source=geo), source=geo)
    error = max(float(np.linalg.norm(xyz - point)), float(np.linalg.norm(enu - point)))
    _check(error < 0.001, "coordinates")
    return error


def _families(api, folder, entities):
    roots = {i: row["kind"] for i, row in entities.items() if not row["meta"].get("parent")}
    selected = []
    for kind in ("vehicle", "bridge"):
        first = next((i for i, value in roots.items() if value == kind), None)
        if first:
            selected.append(first)
    if not selected:
        # Prefer an existing canopy test. Buildings are also removable in treeless scenes.
        candidates = [key for key, kind in roots.items() if kind != "terrain"]
        if candidates:
            first = next((key for key in candidates if roots[key] == "canopy"), candidates[0])
            selected.append(first)
        else:
            _check(all(row["kind"] == "terrain" for row in entities.values()), "no removable root")

    removed = set()
    for key in selected:
        family = set(api.assembly(key, directory=folder))
        own = set(api.components(key, directory=folder))
        _check(own and own <= family and not (removed & family), "empty or overlapping family")
        if roots[key] in ("vehicle", "bridge"):
            _check(len(family) >= 3, roots[key] + " parts")
        removed.update(family)
    return selected, removed


def run(folder, report, *, frequency_hz=3.5e9, ablation_hz=4.9e9, point_m=(4.511, -2.43, 1.953)):
    """Run both loads against the supplied rt/ data and record successful checks."""
    folder = Path(folder).resolve()
    api = _source_api()
    point = np.asarray(point_m, dtype=float)
    _check(point.shape == (3,) and np.isfinite(point).all(), "expected finite local XYZ")
    _check(
        all(math.isfinite(f) and f > 0 for f in (frequency_hz, ablation_hz))
        and frequency_hz != ablation_hz,
        "expected two distinct positive frequencies",
    )
    manifest = api.info(folder)
    options = api.solver_options(folder)
    _check(
        manifest["mode"] == "welded" and not options["edge_diffraction"], "filter or material-split"
    )
    objects = manifest["objects"]
    _check(objects, "empty scene")
    names = {item["id"] for item in objects}
    scene = api.load(folder, frequency_hz=frequency_hz)
    _check(set(scene.objects) == names, "filter or material-split")
    error = _roundtrip(api, folder, point)
    for item in (objects[0], objects[-1]):
        _check(len(api.groups(item["id"], directory=folder)) == item["faces"], "attribute offsets")
    picked, family = _families(api, folder, manifest["entities"])
    _check(family <= names and bool(picked) == bool(family), "invalid removal")
    del scene

    changed = api.load(folder, frequency_hz=ablation_hz, exclude=picked)
    actual = float(np.asarray(changed.frequency).flat[0])
    _check(
        set(changed.objects) == names - family and abs(actual - ablation_hz) < 1024,
        "ablation or frequency",
    )
    record = {
        "site": manifest["site"],
        "stage": manifest["stage"],
        "objects": len(names),
        "family_removal": "PASS" if picked else "N/A",
        "removed": sorted(family),
        "originals": picked,
        "remaining": len(changed.objects),
        "roundtrip_m": error,
        "welded": True,
        "passed": True,
        "parameters": {
            "frequency_hz": frequency_hz,
            "ablation_hz": ablation_hz,
            "point_m": point.tolist(),
            "solver_options": options,
        },
    }
    report = Path(report)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(record, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__, argument_default=argparse.SUPPRESS)
    parser.add_argument("folder", type=Path, help="Welded rt/ directory")
    parser.add_argument("report", type=Path)
    parser.add_argument("--frequency-hz", type=float)
    parser.add_argument("--ablation-hz", type=float)
    parser.add_argument("--point-m", nargs=3, type=float, metavar=("X", "Y", "Z"))
    print(run(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
