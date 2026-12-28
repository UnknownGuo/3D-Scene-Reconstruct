"""Verify an assembled revision against the parent scene, flight and viewer."""

from pathlib import Path

from coreio import fingerprint, load, outputs_match, require, sha

from .contracts import STRUCTURE_OUTPUTS
from .receipts import successful


def check_handover(root, revision, path_for):
    m = load(root / "instance.json")
    require(m["revision"] == revision(), "new source revision, start a separate batch")
    receipt = load(root / "timeline/structure.json")
    require(successful(receipt.get("execution")), "failed structure stage")
    require(outputs_match(root, receipt.get("sha"), STRUCTURE_OUTPUTS), "scene changed")
    run = load(root / "structure.json")
    src = load(root / "source.json")
    require(
        src["key"] == m["site"]
        and src["root"] == m["images"]
        and fingerprint(src["files"]) == src["digest"] == run["source"],
        "image mismatch",
    )
    expected = path_for(m["site"], m["pilot"])
    grade = path_for(m["site"], m["floor"])
    require(
        load(expected / "source.json") == src == load(grade / "source.json"),
        "upstream flight changed",
    )
    require(
        run["parent"] == grade.name and sha(grade / "assembly/Scene.blend") == run["old_scene"],
        "upstream scene changed",
    )
    if run["applied"]:
        for n, f in [
            ("inventory.json", "output_inventory"),
            ("land.npz", "ground"),
            ("section_evidence.npz", "demotion_map"),
        ]:
            require(sha(root / "assembly" / n) == run[f], "invalid structure " + f)
    else:
        require(
            (root / "assembly").resolve() == (grade / "assembly").resolve(),
            "incorrect no-edit handover",
        )
    raw = Path(src["root"])
    names = {t["rel_path"]: t["sha256"] for t in src["files"]}
    paths = [f for f in raw.rglob("*") if f.suffix.lower() in (".jpeg", ".jpg") and f.is_file()]
    require(set(str(f.relative_to(raw)) for f in paths) == set(names), "photo list changed")
    for f in paths:
        require(
            f == f.resolve() and sha(f) == names[str(f.relative_to(raw))], "photo changed " + str(f)
        )
    view = root / "timeline/browse.json"
    if view.exists():
        viewer = load(view)
        require(successful(viewer.get("execution")), "failed viewer stage")
        require(outputs_match(root, viewer.get("sha"), ["Browse.html"]), "viewer changed")
