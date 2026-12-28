"""Local package quick start for sionna-rt 2.2. Run inside the RT directory or import this module."""

import json
from pathlib import Path

import numpy as np

if __package__:
    from .geo import enu_to_local, from_local, to_enu, to_local
    from .rtmodel import FACETS, frequency_params, frequency_hz as resolve_frequency, valid_solver_options
else:
    # In a standalone rt/ package these modules live next to this script.
    import sys

    if __name__ == "__main__":
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    from geo import enu_to_local, from_local, to_enu, to_local
    from rtmodel import FACETS, frequency_params, frequency_hz as resolve_frequency, valid_solver_options


__all__ = [
    "assembly",
    "components",
    "enu_to_local",
    "from_local",
    "groups",
    "info",
    "load",
    "solver_options",
    "to_enu",
    "to_local",
]

HERE = Path(__file__).resolve().parent


def info(path=None):
    return json.loads((Path(path or HERE) / "manifest.json").read_text(encoding="utf8"))


def _validate_components(meta):
    """Each physical ID belongs to exactly one nonempty logical entity."""
    by_owner = {key: set() for key in meta["entities"]}
    seen = set()
    for row in meta["objects"]:
        name, owner = row["id"], row["entity"]
        if name in seen or owner not in by_owner:
            raise ValueError("duplicate or unowned shape")
        by_owner[owner].add(name)
        seen.add(name)
    for owner, names in by_owner.items():
        children = meta["entities"][owner].get("children")
        if not names or not isinstance(children, list) or len(children) != len(names) or set(children) != names:
            raise ValueError("inconsistent components for " + owner)


def load(directory=None, frequency_hz=None, *, exclude=()):
    """Configured radio properties from materials.json overwrite the XML defaults at load time."""
    d = Path(directory or HERE).resolve()
    meta = info(d)
    cfg = json.loads((d / "materials.json").read_text(encoding="utf8"))
    f = resolve_frequency(cfg, frequency_hz)
    _validate_components(meta)
    from sionna.rt import load_scene

    scene = load_scene(str(d / meta["scene"]), merge_shapes=False)
    scene.frequency = f
    for name in {row["material"] for row in meta["objects"]}:
        bsdf = scene.radio_materials["field_" + name]
        for k, val in frequency_params(cfg, name, f).items():
            setattr(bsdf, k, val)
    if set(scene.objects) != {r["id"] for r in meta["objects"]}:
        raise ValueError("Object registration mismatch")
    if isinstance(exclude, str):
        exclude = (exclude,)
    names = set()
    for identifier in exclude:
        names.update(_family(meta, identifier))
    if names:
        original = set(scene.objects)
        scene.edit(remove=sorted(names))
        if set(scene.objects) != original - names:
            raise ValueError("In-memory ablation changed additional IDs")
    return scene


def _family(meta, object_id):
    if object_id not in meta["entities"]:
        raise KeyError(object_id)
    ids = {object_id}
    changed = True
    while changed:
        before = len(ids)
        for key, data in meta["entities"].items():
            link = data["meta"]
            if link.get("parent") in ids or link.get("assembly") in ids:
                ids.add(key)
        changed = len(ids) > before
    return sorted({k for name in ids for k in meta["entities"][name]["children"]})


def assembly(object_id, directory=None):
    """Expand a body, crown or bridge into the shapes of all of its physical parts."""
    meta = info(directory)
    _validate_components(meta)
    return _family(meta, object_id)


def components(object_id, directory=None):
    m = info(directory)
    _validate_components(m)
    if object_id not in m["entities"]:
        raise KeyError(object_id)
    return m["entities"][object_id]["children"]


def groups(object_id, directory=None):
    d = Path(directory or HERE)
    m = info(d)
    it = next(r for r in m["objects"] if r["id"] == object_id)
    return np.memmap(
        d / m["face_labels"],
        mode="r",
        dtype=FACETS,
        offset=it["face_start"] * FACETS.itemsize,
        shape=(it["faces"],),
    )


def solver_options(directory=None):
    options = info(directory)["solver_options"]
    if not valid_solver_options(options):
        raise ValueError("invalid path solver options")
    return options.copy()


if __name__ == "__main__":
    s = load()
    print("Loaded", len(s.objects), "objects with", len(s.radio_materials), "radio materials.")
    print("PathSolver options", solver_options())
