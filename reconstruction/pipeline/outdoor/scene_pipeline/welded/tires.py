"""Inspect the physical triangle meshes that were actually serialized for RT."""
from .rtmodel import readmesh
from ..clearance import BLOCK, measure


def from_welded(rt, manifest):
    vehicles = {}
    for item in manifest["objects"]:
        if item["kind"] != "vehicle":
            continue
        key = item["entity"]
        meta = manifest["entities"][key]["meta"]
        car = meta.get("parent") or meta.get("assembly") or meta.get("body_id") or key
        wheels = vehicles.setdefault(car, {})
        # Rubber alone can also mean a track. Unnamed components stay unverified.
        if meta.get("part") == "wheel":
            v, f = readmesh(rt / item["mesh"])
            wheels[key] = v[f]

    def blocks():
        for item in manifest["objects"]:
            if item["kind"] != "terrain" or item["material"] == "water":
                continue
            v, f = readmesh(rt / item["mesh"])
            for i in range(0, len(f), BLOCK):
                yield v[f[i:i + BLOCK]]

    return measure(vehicles, blocks())
