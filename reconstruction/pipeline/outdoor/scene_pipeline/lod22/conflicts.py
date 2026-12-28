"""Use XY bounds for lookup and double/single precision solid intersections for admission."""

import manifold3d as mf
import numpy as np
import shapely as sh

from coreio import require


def _solid(obj, single):
    v = obj["v"].astype("<f4") if single else obj["v"]
    mesh = mf.Mesh64(
        vert_properties=np.ascontiguousarray(v, "d"), tri_verts=np.ascontiguousarray(obj["f"], "u8")
    )
    body = mf.Manifold(mesh)
    require(body.status() == mf.Error.NoError and not body.is_empty(), "intersection kernel input")
    return body


def pair(a, b, *, subtract=None):
    volumes = {}
    for key, single in (("volume_m3", False), ("float32_m3", True)):
        contact = _solid(a, single) ^ _solid(b, single)
        require(contact.status() == mf.Error.NoError, "intersection kernel")
        if subtract is not None and not contact.is_empty():
            # Test newly occupied obstacle volume, not net change in the overlap.
            contact = contact - _solid(subtract, single)
        volume = contact.volume()
        require(contact.status() == mf.Error.NoError and np.isfinite(volume), "intersection kernel")
        volumes[key] = float(volume)
    # Product builder overlap.py. These tolerances are independent of building/site identity.
    tolerance = 1e-8
    return dict(
        a=a["oid"],
        b=b["oid"],
        **volumes,
        positive=max(volumes.values()) > tolerance,
        tolerance_m3=tolerance,
    )


class Contacts:
    def __init__(self, objects):
        self.objects = objects
        self.keys = sorted(objects)
        self.z = {}
        boxes = []
        for key in self.keys:
            v = objects[key]["v"]
            low, high = v.min(0), v.max(0)
            self.z[key] = (low[2], high[2])
            boxes.append(sh.box(*low[:2], *high[:2]))
        self.tree = sh.STRtree(boxes)

    def _nearby(self, obj):
        v = obj["v"]
        low, high = v.min(0) - 0.0001, v.max(0) + 0.0001
        for i in sorted(self.tree.query(sh.box(*low[:2], *high[:2]))):
            key = self.keys[i]
            a, b = self.z[key]
            if obj["oid"] != key and low[2] <= b and high[2] >= a:
                yield key

    def check(self, obj=None, *, subtract=None):
        require(subtract is None or (obj is not None and obj["oid"] == subtract["oid"]),
                "contact baseline must match the candidate")
        active = [obj] if obj is not None else [self.objects[k] for k in self.keys]
        hits = []
        count = 0
        for first in active:
            for key in self._nearby(first):
                if obj is None and key >= first["oid"]:
                    continue
                count += 1
                item = pair(first, self.objects[key], subtract=subtract)
                if item["positive"]:
                    hits.append(item)
        return dict(n_scene=len(self.keys), checked_pairs=count, intersections=hits)


def replay(baseline, picks):
    """Reject both sides of concurrent intrusions, then verify every retained replacement."""
    active = {**baseline, **picks}
    simultaneous = Contacts(active).check()
    rejected = {
        item[key]
        for item in simultaneous["intersections"]
        for key in ("a", "b")
        if item[key] in picks
    }
    for key in rejected:
        active[key] = baseline[key]
    post = Contacts(active).check() if rejected else simultaneous
    accepted = picks.keys() - rejected
    require(
        not any({hit["a"], hit["b"]} & accepted for hit in post["intersections"]),
        "post-swap collision",
    )
    return rejected, simultaneous, post
