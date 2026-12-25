"""Deterministic automotive shell preparation and independent component checks."""

import os
from functools import lru_cache
from pathlib import Path

import checks as audit
import numpy as np
import trimesh as tm
from scene import asset, dump, home, job, load

root = home / "tmp"
from topology import compact, stable_faces


@lru_cache(None)
def loadraw(tag):
    a = asset(tag)
    triangles, changes = stable_faces(a["v"], a["f"])
    m, events = compact(a, triangles)
    dump(
        root / (tag + ".repair.json"), dict(changes=changes, events=events, raw=job["assets"][tag])
    )
    np.savez_compressed(root / (tag + ".rebuilt.npz"), **m)
    assert np.max(np.linalg.norm(m["v"] - a["v"][m["old_vertex"]], axis=1)) < 0.0001
    assert np.allclose(m["contacts"], a["contacts"])
    return m


import trimesh


def split(tag):
    a = loadraw(tag)
    v = a["v"]
    f = a["f"]
    n = a["names"]
    m = trimesh.Trimesh(v, f[n[f[:, 0]] == "body"], process=False)
    parts = sorted(m.split(only_watertight=False), key=lambda x: -abs(x.volume))
    assert all(x.is_watertight and x.is_winding_consistent for x in parts)
    out = {}
    meta = []
    for i, x in enumerate(parts):
        out["v%d" % i] = x.vertices.astype("f")
        out["f%d" % i] = x.faces.astype("i")
        meta.append(dict(id=i, faces=len(x.faces), volume=x.volume, area=x.area, bounds=x.bounds))
    dump(root / (tag + ".in.json"), meta)
    np.savez_compressed(root / (tag + ".in.npz"), **out)


def links(tag, ext="union"):
    a = loadraw(tag)
    m = dict(np.load(root / (tag + "." + ext + ".npz")))
    v, f, n = a["v"], a["f"], a["names"]
    V = m["v"]
    F = m["f"]
    J = np.where(n != "body")[0]
    idx = np.full(len(v), -1, "i")
    idx[J] = np.arange(len(J)) + len(V)
    # Tiny isolated closed films inside the main bounding box are template remnants.
    # Remove only jointly sub-millimetre, negligible-volume secondary components. Refuse
    # detached substantial parts instead of silently discarding an unknown structure.
    mc = tm.Trimesh(V, F, process=False)
    components = sorted(mc.split(only_watertight=False), key=lambda x: -abs(x.volume))
    removed = []
    if len(components) > 1:
        primary = components[0]
        for c in components[1:]:
            assert c.is_volume and c.volume < 1.0e-5 * primary.volume and min(c.extents) < 0.0005
            assert (c.bounds[0] >= primary.bounds[0]).all() and (
                c.bounds[1] <= primary.bounds[1]
            ).all()
            removed.append(dict(volume=float(c.volume), bounds=c.bounds, faces=len(c.faces)))
        V = np.array(primary.vertices, "f")
        F = np.array(primary.faces, "i")
        idx[J] = np.arange(len(J)) + len(V)
    dump(root / (tag + ".pruned.json"), removed)
    u = f[n[f[:, 0]] != "body"]
    assert np.min(idx[u]) >= 0
    return (
        np.vstack([V, v[J]]),
        np.vstack([F, idx[u]]),
        np.concatenate([np.array(["body"] * len(V)), n[J]]),
    )


def audit_shell(tag):
    v, f, n = links(tag, "snap")
    a = loadraw(tag)
    assert np.all(n[f] == n[f[:, 0], None])
    im = a["names"][a["f"][:, 0]] != "body"
    assert np.array_equal(v[f[n[f[:, 0]] != "body"]], a["v"][a["f"][im]])
    assert np.allclose(
        np.stack([v.min(0), v.max(0)]), np.stack([a["v"].min(0), a["v"].max(0)]), atol=1e-6
    )
    labels = [
        "body",
        "wheel-back-left",
        "wheel-back-right",
        "wheel-front-left",
        "wheel-front-right",
    ]
    assert set(n) == set(labels)
    tests = {"removed_films": load(root / (tag + ".pruned.json"))}
    for name in labels:
        m = tm.Trimesh(v, f[n[f[:, 0]] == name], process=False)
        m.remove_unreferenced_vertices()
        assert m.is_volume and m.body_count == 1 and m.area_faces.min() > 1.0e-8, (
            tag,
            name,
            m.area_faces.min(),
        )
        tests[name] = dict(
            volume=m.volume,
            triangles=len(m.faces),
            components=m.body_count,
            min_area=m.area_faces.min(),
        )
    T = v[f].astype(float)
    ii, jj, *_ = audit.intersect(T, T, selftest=True)
    assert all(set(f[i]) & set(f[j]) for i, j in zip(ii, jj)), (tag, len(ii))
    return dict(v=v, f=f, part=np.array([labels.index(a) for a in n[f[:, 0]]], "i")), tests


if __name__ == "__main__":
    import subprocess as sp

    for tag in sorted(job["assets"]):
        split(tag)
    if job["assets"]:
        sp.run(
            [
                os.environ["BLENDER"],
                "--background",
                "--factory-startup",
                "--disable-autoexec",
                "-t",
                "2",
                "--python-exit-code",
                "13",
                "--python",
                str(Path(__file__).with_name("boolean.py")),
            ],
            check=True,
        )
    store = {}
    report = {}
    for tag in sorted(job["assets"]):
        geom, report[tag] = audit_shell(tag)
        store.update({tag + "_" + k: v for k, v in geom.items()})
    np.savez_compressed("shells.npz", **store)
    dump("shells.json", report)
    print("Verified closed templates", list(report))
