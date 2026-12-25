"""Resolve actual crown/wall crossings by trimming offending rays. Never move or invent stems."""

import checks as audit
import numpy as np
import shapely as sh
import trimesh as tm
from contact import collide
from scene import asf, data, dump, load, mesh, shell, site


def trim_tree(k, inventory, houses):
    q = inventory[k]
    v, f = mesh(site, k)
    v = asf(v)
    hits = {h: x for h, x in houses.items() if collide(v[f], x)}
    if not hits:
        return v, f, {}
    report = dict(
        neighbours=sorted(hits),
        initial=sum(collide(v[f], t) for t in hits.values()),
        status="unresolved clash",
    )
    # Range indices come from the frozen object, not a fixed number of vertices or a scene UID.
    groups = q.get("vertex_groups", [])
    if len(groups) != 2 or groups[1][0] not in ("树冠", "crown"):
        return v, f, dict(report, cause="groups")
    a, b = groups[1][1:]
    u = v.copy()
    origin = v[groups[0][1] : groups[0][2], :2].mean(0)
    walls = np.concatenate(list(hits.values()))
    for attempt in range(36):
        j, *_ = audit.intersect(u[f], walls)
        if not len(j):
            break
        idx = np.unique(f[j])
        if idx.min() < a or idx.max() >= b:
            return v, f, dict(report, cause="stem")
        u[idx, :2] = asf(origin + 0.939 * (u[idx, :2] - origin))
    # Check all possible neighbours after moving the vertices. The supporting stem and Z are invariants.
    if any(collide(u[f], t) for t in houses.values()):
        return v, f, dict(report, cause="remaining")
    assert np.array_equal(u[:a], v[:a]) and np.array_equal(u[:, 2], v[:, 2])
    m = tm.Trimesh(u, f, process=False)
    if not m.is_volume or m.volume < 0.52 * tm.Trimesh(v, f, process=False).volume:
        return v, f, dict(report, cause="volume")

    def non_adjacent(y):
        i, j, *_ = audit.intersect(y[f], y[f], selftest=True)
        return {(int(l), int(r)) for l, r in zip(i, j) if not set(f[l]) & set(f[r])}

    # Frozen trees have a trunk embedded in the crown. No additional intersection is permitted.
    before = non_adjacent(v)
    after = non_adjacent(u)
    report.update(embedded_contacts_before=len(before), embedded_contacts_after=len(after))
    if after - before:
        return v, f, dict(report, cause="new self intersections")
    report.update(
        status="trimmed crown",
        delta_m=np.max(np.linalg.norm(u - v, axis=1)),
        edited=int((u != v).any(1).sum()),
        stem_unchanged=True,
        remaining=0,
    )
    return u, f, report


def run():
    inventory = data(site)[5]
    houses = load("buildings.json")
    b = dict(np.load("buildings.npz"))
    shapes = {
        k: np.vstack([b["view_" + i + "_v"][b["view_" + i + "_f"]] for i in r["parts"]])
        for k, r in houses.items()
    }
    # Query only possible neighbours, including overhanging eaves and open sheds.
    index = sh.STRtree(
        [sh.box(*t[:, :, :2].min((0, 1)), *t[:, :, :2].max((0, 1))) for t in shapes.values()]
    )
    keys = list(shapes)
    tree = {}
    auditlog = {}
    for k, q in inventory.items():
        if q["cls"] != "tree" or q["status"] == "candidate":
            continue
        ids = index.query(shell(site, k).envelope)
        v, f, report = trim_tree(k, inventory, {keys[i]: shapes[keys[i]] for i in sorted(ids)})
        tree[k + "_v"] = v
        tree[k + "_f"] = f
        if report:
            auditlog[k] = report
    dump("crown_edits.json", auditlog)
    np.savez_compressed("trees.npz", **tree)
    print("crown edits", auditlog)


if __name__ == "__main__":
    run()
