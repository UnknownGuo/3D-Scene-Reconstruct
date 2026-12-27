"""Register disconnected, closed A-area components without writing any geometry."""
from pathlib import Path
from collections import Counter

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from core import P, load, req, save, sha
from exchange import EV, read
from assemble import edges
from observations import Survey, clouds

batch = Path(__file__).resolve().parents[1]


def intersects_segment(low, high, start, end):
    t0, t1 = 0.0, 1.0
    for a, d, lo, hi in zip(start, end - start, low, high):
        if abs(d) < 1e-12:
            if not lo <= a <= hi:
                return False
        else:
            a0, a1 = sorted(((lo - a) / d, (hi - a) / d))
            t0, t1 = max(t0, a0), min(t1, a1)
            if t0 > t1:
                return False
    return True


def registered_segments(path):
    result = []
    for shape, records in load(path)["objects"].items():
        for rec in records:
            for k, sample in enumerate(rec["attempts"]):
                p = sample["probe"]
                tx, center, rx = (np.asarray(p[key], dtype=float)
                                  for key in ("tx", "target", "rx"))
                targets = [center, *(np.asarray(v, dtype=float) for v in p.get("edge_xyz", []))]
                for q in targets:
                    result.extend((f"{shape}/{rec['type']}/{k}", a, b)
                                  for a, b in ((tx, q), (q, rx)))
    req(result, "missing registered A-area diagnostic links")
    return result


def run():
    frozen = P / "buildings/final4h/base/a_full"
    restored = P / "revision2/assembly/buildings/base/a_full"
    a, b = (sorted(p.name for p in directory.iterdir()) for directory in (frozen, restored))
    req(a == b and a, "rollback roster differs")
    file_hashes = {name: sha(frozen / name) for name in a}
    req(all(sha(restored / name) == code for name, code in file_hashes.items()),
        "rollback baseline byte difference")
    records = []
    for path in sorted(frozen.glob("*.npz")):
        body = read(path, coded=True)
        v = np.asarray(body["v"], dtype=np.float64)
        f = np.asarray(body["f"], dtype=np.int64)
        start = f.ravel()
        end = np.roll(f, -1, axis=1).ravel()
        g = coo_matrix((np.ones(len(start), dtype=np.uint8), (start, end)),
                       shape=(len(v), len(v))).tocsr()
        count, label = connected_components(g, directed=False)
        if count == 1:
            continue
        req((label[f] == label[f[:, :1]]).all(), f"face spans disconnected components: {path.stem}")
        main = int(np.argmax(np.bincount(label)))
        others = {i: v[label == i] for i in range(count)}
        for component, points in others.items():
            if component == main:
                continue
            face_mask = label[f[:, 0]] == component
            req(np.any(face_mask), f"disconnected vertex set: {path.stem}")
            e = edges(v, f[face_mask])
            req(all(e[key] == 0 for key in ("open_edges", "non_manifold_edges", "repeated_direction")),
                f"secondary component not closed: {path.stem}")
            low, high = points.min(0), points.max(0)
            separation = []
            for key, neighboring in others.items():
                if key != component:
                    gap = np.maximum(np.maximum(low - neighboring.max(0), neighboring.min(0) - high), 0)
                    separation.append(np.linalg.norm(gap))
            records.append(dict(id=path.stem, component=component, bbox=[low, high],
                                dimensions_m=high-low, vertices=len(points), faces=int(face_mask.sum()),
                                face_source=Counter(EV[int(x)] for x in body["evidence"][face_mask]),
                                min_aabb_gap_m=float(min(separation)),
                                nearby_cloud_points=0, inside_box_points=0,
                                geometry_action="retained_byte_identical", disposition="warning"))
    req(records, "no secondary components found")
    segments = registered_segments(P / "qa/release/probes/a_full.json")
    source_points = 0
    for patch in Survey("a_full").surfaces():
        xyz = patch.xyz
        source_points += len(xyz)
        for rec in records:
            low, high = rec["bbox"]
            near = ((xyz >= low - 1.) & (xyz <= high + 1.)).all(1)
            rec["nearby_cloud_points"] += int(near.sum())
            rec["inside_box_points"] += int(((xyz[near] >= low) & (xyz[near] <= high)).all(1).sum())
    for rec in records:
        low, high = rec["bbox"]
        rec["link_aabb_intersections"] = sorted({
            name for name, u, v in segments if intersects_segment(low, high, u, v)
        })
    n = [r["nearby_cloud_points"] for r in records]
    prior = load(P / "revision2/buildings/weld_afull.json")
    actual_counts = {b: sorted(r["nearby_cloud_points"] for r in records if r["id"] == b)
                     for b in {r["id"] for r in records}}
    earlier_counts = {b: sorted(r["support"]) for b, r in prior["buildings"].items()}
    req(actual_counts == earlier_counts, "unexpected differences from correction ledger")
    doc = dict(objects=len(actual_counts), components=len(records), source_points=source_points,
               source_cloud_sha256=clouds("a_full")[1], nearby_cloud_range=[min(n), max(n)],
               support_definition="point in component AABB expanded by 1 m on all sides",
               link_probe_sha256=sha(P / "qa/release/probes/a_full.json"), link_segments=len(segments),
               link_intersections=sum(bool(r["link_aabb_intersections"]) for r in records),
               scope="listed diagnostic segments; location support does not prove fine structure or attachment",
               geometry_files=file_hashes, rows=records)
    save(batch / "evidence/a_full_warnings.json", doc)
    print(f"{len(records)} components on {len(actual_counts)} assemblies; "
          f"nearby cloud [{min(n)}, {max(n)}]; link overlaps {doc['link_intersections']}", flush=True)


if __name__ == "__main__":
    run()
