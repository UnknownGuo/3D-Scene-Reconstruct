"""Associate train detection proxies on unchanged, globally first-visible triangles.

Private diagnostic only. A sampled point keeps its ID in every frame; no box
index is ever compared across photos. No raw instance masks or identity truth.
"""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from itertools import combinations, product
import json
import math
from pathlib import Path

import numpy as np

from scratch.m3.qa import instance_scene, scene_bundle
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest

# Exploratory review criteria, not changes to any acceptance gate.
RULES = dict(
    building_samples=768, vehicle_samples=128, seed=1729,
    min_angle_deg=10, min_common=6, min_overlap=0.30,
    min_samples=8, min_pixels=6, min_faces=3, min_visible_share=0.20,
    min_competing_share=0.50, min_sam_iou=0.70, exclude_truncated=True,
)


def ray_scene(v, f):
    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene(nthreads=2)
    # The PLY header can end at an unaligned offset (=f is rejected by Open3D).
    scene.add_triangles(np.require(v, dtype="f4", requirements=["C", "A"]),
                        np.require(f, dtype="u4", requirements=["C", "A"]))
    return scene


def project_hits(scene, cam, points, faces):
    from scratch.m3.photo_surface import project

    uv, inside = project(points, cam)
    ids = np.flatnonzero(inside)
    if len(ids):
        delta = points[ids] - cam[2]
        rays = np.column_stack((np.broadcast_to(cam[2], delta.shape), delta))
        result = scene.cast_rays(rays.astype("f4"), nthreads=2)
        first = result["primitive_ids"].numpy()
        ids = ids[(first == faces[ids]) & np.isfinite(result["t_hit"].numpy())]
    return uv, inside, ids


def proxy(uv, source_wh, model_wh, labels, scores, boxes):
    """Intersect box with final class and winning score (not the pre-composite mask).

    gate3_segment writes float16 score_map but six decimal places in the JSON.
    Reject collisions anywhere in that class, even when only one box covers uv:
    another instance's segmentation can extend outside its detection box.
    """
    rel = uv / source_wh
    x, y = (rel * labels.shape[::-1]).astype(int).T
    u, v = (rel * model_wh).T
    lab, score = labels[y, x], scores[y, x]
    result = np.full(len(uv), -1, dtype=int)
    seen = np.zeros(len(uv), bool)
    for key, box in boxes.items():
        if not box["cap"]:
            continue
        value = box["score"]
        low, high = np.float16([value - 0.5e-6, value + 0.5e-6])
        matches = (lab == box["label"]) & ((score == low) | (score == high))
        x0, y0, x1, y1 = box["box"]
        result[matches & (u >= x0) & (u < x1) & (v >= y0) & (v < y1)] = key
        result[matches & seen & (result != -1)] = -2
        seen |= matches
    return lab, y * labels.shape[1] + x, result


@dataclass
class View:
    gi: int
    direction: np.ndarray
    visible: int
    links: dict  # strong box -> bitset of candidate-local sample IDs
    other: dict  # competing explicit class -> bitset; zero is never a negative


def angle(a, b):
    dot = float(a.direction @ b.direction)
    return math.degrees(math.acos(max(-1.0, min(1.0, dot))))


def intersection(x, y):
    common = (x & y).bit_count()
    if common < RULES["min_common"] or common < RULES["min_overlap"] * min(
        x.bit_count(), y.bit_count()
    ):
        return 0
    return common


def trace(views):
    """Keep the best direct match per detection. Don't chain through a bridge."""
    if len({v.gi for v in views}) != len(views):
        raise ValueError("duplicate frame")
    best = {}
    flags = []
    glue = change = conflict = None
    for a, b in combinations(views, 2):
        degrees = angle(a, b)
        if degrees < RULES["min_angle_deg"]:
            continue
        for pos, neg in [(a, b), (b, a)]:
            for i, label in product(pos.links, neg.other):
                n = intersection(pos.links[i], neg.other[label])
                if n > (conflict or {}).get("common", 0):
                    conflict = dict(gi=[pos.gi, neg.gi], box=i, other_label=label,
                                    common=n, angle=round(degrees, 3))
        edges = []
        for i, j in product(a.links, b.links):
            n = intersection(a.links[i], b.links[j])
            if not n:
                continue
            link = dict(gi=[a.gi, b.gi], box=[i, j], common=n, angle=round(degrees, 3))
            edges.append((i, j, n))
            for key in [(a.gi, i), (b.gi, j)]:
                if key not in best or n > best[key]["common"]:
                    best[key] = link
        for (i, j, n), (k, m, s) in combinations(edges, 2):
            witness = dict(gi=[a.gi, b.gi], boxes=[[i, j], [k, m]],
                           common=min(n, s), angle=round(degrees, 3))
            if i != k and j != m:
                # Require two distinct, mutually preferred subgroups.
                cross = max((a.links[i] & b.links[m]).bit_count(),
                            (a.links[k] & b.links[j]).bit_count())
                if min(n, s) > max(cross, (glue or {}).get("common", 0)):
                    glue = witness
            elif min(len(a.links), len(b.links)) == 1:
                if min(n, s) > (change or {}).get("common", 0):
                    change = witness
    if glue:
        flags.append("glue_suspect")
    if change or conflict:
        flags.append("inconsistent")
    if not best:
        flags.append("unconfirmed")
    return dict(
        flags=flags,
        track_views=len({key[0] for key in best}),
        best_link=max(best.values(), key=lambda x: x["common"], default=None),
        glue=glue,
        partition_change=change,
        class_conflict=conflict,
        matches=list({(*x["gi"], *x["box"]): x for x in best.values()}.values()),
    )


def majority(view):
    return next((i for i, m in view.links.items() if 2 * m.bit_count() > view.visible), None)


def pair_witness(frames):
    """Require the same visible subsets in *both* candidates, not just box IDs."""
    best = None
    for (a, b, i, j), (c, d, k, m) in frames:
        degrees = min(angle(a, c), angle(b, d))
        if degrees < RULES["min_angle_deg"]:
            continue
        n = intersection(a.links[i], c.links[k])
        s = intersection(b.links[j], d.links[m])
        if min(n, s) > (best or {}).get("common", 0):
            best = dict(gi=[a.gi, c.gi], boxes=[[i, j], [k, m]],
                        common=min(n, s), angle=round(degrees, 3))
    return best


def review_pairs(views):
    by_box = defaultdict(list)
    lookup = {}
    for code, seq in views.items():
        lookup[code] = {v.gi: v for v in seq if v.links}
        for v in seq:
            for key in v.links:
                by_box[v.gi, key].append(code)
    pairs = {p for codes in by_box.values() for p in combinations(sorted(codes), 2)}
    rows = []
    for x, y in sorted(pairs):
        common = sorted(lookup[x].keys() & lookup[y].keys())
        shared, same, different = [], [], []
        for gi in common:
            a, b = lookup[x][gi], lookup[y][gi]
            both = sorted(a.links.keys() & b.links.keys())
            if both:
                shared.append([gi, both])
            i, j = majority(a), majority(b)
            if i is not None and j is not None:
                (same if i == j else different).append((a, b, i, j))
        rows.append(dict(
            codes=[x, y], co_linked=len(common), shared=len(shared),
            shared_gi_boxes=shared, shared_majority=len(same), separate=len(different),
            split=pair_witness(combinations(same, 2)),
            contradiction=pair_witness(product(same, different)),
        ))
    return rows


def bits(ids):
    return sum(1 << i for i in ids.tolist())


def observe(gi, direction, target, ids, faces, lab, pix, owners, boxes):
    """One candidate in one frame. Denominator includes all its visible samples."""
    links, other, evidence = {}, {}, []
    hist = np.bincount(lab, minlength=8)

    def support(mask, share):
        n = int(mask.sum())
        px, nf = len(np.unique(pix[mask])), len(np.unique(faces[mask]))
        ok = (n >= max(RULES["min_samples"], share * len(ids))
              and px >= RULES["min_pixels"] and nf >= RULES["min_faces"])
        return ok, dict(hits=n, pixels=px, faces=nf)

    for label in np.flatnonzero(hist).tolist():
        if label not in (0, target) and hist[label] >= RULES["min_samples"]:
            mask = lab == label
            if support(mask, RULES["min_competing_share"])[0]:
                other[label] = bits(ids[mask])
    for key in np.unique(owners[(owners >= 0) & (lab == target)]).tolist():
        box = boxes[key]
        mask = (owners == key) & (lab == target)
        ok, stats = support(mask, RULES["min_visible_share"])
        quality = (box["cap"] and box["sam"] >= RULES["min_sam_iou"]
                   and not (RULES["exclude_truncated"] and box["truncated"]))
        samples = bits(ids[mask])
        if quality and ok:
            links[key] = samples
        evidence.append(dict(box=key, samples=hex(samples), quality=quality,
                             strong=quality and ok, **stats))
    view = View(gi, direction, len(ids), links, other)
    return view, dict(
        gi=gi, visible=len(ids), visible_bits=hex(bits(ids)), labels=hist.tolist(),
        collisions=int(((owners == -2) & (lab == target)).sum()),
        competing={k: hex(m) for k, m in other.items()}, boxes=evidence,
    )


def frame_source(cam, seg, index, classes):
    gi, name, *_, wh = cam
    key = f"seg_{gi}"
    prefix = seg / "A" / key
    receipt, jf, nf = (prefix.with_suffix(s) for s in (".done.json", ".json", ".npz"))
    if gi % 5 == 0 or digest(receipt) != index["receipts"][key]:
        raise ValueError("held out frame or receipt drift")
    rec = load_json(receipt)
    if (rec["status"] != "complete" or rec["image"] != name or rec["global_index"] != gi
            or rec["vocab_sha256"] != index["vocab_sha256"]
            or rec["config_sha256"] != index["config_sha256"]
            or digest(jf) != rec["json_sha256"] or digest(nf) != rec["npz_sha256"]):
        raise ValueError("unbound training payload")
    meta = load_json(jf)
    with np.load(nf) as z:
        for k in ("global_index", "image", "source_sha256", "config_sha256", "vocab_sha256"):
            if meta[k] != rec[k] or z[k].item() != rec[k]:
                raise ValueError("wrong training identity")
        labels, scores = z["label_map"], z["score_map"]
        if (z["classes"].tolist() != classes or scores.dtype != np.float16
                or labels.dtype != np.uint8 or labels.max() > len(classes)
                or scores.shape != labels.shape or labels.ndim != 2
                or not np.isfinite(scores).all() or meta["source_wh"] != wh.tolist()
                or meta["label_wh"] != list(labels.shape[::-1])
                or min(meta["model_wh"]) <= 0):
            raise ValueError("wrong class, score or resolution")
    boxes = {}
    if meta["boxes"] != len(meta["box_labels"]):
        raise ValueError("wrong detection count")
    detections = zip(meta["box_labels"], meta["box_scores"], meta["box_xyxy"],
                     meta["mask_quality"], strict=True)
    for i, (label, score, box, q) in enumerate(detections):
        if label not in ("building", "vehicle"):
            continue
        sam = q["sam_predicted_iou"]
        if (label != q["class"] or score != q["score"] or box[0] >= box[2]
                or box[1] >= box[3] or not np.isfinite([*box, score, sam]).all()):
            raise ValueError("mismatched detection quality")
        boxes[i] = dict(label=classes.index(label) + 1, box=box, score=score, sam=sam,
                        truncated=q["truncated"], cap=q["cap_ok"])
    return meta["model_wh"], labels, scores, boxes


def sample(v, f, ids, count, rng):
    """Stratify by triangle area, then draw a uniform interior point per stratum."""
    t = v[f[ids]].astype(float)
    area = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    if not np.all(area > 0):
        raise ValueError("bad candidate face")
    cdf = np.cumsum(area)
    chosen = np.searchsorted(cdf, (np.arange(count) + rng.random(count)) * cdf[-1] / count)
    u, w = rng.random((2, count))
    r = np.sqrt(u)
    bary = np.column_stack((1 - r, r * (1 - w), r * w))
    return np.einsum("ni,nij->nj", bary, t[chosen]), ids[chosen]


def targets(root, index):
    meta = load_json(root / "product/manifest.json")
    catalog = root / "bodies2/catalog.json"
    cat = load_json(catalog)
    original = root / "bodies/catalog.json"
    source = root / "bodies/cores.npz"
    if (meta["frame"] != "terra_local_metric (poses_local.json)" or meta["unit"] != "m"
            or meta["up"] != "z" or cat["binding"] != meta["binding"]
            or cat["binding"]["frame_index"] != digest(root / "semantic/verified_seg/index.json")
            or cat["sha256"] != digest(source) or cat["sha256"] != load_json(original)["sha256"]
            or meta["inputs"]["bodies/catalog.json"] != digest(original)):
        raise ValueError("wrong mesh, cores or frame index")
    v, f, data, manifest = instance_scene.load_product(root)
    instance_scene.grouping(data)
    with np.load(root / "product/faces.npz") as z:
        if (z["source_face_count"].item() != len(f)
                or not np.array_equal(z["matrix"], meta["source_to_local"])
                or z["classes"].tolist() != meta["classes"][1:]
                or z["vocab_sha256"].item() != index["vocab_sha256"]):
            raise ValueError("wrong product registration or classes")
    with np.load(source) as z:
        cores = z["candidate"]
    records = cat["candidates"]
    fields = ("core", "building", "gate", "faces")
    frozen = load_json(original)["candidates"]
    owner = np.array([0] + [x["building"] or 0 for x in records], dtype="i4")
    if (len(records) != len(frozen)
            or any(a[k] != b[k] for a, b in zip(records, frozen) for k in fields)
            or [x["core"] for x in records] != list(range(1, len(owner)))
            or cores.shape != (len(f),) or cores.dtype.kind not in "iu"
            or cores.min() < 0 or cores.max() != len(records)
            or np.any((cores > 0) & (data["label_id"] != 1))
            or not np.array_equal(owner[cores], data["building_instance_id"])):
        raise ValueError("mismatched core or gate")
    rows, points, faces = [], [], []
    start = 0
    rng = np.random.default_rng(RULES["seed"])
    for label, groups, count in [(1, cores, RULES["building_samples"]),
                                 (7, data["vehicle_candidate_id"], RULES["vehicle_samples"])]:
        for expected, (k, ids) in enumerate(scene_bundle.groups(groups), 1):
            record = records[k - 1] if label == 1 else {}
            if k != expected or record.get("faces", len(ids)) != len(ids):
                raise ValueError("incomplete candidate membership")
            xyz, fid = sample(v, f, ids, count, rng)
            points.append(xyz)
            faces.append(fid)
            rows.append(dict(code=f"C{k:02}" if label == 1 else f"V{k:03}", label=label,
                             building=record.get("building"), gate=record.get("gate", "vehicle_candidate"),
                             faces=len(ids), offset=start, samples=count,
                             sampled_faces=len(np.unique(fid))))
            start += count
    binding = dict(product=manifest, catalog=digest(catalog), cores=cat["sha256"],
                   index=cat["binding"]["frame_index"], outputs=meta["outputs"])
    return (ray_scene(v, f), rows, np.vstack(points), np.concatenate(faces),
            meta["classes"][1:], binding, len(f))


def collect(cams, scene, rows, xyz, faces, seg, index, classes, path):
    offsets = np.array([row["offset"] for row in rows] + [len(xyz)])
    centers = np.add.reduceat(xyz, offsets[:-1], axis=0) / np.diff(offsets)[:, None]
    views = {r["code"]: [] for r in rows}
    seen = np.zeros(len(xyz), bool)
    counts = Counter()
    for row in rows:
        row.update(in_frame_views=0, visible_views=0, proxy_views=0, strong_views=0,
                   multibox_views=0, in_frame=0, visible=0, collisions=0)
    with path.open("x") as stream:
        for n, cam in enumerate(cams, 1):
            gi, name, center = cam[:3]
            size, labels, scores, boxes = frame_source(cam, seg, index, classes)
            counts.update(classes[b["label"] - 1] for b in boxes.values())
            uv, inside, hits = project_hits(scene, cam, xyz, faces)
            seen[hits] = True
            lab, pix, owners = proxy(uv[hits], cam[-1], size, labels, scores, boxes)
            bounds = np.searchsorted(hits, offsets)
            projected = np.add.reduceat(inside, offsets[:-1])
            details = {}
            for j in np.flatnonzero(projected):
                row = rows[j]
                code = row["code"]
                row["in_frame_views"] += 1
                row["in_frame"] += int(projected[j])
                s = slice(bounds[j], bounds[j + 1])
                if bounds[j] == bounds[j + 1]:
                    details[code] = dict(visible=0, in_frame=int(projected[j]))
                    continue
                direction = center - centers[j]
                direction /= np.linalg.norm(direction)
                view, item = observe(gi, direction, row["label"], hits[s] - offsets[j],
                                     faces[hits[s]], lab[s], pix[s], owners[s], boxes)
                if view.links or view.other:
                    views[code].append(view)
                row["visible_views"] += 1
                row["visible"] += view.visible
                row["proxy_views"] += int(bool(item["boxes"]))
                row["strong_views"] += int(bool(view.links))
                row["multibox_views"] += int(len(view.links) > 1)
                row["collisions"] += item["collisions"]
                item.update(in_frame=int(projected[j]), direction=direction.tolist())
                details[code] = item
            record = dict(gi=gi, image=name, model_wh=size, source_wh=cam[-1].tolist(),
                          label_wh=list(labels.shape[::-1]), boxes=boxes, candidates=details)
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            if n % 100 == 0:
                print("train frames", n, "detections", sum(counts.values()), flush=True)
    for row, total in zip(rows, np.add.reduceat(seen, offsets[:-1]), strict=True):
        row["visible_samples"] = int(total)
    return views, dict(counts)


def summarize(rows, views, out):
    pairs = review_pairs(views)
    related = defaultdict(list)
    for p in pairs:
        x, y = p["codes"]
        for key, other in [(x, y), (y, x)]:
            related[key].append((other, p))
    tracks = {}
    for row in rows:
        code = row["code"]
        result = trace(views[code])
        tracks[code] = result.pop("matches")
        row.update(result)
        row["review_with"] = [k for k, _ in related[code]]
        row["split_with"] = [k for k, p in related[code] if p["split"]]
        row["conflict_with"] = [k for k, p in related[code] if p["contradiction"]]
        if row["split_with"]:
            row["flags"].append("split_suspect")
        if row["conflict_with"] and "inconsistent" not in row["flags"]:
            row["flags"].append("inconsistent")
        row["review"] = bool(row["flags"] or row["review_with"] or row["multibox_views"])
    publish(out / "tracks.json", tracks)
    publish(out / "pairs.json", pairs)
    totals = {}
    for kind in ["C", "V"]:
        group = [r for r in rows if r["code"].startswith(kind)]
        selected = [p for p in pairs if p["codes"][0].startswith(kind)]
        totals[kind] = dict(
            candidates=len(group), linked=sum(bool(r["track_views"]) for r in group),
            review=sum(r["review"] for r in group), pairs=len(selected),
            split_pairs=sum(bool(p["split"]) for p in selected),
            conflicting_pairs=sum(bool(p["contradiction"]) for p in selected),
            flags=dict(Counter(flag for r in group for flag in r["flags"])),
        )
    return totals


def run(root, table, poses, out):
    import cv2
    from scratch.m3.photo_surface import cameras

    cv2.setNumThreads(1)
    if out.exists():
        raise FileExistsError(out)
    source = scene_bundle.frame_table(table, root / "semantic")
    seg = root / "semantic/verified_seg"
    index = load_json(seg / "index.json")
    pose = load_json(poses)["A"]
    with table.open(encoding="utf-8-sig") as stream:
        cams = list(cameras(csv.DictReader(stream), pose))
    for gi, name, *_ in cams:
        entry = pose["frames"][Path(name).name]
        if entry["global_index"] != gi or entry["split"] != "train" or source[gi] != name:
            raise ValueError("unbound training camera")
    scene, rows, xyz, faces, classes, binding, mesh_faces = targets(root, index)
    binding.update(table=digest(table), poses=digest(poses), code=digest(Path(__file__)))
    out.mkdir(parents=True, exist_ok=False)
    np.savez(out / "samples.npz", xyz=xyz, face=faces)
    views, counts = collect(cams, scene, rows, xyz, faces, seg, index, classes,
                            out / "evidence.jsonl")
    totals = summarize(rows, views, out)
    files = {k: digest(out / k) for k in ("samples.npz", "evidence.jsonl", "tracks.json", "pairs.json")}
    publish(out / "summary.json", dict(
        split="train", region="A", frames=len(cams), mesh_faces=mesh_faces,
        classes=classes, binding=binding, rules=RULES, files=files,
        detections=counts, totals=totals, rows=rows,
        note="Box/class/score proxy only, no raw instance masks. No identity or gate changes. "
             "Flags overlap. glue=one candidate, two recurring subsets; split=two candidates "
             "sharing majority boxes repeatedly. Review includes single-view ambiguities. "
             "Hex bit i indexes samples.npz at row.offset+i; face and box indices are zero-based.",
    ))
    print(totals)


if __name__ == "__main__":
    from common import load_config

    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "table", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--poses", type=Path)
    args = p.parse_args()
    if args.poses is None:
        args.poses = Path(load_config()["project"]["stage1_sem"]) / "gate3/poses_local.json"
    run(**vars(args))
