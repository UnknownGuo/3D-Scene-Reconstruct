"""Run bounded COLMAP stereo_fusion on overlapping training covisibility blocks.

Depth maps remain those of the original train-only donor graph. For each
block we restrict the registered cameras, link the validated geometric maps,
then let COLMAP fuse primary and context frames. Deduplication in 3-D before
one global surface solve is a separate mandatory step (refine.cloud).
"""

import argparse
import csv
import json
import os
from pathlib import Path
import struct
import tempfile

import numpy as np

from scratch.m3 import dense
from scratch.m3.train_workspace import digest, prepare


def read_tracks(path, names):
    """Avoid materialising millions of COLMAP Point2D Python objects."""
    members = {}
    with path.open("rb") as f:
        count = struct.unpack("<Q", f.read(8))[0]
        if count != len(names):
            raise ValueError("registration count mismatch")
        for _ in range(count):
            if len(f.read(64)) != 64:
                raise ValueError("truncated camera")
            data = bytearray()
            while True:
                b = f.read(1)
                if not b or len(data) > 4096:
                    raise ValueError("bad camera name")
                if b == b"\0":
                    break
                data.extend(b)
            name = data.decode("utf-8")
            if name in members:
                raise ValueError("duplicate camera")
            n = struct.unpack("<Q", f.read(8))[0]
            if n > (path.stat().st_size - f.tell()) // 24:
                raise ValueError("bad keypoint count")
            ids = np.frombuffer(f.read(24 * n), dtype="<i8").reshape(-1, 3)[:, 2]
            members[name] = np.unique(ids[ids >= 0])
        if f.read(1) or set(members) != set(names):
            raise ValueError("wrong train identities or trailing data")
    return [members[n] for n in names]


def covisibility(tracks):
    from scipy.sparse import csr_matrix

    lengths = [len(x) for x in tracks]
    unique, ids = np.unique(np.concatenate(tracks), return_inverse=True)
    incidence = csr_matrix(
        (np.ones(len(ids), np.int32), ids, np.r_[0, np.cumsum(lengths)]),
        shape=(len(tracks), len(unique)),
    )
    graph = (incidence @ incidence.T).toarray()
    np.fill_diagonal(graph, 0)
    return graph


def split_graph(graph, max_primary):
    """Balanced normalized-cut bisections. Return disjoint primary sets."""
    from scipy.linalg import eigh

    if max_primary < 2 or len(graph) < 3:
        raise ValueError("insufficient primary capacity")

    def split(nodes, nblocks):
        if nblocks == 1:
            return [np.sort(nodes)]
        c = graph[np.ix_(nodes, nodes)].astype(float)
        scale = np.maximum(c.sum(1), 1.0) ** -0.5
        lap = np.eye(len(c)) - c * scale[None, :] * scale[:, None]
        vec = eigh(lap, subset_by_index=[1, 1], check_finite=False)[1][:, 0]
        if vec[np.abs(vec).argmax()] < 0:
            vec = -vec
        perm = nodes[np.lexsort((nodes, vec))]
        left = nblocks // 2
        mid = round(len(nodes) * left / nblocks)
        return split(perm[:mid], left) + split(perm[mid:], nblocks - left)

    n = len(graph)
    groups = split(np.arange(n), int(np.ceil(n / max_primary)))
    return sorted(groups, key=lambda x: int(x[0]))


def blocks(graph, primary, capacity, top=20):
    """Prefer context that supplies primary cameras with missing close neighbors."""
    if (
        graph.ndim != 2
        or graph.shape[0] != graph.shape[1]
        or (graph < 0).any()
        or (graph != graph.T).any()
        or graph.diagonal().any()
        or capacity < primary
        or top < 2
        or np.any((graph > 0).sum(axis=1) < 2)
    ):
        raise ValueError("invalid graph, size, or unconnected camera")
    groups = split_graph(graph, primary)
    if len(groups) < 2:
        raise ValueError("single block: use direct geometric fusion instead")
    chosen = []
    for nodes in groups:
        weights = graph[nodes].astype(float)
        ranks = (-weights).argsort(kind="stable", axis=1)[:, :top]
        k = np.zeros_like(weights, dtype=bool)
        np.put_along_axis(k, ranks, True, axis=1)
        k &= weights > 0
        strength = weights * k
        strength /= strength.sum(axis=1, keepdims=True)
        selected = np.zeros(len(graph), bool)
        selected[nodes] = True
        count = k[:, selected].sum(1)
        while selected.sum() < min(capacity, len(graph)):
            # Greedily favour cameras with few in-block matches.
            score = (strength / (1.0 + count[:, None]) ** 2).sum(0)
            score[selected] = -1
            take = int(score.argmax())
            if score[take] <= 0:
                break
            selected[take] = True
            count += k[:, take]
        if count.min() < 2:
            raise ValueError("insufficient neighbors in block; increase context")
        context = np.flatnonzero(selected & ~np.isin(np.arange(len(graph)), nodes))
        chosen.append(
            dict(
                primary=nodes.tolist(),
                context=context.tolist(),
                min_neighbors=int(count.min()),
                median_neighbors=float(np.median(count)),
                kept_top_mass=float(strength[:, selected].sum(1).mean()),
            )
        )
    return chosen


def verify_blocks(parts, n, capacity):
    owned = []
    if not parts:
        raise ValueError("empty plan")
    for part in parts:
        a = part["primary"]
        b = part["context"]
        if (
            not a
            or not b
            or len(a + b) > capacity
            or len(set(a + b)) != len(a + b)
            or any(type(i) is not int or not 0 <= i < n for i in a + b)
        ):
            raise ValueError("invalid membership or insufficient overlap")
        owned.extend(a)
    if sorted(owned) != list(range(n)):
        raise ValueError("primary ownership mismatch")


def publish(p, data):
    if p.exists():
        raise FileExistsError(p)
    with tempfile.NamedTemporaryFile("w", dir=p.parent, delete=False) as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")
    os.replace(f.name, p)


def plan(ws, inputs, out, primary, capacity):
    names = dense.preflight(ws, inputs)
    tracks = read_tracks(ws / "sparse/images.bin", names)
    batches = blocks(covisibility(tracks), primary, capacity)
    verify_blocks(batches, len(names), capacity)
    out.mkdir(exist_ok=False, parents=True)
    obj = dict(
        primaries=len(names),
        parent=digest(ws / "train_workspace.json"),
        names=names,
        primary=primary,
        capacity=capacity,
        parts=batches,
        code=digest(Path(__file__)),
    )
    publish(out / "plan.json", obj)
    print("plan sha256", digest(out / "plan.json"), flush=True)
    for i, b in enumerate(batches):
        print(
            i,
            len(b["primary"]),
            len(b["context"]),
            b["min_neighbors"],
            b["median_neighbors"],
            round(b["kept_top_mass"], 4),
            flush=True,
        )


def subset_table(src, dest, key, members):
    with src.open(encoding="utf-8-sig", newline="") as f:
        table = csv.DictReader(f)
        rows = {r["filename"]: r for r in table}
        fields = table.fieldnames
    dest.mkdir()
    p = dest / (key + ".csv")
    with p.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows[n] for n in members)
    (dest / (key + ".txt")).write_text("".join(n + "\n" for n in members))
    publish(
        dest / "selection.json",
        {"tables": {key: dict(rows=len(members), sha256=digest(p))}},
    )


def verify_parent(ws, names):
    patch = json.loads((ws / "patch.json").read_text())
    identity = patch["identity"]
    if (
        patch.get("exit_code") != 0
        or identity["workspace"] != digest(ws / "train_workspace.json")
        or set(identity["inputs"]) != set(names)
    ):
        raise ValueError("missing or invalid completed patch run")
    inventory = ws / "inventory.csv"
    inv = json.loads((ws / "inventory.json").read_text())
    if inv["sha256"] != digest(inventory) or inv["count"] != len(names) or inv["empty"]:
        raise ValueError("incomplete or modified inventory")
    with inventory.open() as f:
        rows = list(csv.DictReader(f))
    if [r["filename"] for r in rows] != names:
        raise ValueError("geometric inventory did not follow training queue")
    for row in rows:
        name = row["filename"]
        if identity["inputs"][name] != digest(ws / "images" / name):
            raise ValueError("training image bytes changed")
        depth, normal, *_ = dense.pair(ws, name, "geometric")
        if (
            row["depth_sha256"] != digest(depth)
            or row["normal_sha256"] != digest(normal)
            or int(row["paired_pixels"]) <= 0
        ):
            raise ValueError(f"changed or empty map: {name}")
    return {r["filename"]: r for r in rows}


def run_block(ws, inputs, batch, key, rows, threads):
    queue = batch / "inputs"
    work = batch / "dense"
    parent = json.loads((ws / "train_workspace.json").read_text())
    members = [r["filename"] for r in rows]
    subset_table(inputs / (parent["key"] + ".csv"), queue, key, members)
    prepare(ws, queue, key, work, min(parent["max_sources"], len(members) - 1))
    dense.preflight(work, queue)
    for n in members:
        for sub in ("depth_maps", "normal_maps"):
            src = ws / "stereo" / sub / (n + ".geometric.bin")
            (work / "stereo" / sub / src.name).symlink_to(src.resolve(strict=True))
    inventory = work / "inventory.csv"
    with inventory.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    publish(work / "inventory.json", dict(count=len(rows), sha256=digest(inventory)))
    dense.fuse(work, 0, threads)
    return work / "fused.ply"


def validate_product(root, record, binding):
    if record["binding"] != binding:
        raise ValueError("different fusion binding")
    for f, h in record["artifacts"].items():
        p = root / f
        if not p.resolve().is_relative_to(root.resolve()) or digest(p) != h:
            raise ValueError("changed or foreign fusion product")
    if record["cloud"] not in record["artifacts"]:
        raise ValueError("unbound point cloud")


def run(ws, inputs, out, expected, threads, limit=None):
    import fcntl
    import shutil

    lock = (out / "runner.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    plan_file = out / "plan.json"
    if digest(plan_file) != expected or threads < 1:
        raise ValueError("bad plan or thread count")
    obj = json.loads(plan_file.read_text())
    names = dense.preflight(ws, inputs)
    if (
        obj["parent"] != digest(ws / "train_workspace.json")
        or obj["names"] != names
        or obj["code"] != digest(Path(__file__))
    ):
        raise ValueError("changed plan dependencies")
    verify_blocks(obj["parts"], len(names), obj["capacity"])
    records = verify_parent(ws, names)
    binding = dict(
        plan=expected,
        inventory=digest(ws / "inventory.csv"),
        patch=digest(ws / "patch.json"),
        colmap=digest(Path(shutil.which("colmap"))),
        threads=threads,
        dependencies=[
            digest(Path(dense.__file__)),
            digest(Path(dense.__file__).with_name("train_workspace.py")),
        ],
    )
    products = []
    for i, part in enumerate(obj["parts"]):
        key = f"b{i:02d}"
        bound = dict(binding, block=key)
        marker = out / (key + ".done.json")
        if marker.exists():
            result = json.loads(marker.read_text())
            validate_product(out, result, bound)
            print(key, "verified existing result", flush=True)
        else:
            members = sorted(part["primary"] + part["context"])
            print(key, "fusing", len(members), "cameras", flush=True)
            attempt = Path(tempfile.mkdtemp(prefix=key + "_", dir=out))
            cloud = run_block(
                ws, inputs, attempt, key, [records[names[j]] for j in members], threads
            )
            artifacts = [
                cloud,
                cloud.parent / "fusion.json",
                cloud.parent / "train_workspace.json",
                cloud.parent / "inventory.csv",
                cloud.parent / "stereo/fusion.cfg",
            ]
            result = dict(
                cloud=str(cloud.relative_to(out)),
                binding=bound,
                artifacts={str(p.relative_to(out)): digest(p) for p in artifacts},
            )
            publish(marker, result)
        products.append(result)
        if (
            limit is not None
            and len(products) >= limit
            and len(products) < len(obj["parts"])
        ):
            print("intentional boundary stop", len(products), flush=True)
            return
    completed = dict(binding=binding, products=products)
    file = out / "complete.json"
    if file.exists():
        if json.loads(file.read_text()) != completed:
            raise ValueError("completed record changed")
    else:
        publish(file, completed)
    print("verified all", len(products), "fusion batches", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["plan", "run"])
    for k in ("workspace", "inputs", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--primary", type=int, default=180)
    ap.add_argument("--capacity", type=int, default=260)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--expected")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    ws = args.workspace.resolve()
    if args.action == "plan":
        plan(ws, args.inputs, args.out, args.primary, args.capacity)
    else:
        run(ws, args.inputs, args.out, args.expected, args.threads, args.limit)


if __name__ == "__main__":
    main()
