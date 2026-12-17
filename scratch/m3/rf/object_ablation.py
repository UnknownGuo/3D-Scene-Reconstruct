"""Paired RF2 development replay: split two facade groups, change one at a time."""

import argparse
from pathlib import Path

import numpy as np

from scratch.m3.qa import portable_replay
from scratch.m3.rf import sensitivity, solve
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest


CASES = ["baseline", "split", "glass_C49", "glass_C43"]
METRICS = ["pl_db", "mean_delay_ns", "ds_ns"]
BATCHES = {"patch_dev": [42, 43, 44], "patch_confirm": [60, 61, 62]}
TARGETS = {"C49": 49, "C43": 43}
ANCHORS = {
    "C49": (3.2, 480, None, [9885915, 9947290]),
    "C43": (4.9, 205, 32, [9474211, 9673825]),
}


def partition(ids, candidate):
    """Return local primitives for disjoint, exhaustive subsets of RF2 facade."""
    if (
        ids.ndim != 1
        or ids.dtype.kind not in "iu"
        or not ids.size
        or candidate.ndim != 1
        or candidate.dtype.kind not in "iu"
        or ids[0] < 0
        or ids[-1] >= len(candidate)
        or (ids[1:] <= ids[:-1]).any()
    ):
        raise ValueError("invalid source indices")
    claims = candidate[ids]
    groups = {"other_facade": np.flatnonzero(~np.isin(claims, list(TARGETS.values())))}
    groups.update(
        {name: np.flatnonzero(claims == core) for name, core in TARGETS.items()}
    )
    if not all(len(take) for take in groups.values()):
        raise ValueError("missing facade group")
    return groups


def split_scene(rf, scene, mat, candidate):
    """Add three scenarios to the private baseline copy; share every split PLY."""
    from scratch.m3.qa.portable_scene import compare_geometry, read_ply
    from scratch.m3.rf import layers

    cases = scene["scenarios"]
    base = cases["baseline"]
    registry = scene["registry"]
    if (
        base["objects"]["facade"] != dict(layer="facade", material="concrete")
        or mat["concrete"]["itu"] != "concrete"
        or mat["glass"] != dict(mat["concrete"], itu="glass")
        or len(candidate) != base["faces"]
    ):
        raise ValueError("unexpected RF2 slab or source length")
    rec = registry["facade"]
    ids = np.load(rf / rec["indices"])
    v, f, _ = read_ply(rf / rec["file"], rec["vertices"], rec["faces"], False)
    groups = partition(ids, candidate)
    for name, take in groups.items():
        u, g = layers.compact(v, f[take])
        part = layers.publish(rf, name, u, g, ids[take])
        a, b, _ = read_ply(rf / part["file"], part["vertices"], part["faces"], False)
        compare_geometry(v, f, a, b, take)
        if not np.array_equal(np.load(rf / part["indices"]), ids[take]):
            raise ValueError("split changed source associations")
        registry[name] = part
    for target in (None, *TARGETS):
        plan = {k: item for k, item in base["objects"].items() if k != "facade"}
        for name in groups:
            plan[name] = dict(
                layer=name, material="glass" if name == target else "concrete"
            )
        key = "glass_" + target if target else "split"
        xml = rf / f"{key}.xml"
        case = layers.write_xml(xml, registry, mat, plan)
        if case["faces"] != base["faces"] or any(
            case["materials"][slot] != spec
            for slot, spec in base["materials"].items()
            if slot != "slot_facade"
        ):
            raise ValueError("unintended material or face change")
        if (
            target
            and xml.read_bytes().replace(b'value="glass"', b'value="concrete"')
            != (rf / "split.xml").read_bytes()
        ):
            raise ValueError("treatment is not isomorphic")
        cases[key] = case


def anchors(links, rays, faces):
    """Select two indices from the bound development queue, not by nearest time."""
    keys = [(link["band"], link["second"]) for link in links]
    if len(set(keys)) != len(keys) or len(rays) != len(keys):
        raise ValueError("ambiguous links")
    picks = []
    for name, (band, second, building, hits) in ANCHORS.items():
        i = keys.index((band, second))
        row = rays[i]
        crossings = row["crossings"]
        if (
            any(row[k] != v for k, v in links[i].items())
            or row["support"] != 401
            or [h["face"] for h in crossings] != hits
            or any(
                h["building"] != building or h["layer"] != "facade" for h in crossings
            )
            or not np.isin(hits, faces[name]).all()
        ):
            raise ValueError("wrong RF2 crossing " + name)
        picks.append(i)
    return picks


def source_paths(row):
    # Compare physical source hits, not object ids or ranks (which can change).
    return sorted(
        tuple((h["event"], h["face"]) for h in p["hits"]) for p in row["paths"]
    )


def compare_trials(trials):
    """Include the unsplit replay and numerical control separately from both treatments."""
    if [t["seed"] for t in trials] != sum(BATCHES.values(), []):
        raise ValueError("missing or reordered development seeds")
    link = {k: trials[0]["archive"][k] for k in portable_replay.KEYS}
    pairs = []
    comparisons = [
        ("archive", "baseline"),
        ("baseline", "split"),
        ("archive", "split"),
        ("split", "glass_C49"),
        ("split", "glass_C43"),
    ]
    for trial in trials:
        pair = {"seed": trial["seed"]}
        for name in ["archive", *CASES]:
            row = trial[name]
            if any(row[k] != v for k, v in link.items()):
                raise ValueError("mispaired link")
            pair[name] = {
                k: row[k] for k in [*METRICS, "los", "outage", "valid", "positive"]
            }
        old, new = trial["archive"], trial["baseline"]
        pair["replay"] = portable_replay.compare(
            old, dict(new, paths=new["paths"][: len(old["paths"])])
        )
        for a, b in comparisons:
            left, right = trial[a], trial[b]
            diff = {
                k: None if left["outage"] or right["outage"] else right[k] - left[k]
                for k in METRICS
            }
            if (
                a != "archive"
            ):  # The archive has only top-K; reruns retain all positive paths.
                diff["same_source_paths"] = source_paths(left) == source_paths(right)
            pair[a + "_to_" + b] = diff
        pairs.append(pair)

    def summarize(rows):
        result = {}
        for a, b in comparisons:
            left, right = [[row[k] for row in rows] for k in (a, b)]
            stats = sensitivity.link_stats(link, left, right)
            stats["mean_delay_ns"] = sensitivity.contrast(
                [r["mean_delay_ns"] for r in left], [r["mean_delay_ns"] for r in right]
            )
            result[a + "_to_" + b] = stats
        return result

    by_batch = {
        k: summarize([t for t in trials if t["seed"] in seeds])
        for k, seeds in BATCHES.items()
    }
    return dict(
        band=link["band"],
        second=link["second"],
        pairs=pairs,
        pooled=summarize(trials),
        by_batch=by_batch,
    )


def prepare(root, out, info, rays):
    """Verify every RF layer against the source mesh before splitting the facade."""
    from scratch.m3.qa import instance_scene, portable_scene
    from scratch.m3.rf import layers

    catalog = load_json(root / "bodies2/catalog.json")
    cores = root / "bodies2/cores.npz"
    product = load_json(root / "product/manifest.json")
    if (
        info["code"] != digest(Path(layers.__file__))
        or catalog["binding"] != info["binding"]
        or catalog["sha256"] != digest(cores)
        or catalog["rays"] != digest(root / "rays2.json")
        or rays["scene"] != digest(root / "rf2/scene.json")
        or rays["inputs"] != [digest(root / k / "complete.json") for k in BATCHES]
    ):
        raise ValueError("unbound RF2 inputs")
    with np.load(cores) as z:
        candidate = z["candidate"]
    v, f, labels, _ = instance_scene.load_product(root)
    with np.load(root / "product/faces.npz") as z:
        owners = z["rf_layer"]
    for name, core in TARGETS.items():
        (item,) = [r for r in catalog["candidates"] if r["core"] == core]
        take = np.flatnonzero(candidate == core)
        building = ANCHORS[name][2]
        if (
            item["building"] != building
            or len(take) != item["faces"]
            or not (labels["building_instance_id"][take] == (building or 0)).all()
        ):
            raise ValueError("changed candidate identity: " + name)
    # radio() verifies every original source id, vertex and winding, then copies
    # only the baseline assets. Keep both the unsplit and split cases available.
    portable_scene.radio(root, out, product, v, f, owners)
    rf = out / "rf2"
    scene = load_json(rf / "scene.json")
    # The serialized registry is key-sorted; restore original XML ordering.
    scene["scenarios"]["baseline"] = info["scenarios"]["baseline"]
    split_scene(rf, scene, info["spec"]["materials"], candidate)
    publish(rf / "scene.json", scene)
    return scene


def run(root, flights, out):
    if out.exists():
        raise FileExistsError(out)
    if any(out.resolve().is_relative_to(p.resolve()) for p in (root, flights)):
        raise ValueError("output under source")
    out.mkdir(parents=True)
    info = load_json(root / "rf2/scene.json")
    rays = load_json(root / "rays2.json")
    queue = solve.queue(flights, root / "support.json", info)
    links = [{k: row[k] for k in portable_replay.KEYS} for row in queue]
    scene = prepare(root, out, info, rays)
    rf = out / "rf2"
    reg = scene["registry"]
    ids = {
        name: np.load(rf / rec["indices"], mmap_mode="r") for name, rec in reg.items()
    }
    picks = anchors(links, rays["links"], ids)
    selected = [links[i] for i in picks]
    baseline_files = solve.bound_files(rf, scene, ["baseline"])
    frozen = portable_replay.read_cases(
        root, flights, dict(radio=rays["scene"]), links, baseline_files, ids
    )
    archive = {c["seed"]: c for c in frozen}
    srt = solve.start()
    import drjit as dr
    import mitsuba as mi

    if list(archive) != sum(BATCHES.values(), []) or any(
        c["solver"] != srt.__version__ for c in frozen
    ):
        raise ValueError("changed archive seeds or solver version")
    binding = dict(
        phase="object_ablation_development",
        source=rays["scene"],
        catalog=digest(root / "bodies2/catalog.json"),
        rays=digest(root / "rays2.json"),
        support=digest(root / "support.json"),
        flights=digest(flights / "samples_all.csv"),
        ablation=digest(Path(__file__)),
        solver=digest(Path(solve.__file__)),
        variant=mi.variant(),
        drjit=dr.__version__,
        mitsuba=mi.__version__,
        threads=dr.thread_count(),
        sionna=srt.__version__,
    )
    print(binding, flush=True)
    trials = [[] for _ in picks]
    receipts = {}
    for batch, seeds in BATCHES.items():
        folder = out / batch
        options = "solver_dense.json" if batch == "patch_dev" else "solver_confirm.json"
        params = load_json(Path(solve.__file__).with_name(options))
        if any(archive[seed]["params"] != params for seed in seeds):
            raise ValueError("changed sampling or physics")
        # keep affects serialization only. Preserve ALL positive paths to check
        # whether changing material / splitting meshes also changed path sets.
        solve.batch(
            rf,
            scene,
            CASES,
            selected,
            params,
            seeds,
            folder,
            dict(binding, archive=[archive[s]["source"] for s in seeds]),
            keep=params["max_num_paths_per_src"],
        )
        cfg, data = sensitivity.read(folder)
        if (
            cfg["links"] != selected
            or cfg["seeds"] != seeds
            or cfg["parameters"] != params
        ):
            raise ValueError("changed paired design")
        receipts[batch] = digest(folder / "complete.json")
        for j, i in enumerate(picks):
            for n, seed in enumerate(seeds):
                rows = {case: data[case][j][n] for case in CASES}
                for r in rows.values():
                    portable_replay.associate(links[i], r, ids)
                    if len(r["paths"]) != r["positive"]:
                        raise ValueError("truncated new trace")
                trials[j].append(
                    dict(seed=seed, archive=archive[seed]["rows"][i], **rows)
                )
    comparisons = [compare_trials(rows) for rows in trials]
    report = dict(
        binding=binding,
        scene=digest(rf / "scene.json"),
        receipts=receipts,
        schedules=BATCHES,
        links=comparisons,
        faces={
            name: reg[name]["faces"] for name in ("facade", "other_facade", *TARGETS)
        },
        total=scene["scenarios"]["baseline"]["faces"],
        consistent_replay=all(
            p["replay"]["consistent"] for c in comparisons for p in c["pairs"]
        ),
        note="B minus A. Split versus original measures regrouping. Glass versus split changes one ITU type only. Two selected development links; not independent validation, calibration or observed material identity.",
    )
    publish(out / "report.json", report)
    print(
        "replay consistent",
        report["consistent_replay"],
        "faces",
        report["faces"],
        flush=True,
    )
    for item in comparisons:
        print(
            item["band"],
            item["second"],
            {k: v["pl_db"]["paired_median"] for k, v in item["pooled"].items()},
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "flights", "out"):
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()))
