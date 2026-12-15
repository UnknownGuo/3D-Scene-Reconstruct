"""Verify portable RT baseline against the two frozen development batches.

Keep positions and path traces in the private handoff. Rerun only the first
link in each band from the first seed against the relocated files.
"""

import argparse
from collections import Counter
import os
from pathlib import Path

import numpy as np

from scratch.m3.rf import solve
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest

KEYS = ("band", "second", "tx", "rx", "support")


def associate(link, row, ids):
    if (
        any(link[k] != row[k] for k in KEYS)
        or not 0 <= row["positive"] <= row["valid"]
        or row["outage"] != (row["positive"] == 0)
        or row["outage"] != (row["pl_db"] is None)
        or row["outage"] != (row["gain"] == 0)
        or row["gain"] < 0
        or not np.isfinite(row["gain"])
        or not row["outage"]
        and not np.isclose(-10 * np.log10(row["gain"]), row["pl_db"])
        or row["outage"]
        and row["los"]
    ):
        raise ValueError("wrong link, path loss or outage")
    counts = Counter()
    for path in row["paths"]:
        if path["gain"] <= 0 or not np.isfinite(path["gain"]) or path["delay_ns"] < 0:
            raise ValueError("invalid path")
        for event in path["hits"]:
            layer = event["layer"]
            index = event["primitive"]
            if (
                layer not in ids
                or type(index) is not int
                or not 0 <= index < len(ids[layer])
                or ids[layer][index] != event["face"]
            ):
                raise ValueError("interaction not in portable mesh")
            counts[layer] += 1
    return counts


def assets(folder, root, flights):
    doc = load_json(folder / "report.json")
    pack = folder / "data"
    rf = pack / "rf2"
    src = root / "rf2/scene.json"
    if (
        doc["bundle"] != digest(pack / "assets.json")
        or doc["radio"] != digest(src)
        or doc["product"] != digest(root / "product/manifest.json")
    ):
        raise ValueError("mismatched package")
    scene = load_json(rf / "scene.json")
    full = load_json(src)
    files = solve.bound_files(rf, scene, ["baseline"])
    if (
        set(scene["scenarios"]) != {"baseline"}
        or scene["source_manifest"] != doc["radio"]
        or files != solve.bound_files(root / "rf2", full, ["baseline"])
        or scene["scenarios"]["baseline"] != full["scenarios"]["baseline"]
        or set(scene["registry"]) != set(doc["layers"])
        or any(v != full["registry"][k] for k, v in scene["registry"].items())
    ):
        raise ValueError("wrong material plan")
    ids = {
        k: np.load(rf / v["indices"], mmap_mode="r")
        for k, v in scene["registry"].items()
    }
    records = solve.queue(flights, root / "support.json", full)
    links = [{k: p[k] for k in KEYS} for p in records]
    return doc, rf, scene, files, ids, links


def read_cases(root, flights, doc, links, files, ids):
    result = []
    for batch in ("patch_dev", "patch_confirm"):
        run = root / batch
        src = run / "binding.json"
        book = load_json(src)
        if (
            book["phase"] != "M3_development"
            or book["scene"] != doc["radio"]
            or book["code"] != digest(Path(solve.__file__))
            or book["links"] != links
            or book["support"] != digest(root / "support.json")
            or book["flights"] != digest(flights / "samples_all.csv")
            or "baseline" not in book["cases"]
            or any(book["files"][k] != h for k, h in files.items())
        ):
            raise ValueError("foreign case")
        for seed in book["seeds"]:
            key = f"baseline_{seed}"
            p = run / f"{key}.json"
            meta = load_json(run / f"{key}.receipt")
            data = load_json(p)
            if (
                meta["sha256"] != digest(p)
                or meta["binding"] != digest(src)
                or meta["file"] != p.name
                or data["binding"] != meta["binding"]
                or data["key"] != "baseline"
                or data["seed"] != seed
                or len(data["rows"]) != len(links)
            ):
                raise ValueError("case receipt mismatch")
            refs = Counter()
            for link, row in zip(links, data["rows"], strict=True):
                if len(row["paths"]) != min(book["keep"], row["positive"]):
                    raise ValueError("incomplete path record")
                refs.update(associate(link, row, ids))
            result.append(
                dict(
                    seed=seed,
                    source=meta,
                    rows=data["rows"],
                    interactions=dict(refs),
                    solver=book["sionna"],
                    params=book["parameters"],
                    keep=book["keep"],
                )
            )
    if len(result) != 6 or len({r["seed"] for r in result}) != 6:
        raise ValueError("missing or repeated development seed")
    return result


def summarize(cases):
    links = []
    for i, rows in enumerate(zip(*(c["rows"] for c in cases), strict=True), 1):
        if any(any(row[k] != rows[0][k] for k in KEYS) for row in rows):
            raise ValueError("inconsistent link order")
        links.append(
            dict(
                index=i,
                band=rows[0]["band"],
                outages=sum(r["outage"] for r in rows),
                counts=[r["positive"] for r in rows],
                los=[r["los"] for r in rows],
                loss_db=[
                    round(r["pl_db"], 4) if r["pl_db"] is not None else None
                    for r in rows
                ],
            )
        )
    layers = Counter()
    seeds = []
    for c in cases:
        layers.update(c["interactions"])
        seeds.append(
            dict(
                seed=c["seed"],
                samples=c["params"]["samples_per_src"],
                observations=len(c["rows"]),
                outages=sum(r["outage"] for r in c["rows"]),
                events=sum(c["interactions"].values()),
                source=c["source"]["sha256"],
            )
        )
    return dict(
        links=links,
        seeds=seeds,
        events=dict(layers),
        outages=sum(k["outages"] for k in links),
        affected=sum(k["outages"] > 0 for k in links),
        trials=len(links) * len(seeds),
    )


def compare(expected, actual):
    same = {
        k: expected[k] == actual[k]
        for k in [*KEYS, "positive", "valid", "outage", "los"]
    }
    paths_match = [[t["hits"] for t in row["paths"]] for row in (expected, actual)]
    same["hits"] = paths_match[0] == paths_match[1]
    diffs = {}
    for name in ("pl_db", "mean_delay_ns", "ds_ns", "gain"):
        before = expected[name]
        after = actual[name]
        if before is None or after is None:
            same[name] = before is after
            diffs[name] = None
        else:
            diffs[name] = abs(before - after)
            same[name] = bool(np.isclose(before, after, rtol=1e-6, atol=0.0))
    return dict(
        consistent=all(same.values()),
        differing_fields=[k for k, v in same.items() if not v],
        identical=expected == actual,
        difference=diffs,
        band=expected["band"],
        paths=actual["positive"],
        loss_db=actual["pl_db"],
    )


def replay(rf, scene, links, ids, case):
    # The old lab paths are not in the packaged XML. Open it from a neutral CWD.
    from tempfile import TemporaryDirectory

    srt = solve.start()
    if srt.__version__ != case["solver"]:
        raise ValueError("Sionna version changed")
    picks = list(dict.fromkeys(a["band"] for a in links))
    planned = [next(i for i, x in enumerate(links) if x["band"] == b) for b in picks]
    if sorted(picks) != [1.35, 3.2, 4.9]:
        raise ValueError("missing band")
    old = Path.cwd()
    rf = rf.resolve()
    result = []
    try:
        with TemporaryDirectory() as td:
            os.chdir(td)
            world, objects = solve.make_scene(rf, scene, "baseline", srt, links[0])
            engine = srt.PathSolver(deterministic=True)
            for i in planned:
                measured = solve.trace(
                    world,
                    objects,
                    engine,
                    links[i],
                    case["params"],
                    case["seed"],
                    case["keep"],
                )
                associate(links[i], measured, ids)
                result.append(dict(index=i + 1, **compare(case["rows"][i], measured)))
    finally:
        os.chdir(old)
    return result


def run(root, flights, folder, out):
    if out.exists():
        raise FileExistsError(out)
    doc, rf, scene, files, ids, links = assets(folder, root, flights)
    cases = read_cases(root, flights, doc, links, files, ids)
    res = summarize(cases)
    print(
        "development archive",
        res["trials"],
        res["outages"],
        sum(res["events"].values()),
        flush=True,
    )
    replayed = replay(rf, scene, links, ids, cases[0])
    print("three-band replay", replayed, flush=True)
    private = out / "runs"
    private.mkdir(parents=True)
    for c in cases:
        publish(private / ("baseline_" + str(c["seed"]) + ".json"), c)
    hashes = {p.name: digest(p) for p in sorted(private.glob("*.json"))}
    publish(private / "records.json", dict(files=hashes, scene=doc["bundle"]))
    publish(
        out / "report.json",
        dict(
            **res,
            rerun=replayed,
            rerun_seed=cases[0]["seed"],
            inputs=digest(folder / "report.json"),
            code=digest(Path(__file__)),
            solver=digest(Path(solve.__file__)),
            sionna=cases[0]["solver"],
            private=digest(private / "records.json"),
            note="Three smoke replays are not extra observations. Original trials are baseline development links only. Interaction counts refer to archived strongest paths and can repeat triangles. No measurement targets or test photos used.",
        ),
    )
    if not all(a["consistent"] for a in replayed):
        raise ValueError("inconsistent replay, see report")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "flights", "folder", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
