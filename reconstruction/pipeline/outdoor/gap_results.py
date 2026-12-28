"""Audit matching and local reconstruction without changing the baseline."""
from coreio import *
from scipy.spatial.transform import Rotation
from scene_pipeline import diagnostic
from scene_pipeline.diagnostic import METHODS
from scene_pipeline.diagnostic_pose import component


def unit(record, missing, clusters=None):
    found, numeric, details = {}, {}, []
    for i, models in enumerate(record):
        group = None if clusters is None else clusters[i]
        for value in models.values():
            real = component(value, missing, group)
            t = value["transform"]
            details.append(dict(common=t["anchors"], tests=t.get("tests", 0), centers=t.get("center"),
                                angles=t.get("angle"), reprojection=value["mean_reprojection_px"],
                                localized=len(real)))
            for row in real:
                code = row["name"]
                numeric[code] = max(numeric.get(code, 0), row["points"])
                if row["supported"]:
                    require(code not in found, "ambiguous local component")
                    found[code] = row
    return dict(models=details, diagnostic=len(found), localized=len(numeric), points=numeric), found


def assess(work, name, source, missing, *, primary=None, plan=None):
    primary = primary or diagnostic.Registration(work.parent, archive=True)
    folder = diagnostic.folder_for(primary, name)
    f = folder / "summary.json"
    summary_hash = sha(f)
    data = load(f)
    require(data.get("main_hash") == source == primary.main and isinstance(data.get("missing"),list)
            and sorted(data["missing"]) == sorted(missing) == sorted(primary.missing)
            and type(data.get("registered")) is int and data["registered"] == primary.model["registered"],
            "wrong source")
    require(("results" in data) != ("episodes" in data), "ambiguous local diagnostic")
    cfg = folder / ("plan.json" if "episodes" in data else "input.json")
    spec = load(cfg)
    bound = "input_hash" in data or "method" in spec or "receipts" in data
    if bound:
        method = spec.get("method")
        require(method in METHODS and data.get("input_hash") == sha(cfg), "unbound local diagnostic")
        verified = diagnostic.reopen(primary, name, method)
        require(plan is None or fingerprint(plan) == fingerprint(verified), "different local plan")
        plan = verified
    elif plan is None and "episodes" in data:
        plan = spec
    groups = plan["clusters"] if plan is not None else None
    cases = data["results"] if "results" in data else [e["results"] for e in data["episodes"]]
    if groups is not None:
        require(len(cases) == len(groups), "incomplete diagnostics")
        status = diagnostic.denominator(primary, groups)
        if bound or status.keys() & data.keys():
            require(all(data.get(k) == v for k, v in status.items()), "wrong target denominator")
    result, found = unit(cases, missing, groups)
    require(sorted(found) == sorted(data["usable"]), "invalid pose count")
    require(sha(f) == summary_hash, "diagnostic result changed")
    result.update(source=summary_hash, name=name, status=data.get("status", "legacy"),
                  unplanned=data.get("unplanned"), binding="verified" if bound else "legacy")
    return result, found


def compare(a,b):
    joint=sorted(a.keys()&b.keys());center=[];angle=[]
    for k in joint:
        center.append(np.linalg.norm(np.subtract(a[k]['C'],b[k]['C'])))
        angle.append(np.rad2deg(Rotation.from_matrix(np.array(a[k]['R'])@np.array(b[k]['R']).T).magnitude()))
    return dict(joint=len(joint),only_a=sorted(a.keys()-b.keys()),only_b=sorted(b.keys()-a.keys()),center=stats(center),angle=stats(angle))


def read_group(root, labels, primary):
    """Match the local plan and its guided + global descendants by receipt."""
    main, model = primary.main, primary.model
    require(len(labels) == len(METHODS) and len(set(labels)) == len(labels), "diagnostic group")
    runs = {}
    for name in labels:
        require(re.fullmatch(r"[A-Za-z0-9_-]+", name), "diagnostic label")
        folder = root / name
        plan, inputs = folder / "plan.json", folder / "input.json"
        require(folder.resolve() == folder and plan.is_file() != inputs.is_file(), "ambiguous run")
        path = plan if plan.is_file() else inputs
        spec = load(path)
        if plan.is_file():
            method = "local"
        elif spec.get("algorithm") == "global" and "graph" in spec:
            method = "global"
        else:
            require("matcher" in spec and "params" in spec, "unknown diagnostic method")
            method = "guided"
        require(method not in runs, "duplicate method")
        runs[method] = (name, spec, sha(path))
    _, plan, digest = runs["local"]
    clusters = plan["clusters"]
    diagnostic.denominator(primary, clusters)
    require(runs["guided"][1].get("source") == runs["global"][1].get("source") == digest
            and runs["global"][1]["graph"] == runs["guided"][2], "different recovery inputs")
    records, observations, specs = [], {}, {}
    for kind in METHODS:
        name, spec, config = runs[kind]
        # Only resolution, descriptive path labels and parent digests differ.
        ignore = {"side"} if kind == "local" else {"source", "graph", "parent", "parent_summary"}
        specs[kind] = {k: v for k, v in spec.items() if k not in ignore}
        if kind == "local":
            episodes = load(root / name / "summary.json").get("episodes")
            require(isinstance(episodes, list) and [e["targets"] for e in episodes]
                    == [c["targets"] for c in clusters], "unpaired local targets")
        metrics, values = assess(root, name, main, model["missing"], primary=primary, plan=plan)
        metrics.update(method=kind, configuration=config)
        records.append(metrics)
        observations[kind] = values
    # A configuration digest can be shared by independent solves. Bind each
    # verified child to the selected run and its actual summary, even on a tie.
    reports = {r["method"]: r for r in records}
    require(len({r["binding"] for r in records}) == 1, "mixed diagnostic provenance")
    for child, parent in diagnostic.PARENT.items():
        spec = runs[child][1]
        if reports[child]["binding"] == "verified" or {"parent", "parent_summary"} & spec.keys():
            require(spec.get("parent") == reports[parent]["name"]
                    and spec.get("parent_summary") == reports[parent]["source"],
                    "different diagnostic parent run")
    return dict(size=plan["side"], records=records), observations, specs


def summarize(directory, group_a, group_b):
    root = directory / "local_recovery"
    primary = diagnostic.Registration(directory, archive=True)
    main, model, source = primary.main, primary.model, primary.source
    require(model["missing"] and set(group_a).isdisjoint(group_b), "diagnostic configuration")
    a, left, p = read_group(root, group_a, primary)
    b, right, q = read_group(root, group_b, primary)
    require(p == q, "different experiment")
    require(p["local"]["source"] == source["digest"] and
            p["local"]["aligned"] == sha(directory / "alignment.json"), "wrong map")
    comparisons = []
    pooled = [{}, {}]
    for index, method in enumerate(METHODS):
        one, two = left[method], right[method]
        summary = compare(one, two)
        comparisons.append(dict(method=method, a=a["records"][index]["name"],
                                b=b["records"][index]["name"], **summary))
        for store, obs in zip(pooled, (one, two), strict=True):
            store.update({(index, name): value for name, value in obs.items()})
    paired = compare(*pooled)
    for side in ("only_a", "only_b"):
        paired[side] = [frame for _, frame in paired[side]]
    paired.update(pairs=len(comparisons), unit="one method and one missing frame")
    out = dict(primary=main, runs=[a, b], comparison=paired, comparisons=comparisons,
               legacy_global=compare(left["global"], right["global"]), count=len(model["missing"]),
               baseline=model["registered"], unchanged=True)
    primary.unchanged()
    out["registration_evidence"] = "metric" if primary.refs is not None else "ledger_only"
    for run in out["runs"]:
        for info in run["records"]:
            folder = root / info["name"]
            require(sha(folder / "summary.json") == info["source"] and
                    sha(diagnostic.config_file(folder, info["method"])) == info["configuration"],
                    "changed diagnostic inputs")
    save(directory / "diagnostics/local_check.json", out)
    log("diagnostic controls", [[q["diagnostic"] for q in v["records"]] for v in out["runs"]], paired)


if __name__ == "__main__":
    summarize(path_for(*sys.argv[1:3]), sys.argv[3:6], sys.argv[6:9])
