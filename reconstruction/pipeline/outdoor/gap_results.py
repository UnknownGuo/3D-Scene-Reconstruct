"""Audit matching and local reconstruction without changing the baseline."""
from coreio import *
from scipy.spatial.transform import Rotation
def unit(record,missing):
    found={};numeric={}
    details=[]
    for q in record:
        for k,v in q.items():
            rows=v['observations'];t=v['transform']
            real=[r for r in rows if r['resolved']]
            entry=dict(common=t['anchors'],tests=t.get('tests',0),centers=t.get('center'),angles=t.get('angle'),reprojection=v['mean_reprojection_px'],localized=len(real))
            details.append(entry)
            for r in real:
                code=r['name']
                require(code in missing,'target drift')
                numeric[code]=max(numeric.get(code,0),r['points'])
                if not r['supported']:continue
                require(t['ok'] and t['anchors']>=8 and t['center']['p90']<=.5 and t['angle']['p90']<=1.5 and v['mean_reprojection_px']<=2.5 and r['spread']>=.03 and r['points']>=40,'ineligible pose')
                require(code not in found,'ambiguous local component')
                found[code]=r
    return dict(models=details,diagnostic=len(found),localized=len(numeric),points=numeric),found
def assess(work,name,source,missing):
    f=work/name/'summary.json'
    d = load(f)
    require(d.get("main_hash") == source and isinstance(d.get("missing"),list)
            and sorted(d["missing"]) == sorted(missing), "wrong source")
    require(("results" in d) != ("episodes" in d), "ambiguous local diagnostic")
    cfg = f.with_name("plan.json" if "episodes" in d else "input.json")
    if "input_hash" in d:
        require(d["input_hash"] == sha(cfg), "local diagnostic changed")
    q = d["results"] if "results" in d else [e["results"] for e in d["episodes"]]
    result,m=unit(q,missing)
    require(sorted(m)==sorted(d['usable']),'invalid pose count')
    result.update(source=sha(f), name=name, status=d.get("status", "legacy"),
                  unplanned=d.get("unplanned"), binding="verified" if "input_hash" in d else "legacy")
    return result,m
def compare(a,b):
    joint=sorted(a.keys()&b.keys());center=[];angle=[]
    for k in joint:
        center.append(np.linalg.norm(np.subtract(a[k]['C'],b[k]['C'])))
        angle.append(np.rad2deg(Rotation.from_matrix(np.array(a[k]['R'])@np.array(b[k]['R']).T).magnitude()))
    return dict(joint=len(joint),only_a=sorted(a.keys()-b.keys()),only_b=sorted(b.keys()-a.keys()),center=stats(center),angle=stats(angle))


METHODS = ("local", "guided", "global")


def read_group(root, labels, main, model):
    """Match the local plan and its guided + global descendants by receipt."""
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
    targets = [frame for c in clusters for frame in c["targets"]]
    require(len(set(targets)) == len(targets) and set(targets) <= set(model["missing"]),
            "invalid diagnostic targets")
    require(runs["guided"][1].get("source") == runs["global"][1].get("source") == digest
            and runs["global"][1]["graph"] == runs["guided"][2], "different recovery inputs")
    records, observations, specs = [], {}, {}
    for kind in METHODS:
        name, spec, config = runs[kind]
        # Only resolution, descriptive path labels and parent digests differ.
        ignore = {"side"} if kind == "local" else {"source", "graph"}
        specs[kind] = {k: v for k, v in spec.items() if k not in ignore}
        data = load(root / name / "summary.json")
        require(type(data.get("registered")) is int and data["registered"] == model["registered"],
                "changed primary registration count")
        if kind == "local":
            episodes = data.get("episodes")
            require(isinstance(episodes, list) and [e["targets"] for e in episodes]
                    == [c["targets"] for c in clusters], "unpaired local targets")
            results = [e["results"] for e in episodes]
            if "planned" in data or "unplanned" in data:
                require(data.get("planned") == sorted(targets)
                        and data.get("unplanned") == sorted(set(model["missing"])-set(targets)),
                        "wrong target denominator")
        else:
            results = data.get("results")
        require(isinstance(results, list) and len(results) == len(clusters), "incomplete diagnostics")
        for group, cluster in zip(results, clusters, strict=True):
            for case in group.values():
                names = [r["name"] for r in case["observations"]]
                require(len(set(names)) == len(names) and sorted(names) == sorted(cluster["targets"]),
                        "individual target drift")
        metrics, values = assess(root, name, main, model["missing"])
        metrics.update(method=kind, configuration=config)
        records.append(metrics)
        observations[kind] = values
    return dict(size=plan["side"], records=records), observations, specs


def summarize(directory, group_a, group_b):
    from diagnose_gaps import registration_ledger
    root = directory / "local_recovery"
    main = sha(directory / "models.json")
    model, source = load(directory / "models.json"), load(directory / "source.json")
    registration_ledger(source, model)
    require(model["missing"] and set(group_a).isdisjoint(group_b), "diagnostic configuration")
    a, left, p = read_group(root, group_a, main, model)
    b, right, q = read_group(root, group_b, main, model)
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
    require(main == sha(directory / "models.json"), "baseline changed")
    save(directory / "diagnostics/local_check.json", out)
    log("diagnostic controls", [[q["diagnostic"] for q in v["records"]] for v in out["runs"]], paired)


if __name__ == "__main__":
    summarize(path_for(*sys.argv[1:3]), sys.argv[3:6], sys.argv[6:9])
