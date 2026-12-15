"""Compare paired RT trials across seeds, retaining failures and partial footprints."""

import argparse
from pathlib import Path

import numpy as np

from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest


def read(root):
    binding = root / "binding.json"
    sha = digest(binding)
    cfg = load_json(binding)
    manifest = load_json(root / "complete.json")
    cases, seeds, links = [cfg[k] for k in ("cases", "seeds", "links")]
    keys = [(r["band"], r["second"]) for r in links]
    if (
        manifest["binding"] != sha
        or len(set(cases)) != len(cases)
        or len(set(seeds)) != len(seeds)
        or len(set(keys)) != len(keys)
        or not cases
        or not links
        or not seeds
    ):
        raise ValueError("bad solver binding")
    data, checks = {}, []
    for case in cases:
        if not case.isidentifier():
            raise ValueError("invalid scenario")
        trials = []
        for seed in seeds:
            if type(seed) is not int:
                raise ValueError("invalid seed")
            name = root / f"{case}_{seed}.json"
            receipt = dict(file=name.name, binding=sha, sha256=digest(name))
            checks.append(receipt)
            run = load_json(name)
            if (
                load_json(name.with_suffix(".receipt")) != receipt
                or run["binding"] != sha
                or run["seed"] != seed
                or run["key"] != case
                or len(run["rows"]) != len(links)
            ):
                raise ValueError("solver file mismatch")
            for row, link in zip(run["rows"], links):
                if any(row[k] != v for k, v in link.items()):
                    raise ValueError("mispaired survey links")
                gain = row["gain"]
                if not (
                    np.isfinite(gain)
                    and gain >= 0
                    and (gain == 0) == row["outage"]
                    and (
                        (
                            gain == 0
                            and row["pl_db"] is None
                            and row["ds_ns"] is None
                            and not row["los"]
                        )
                        or (
                            gain > 0
                            and np.isclose(
                                -10 * np.log10(gain), row["pl_db"], rtol=0, atol=1e-6
                            )
                            and np.isfinite(row["ds_ns"])
                            and row["ds_ns"] >= 0
                        )
                    )
                ):
                    raise ValueError("inconsistent power or delay")
            trials.append(run["rows"])
        data[case] = list(zip(*trials))
    if manifest["receipts"] != checks:
        raise ValueError("partial solver manifest")
    return cfg, data


def contrast(a, b):
    """b-a, strictly paired. Strong is descriptive, never an acceptance test."""
    a, b = np.array(a, float), np.array(b, float)
    if a.ndim != 1 or a.shape != b.shape or len(a) < 2:
        raise ValueError("need paired replicates")
    mask = np.isfinite(a) & np.isfinite(b)
    d = b[mask] - a[mask]
    out = dict(
        n=int(mask.sum()),
        complete=bool(mask.all()),
        paired_median=None,
        spread_a=None,
        spread_b=None,
        median_a=None,
        median_b=None,
        min_signed_magnitude=None,
        separated=False,
    )
    if len(d):
        out["paired_median"] = float(np.median(d))
    if out["complete"]:
        # A non-overlapping range also rejects counterexamples with the same sign
        # on every paired replicate but large sampling fluctuations.
        out.update(
            median_a=float(np.median(a)),
            median_b=float(np.median(b)),
            spread_a=float(np.ptp(a)),
            spread_b=float(np.ptp(b)),
            min_signed_magnitude=float(np.min(np.abs(d)))
            if np.all(d > 0) or np.all(d < 0)
            else 0.0,
            separated=bool(np.min(a) > np.max(b) or np.min(b) > np.max(a)),
        )
    return out


def link_stats(link, left, right):
    if len(left) != len(right):
        raise ValueError("replicates missing")

    def column(group, k):
        return [x[k] for x in group]

    la, lb = [column(g, "los") for g in (left, right)]
    pl, ds = [contrast(column(left, k), column(right, k)) for k in ("pl_db", "ds_ns")]
    return dict(
        band=link["band"],
        second=link["second"],
        support=link.get("support"),
        outage_a=sum(column(left, "outage")),
        outage_b=sum(column(right, "outage")),
        los_a=sum(la),
        los_b=sum(lb),
        flip=bool(len(set(la)) == len(set(lb)) == 1 and la[0] != lb[0]),
        unstable_los=bool(len(set(la)) != 1 or len(set(lb)) != 1),
        pl_db=pl,
        ds_ns=ds,
        robust_3db=bool(pl["separated"] and pl["min_signed_magnitude"] >= 3.0),
    )


def stats(rows):
    def q(x):
        return (
            dict(
                zip(("median", "p90", "max"), np.percentile(x, [50, 90, 100]).tolist())
            )
            if x
            else None
        )

    out = dict(
        links=len(rows),
        partial_xy=sum(x["support"] != 401 for x in rows),
        outage_a=sum(x["outage_a"] for x in rows),
        outage_b=sum(x["outage_b"] for x in rows),
        outage_changes=sum(x["outage_a"] != x["outage_b"] for x in rows),
        flips=sum(x["flip"] for x in rows),
        unstable_los=sum(x["unstable_los"] for x in rows),
        robust_3db=sum(x["robust_3db"] for x in rows),
    )
    for key in ["pl_db", "ds_ns"]:
        ok = [x[key] for x in rows if x[key]["complete"]]
        out[key] = dict(
            n=len(ok),
            separated=sum(x["separated"] for x in ok),
            abs_paired_median=q([abs(x["paired_median"]) for x in ok]),
            seed_range_a=q([x["spread_a"] for x in ok]),
            seed_range_b=q([x["spread_b"] for x in ok]),
        )
    return out


def run(root, out, baseline="baseline"):
    cfg, data = read(root)
    catalog = {}
    for case, samples in data.items():
        links = [link_stats(*t) for t in zip(cfg["links"], data[baseline], samples)]
        full = [x for x in links if x["support"] == 401]
        catalog[case] = dict(
            all=stats(links),
            supported=stats(full),
            by_band={
                str(b): dict(
                    all=stats([x for x in links if x["band"] == b]),
                    supported=stats([x for x in full if x["band"] == b]),
                )
                for b in sorted({x["band"] for x in links})
            },
            links=links,
        )
        st = catalog[case]["supported"]
        print(
            case,
            st["links"],
            "all-seeds paired",
            st["pl_db"]["n"],
            "outages",
            st["outage_b"],
            "robust>=3dB",
            st["robust_3db"],
            "flips",
            st["flips"],
        )
    result = dict(
        baseline=baseline,
        phase=cfg["phase"],
        seeds=cfg["seeds"],
        parameters=cfg["parameters"],
        complete_sha=digest(root / "complete.json"),
        binding_sha=digest(root / "binding.json"),
        notes=[
            "Positive delta means more loss or delay spread. Aggregate over seconds, not seeds.",
            "Supported means 401/401 terrain-column hits. Both all and supported include outages.",
            "Power/delay summaries require a valid path in BOTH worlds in EVERY replicate.",
            "robust_3db requires disjoint replicate ranges and at least 3 dB for every paired difference.",
            "LoS flips require stable path-interaction LoS in each world, including outages as no direct path.",
            "Ranges are diagnostics, not confidence intervals. Seconds are temporally correlated.",
        ],
        cases=catalog,
    )
    if out.exists() and load_json(out) != result:
        raise ValueError("refusing to overwrite prior comparison")
    publish(out, result)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--baseline", default="baseline")
    run(**vars(ap.parse_args()))
