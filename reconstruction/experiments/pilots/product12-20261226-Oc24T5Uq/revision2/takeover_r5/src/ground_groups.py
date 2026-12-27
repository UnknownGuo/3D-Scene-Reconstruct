"""Stratify existing frozen modeling-side terrain holdouts by local surface form."""
from pathlib import Path
import sys

import numpy as np

from core import P, load, req, save, sha, sites

sys.path.insert(0, str(P / "terrain"))
from sources import scene
from holdout import metric, population

batch = Path(__file__).resolve().parents[1]


def stratum(observation, good, samples):
    r, c = samples["r"], samples["c"]
    sr, sc = observation.shape
    interior = (r > 0) & (r + 1 < sr) & (c > 0) & (c + 1 < sc)
    r0, c0 = np.clip(r, 1, sr-2), np.clip(c, 1, sc-2)
    reliable = (interior & good[r0-1, c0] & good[r0+1, c0]
                & good[r0, c0-1] & good[r0, c0+1] & good[r0, c0])
    grid = observation.z
    center = grid[r0, c0]
    west, east, south, north = grid[r0, c0-1], grid[r0, c0+1], grid[r0-1, c0], grid[r0+1, c0]
    grade = np.hypot(east-west, north-south) / (2 * observation.step)
    jump = np.maximum(abs((east-center) - (center-west)), abs((north-center) - (center-south)))
    result = np.full(len(r), "unclassifiable", dtype="U15")
    result[reliable] = "other_flat"
    result[reliable & (samples["cls"] == 2)] = "hard_flat"
    result[reliable & (grade > np.tan(np.radians(8)))] = "slope"
    result[reliable & (jump >= .20)] = "break"
    return result


def run():
    rows = {}
    for site in sites:
        obs = scene(site)
        raw, good, _ = population(site, obs)
        p = P / f"terrain/qa/height/{site}.npz"
        f = P / f"terrain/qa/final_height4h/{site}.npz"
        req(load(p.with_suffix(".json"))["samples_sha"] == sha(p), f"holdout hash {site}")
        receipt = load(f.with_suffix(".json"))
        req(receipt["source"] == sha(p) and receipt["sample_sha"] == sha(f), f"prediction hash {site}")
        with np.load(p, allow_pickle=False) as z:
            d = z["samples"]
        with np.load(f, allow_pickle=False) as z:
            prediction = z["conditioned_m"]
        r, c = d["r"], d["c"]
        req(raw[r, c].all() and np.array_equal(good[r, c], d["clean"])
            and np.array_equal(obs.z[r, c], d["reference_m"]), f"holdout roster {site}")
        groups = stratum(obs, good, d)
        errors = prediction - d["reference_m"]
        result = {}
        for key, tests in [("sections", d["method"] < 2), ("holes", d["method"] >= 2)]:
            result[key] = {}
            for group in ("hard_flat", "slope", "break", "other_flat", "unclassifiable"):
                mask = tests & (groups == group)
                condition = mask & d["clean"]
                result[key][group] = dict(planned=int(mask.sum()), evaluated=int(condition.sum()),
                                          excluded_by_original_screen=int((mask & ~d["clean"]).sum()),
                                          error=metric(errors[condition]))
            req(sum(t["planned"] for t in result[key].values()) == int(tests.sum()), site)
        rows[site] = dict(results=result, samples=len(d), source_sha=sha(p), prediction_sha=sha(f))
        print(site, len(d), {g:result["holes"][g]["evaluated"] for g in result["holes"]}, flush=True)
    save(batch / "evidence/ground_groups.json", dict(rows=rows,
         type="retrospective stratification of frozen modeling-side holdouts",
         slope_deg=8, jump_m=.20, cell_m=.5,
         policy="break takes precedence; unknown and flat non-hard kept in denominator; development partition"))
if __name__ == "__main__":
    run()
