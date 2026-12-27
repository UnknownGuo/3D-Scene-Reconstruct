"""One-to-one object QA for an independently frozen reference roster."""
import argparse
from pathlib import Path
import json

import numpy as np
from scipy.optimize import linear_sum_assignment
from shapely.geometry import shape


def match(reference, proposed, threshold=None):
    reference = sorted(reference, key=lambda r: r["id"])
    proposed = sorted(proposed, key=lambda r: r["id"])
    n, m = len(reference), len(proposed)
    for group in (reference, proposed):
        if len({r["id"] for r in group}) != len(group):
            raise ValueError("Duplicate object ID in the metric roster")
    if n == 0 or m == 0:
        return []
    reward = np.full((n, m + n), -1.0, dtype=np.float64)
    reward[:, m:] = 0.0
    if threshold is None:
        left, right = ([shape(r["footprint"]) for r in seq] for seq in (reference, proposed))
        for geometry in left + right:
            if not geometry.is_valid or not np.isfinite(geometry.area) or geometry.area <= 0:
                raise ValueError("Invalid metric footprint")
        for i, a in enumerate(left):
            for j, b in enumerate(right):
                if not a.intersects(b):
                    continue
                intersection = a.intersection(b).area
                iou = intersection / (a.area + b.area - intersection)
                if iou >= .50:
                    reward[i,j] = n + 1 + iou
    else:
        if not np.isfinite(threshold) or threshold <= 0.:
            raise ValueError("Center-only batch requires a frozen positive threshold")
        left, right = (np.asarray([r["center_xy"] for r in seq], dtype=np.float64)
                       for seq in (reference, proposed))
        if left.shape != (n, 2) or right.shape != (m, 2) or not all(
                np.isfinite(v).all() for v in (left, right)):
            raise ValueError("Invalid metric center")
        dist = np.linalg.norm(left[:, None, :] - right[None, :, :], axis=2)
        reward[:, :m] = np.where(dist <= threshold, n + 2 - dist / threshold, -1.0)
    row, col = linear_sum_assignment(reward, maximize=True)
    return [(reference[i], proposed[j]) for i,j in zip(row,col) if j < m and reward[i,j] > 0]


def ratio(n, d):
    return n / d if d else None


def score(reference, proposed, center_threshold=None):
    """Each scene/category cohort freezes the assessable region before geometry comparison."""
    roster = [r for r in reference if r["assessable"]]
    output = [p for p in proposed if p["in_frozen_assessable_domain"]]
    pairs = match(roster, output, center_threshold)
    with_geometry = [(r, p) for r,p in pairs if r.get("geometry_assessable", True)]
    eligible_geometry = sum(bool(r.get("geometry_assessable", True)) for r in roster)
    passed_geo = sum(p.get("geometry_pass") is True for _,p in with_geometry)
    automatic = sum(
        p.get("geometry_pass") is True and p.get("automatically_generated") is True
        and p.get("fallback") is False and p.get("anomaly") is False
        for _,p in with_geometry)
    recovered = sum(
        p.get("geometry_pass") is True and p.get("automatically_generated") is True
        and p.get("fallback") is True and p.get("anomaly") is False
        for _,p in with_geometry)
    return dict(planned=len(reference), assessable=len(roster),
        unassessable=len(reference)-len(roster),
        unassessable_fraction=ratio(len(reference)-len(roster), len(reference)),
        assessable_outputs=len(output), output_outside_evaluation=len(proposed)-len(output),
        matches=[(r["id"],p["id"]) for r,p in pairs],
        missed=len(roster)-len(pairs), false_positive=len(output)-len(pairs),
        recall=ratio(len(pairs),len(roster)), precision=ratio(len(pairs),len(output)),
        geometry_denominator=eligible_geometry, geometry_rate=ratio(passed_geo,eligible_geometry),
        direct_automatic_rate=ratio(automatic,len(roster)),
        automatic_recovery_rate=ratio(recovered,len(roster)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frozen_cohorts", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    record = json.loads(args.frozen_cohorts.read_text())
    results = {f"{c['site']}/{c['category']}": score(c["reference"], c["predictions"], c.get("center_threshold_m"))
               for c in record["cohorts"]}
    if len(results) != len(record["cohorts"]):
        raise ValueError("Duplicate scene/category evaluation cohort")
    with args.output.open("x") as file:
        json.dump(results, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")
