"""Check the existing coverage policy before counting either side of a diagnostic pair."""
import math
import numpy as np

from coreio import require


def number(v):
    return type(v) in (int, float) and math.isfinite(v)


def pose_array(data, shape):
    a = np.asarray(data, dtype=object)
    require(a.shape == shape and all(number(v) for v in a.flat), "invalid diagnostic pose")
    return a.astype(float)


def component(value, missing, group=None):
    """Validate even a single successful method. Pairwise comparisons cannot do that."""
    t, rows = value["transform"], value["observations"]
    anchors, error = t["anchors"], value["mean_reprojection_px"]
    require(type(t["ok"]) is bool and type(anchors) is int and 0 <= anchors <= 24
            and number(error) and error >= 0, "invalid diagnostic transform")
    names = [r["name"] for r in rows]
    require(len(names) == len(set(names)) and set(names) <= set(missing), "target drift")
    refs = None
    if group is not None:
        refs = group["references"]
        require(anchors <= len(refs) and sorted(names) == sorted(group["targets"]),
                "inconsistent diagnostic group")
    ids = t.get("anchor_ids")
    if ids is not None:
        require(isinstance(ids, list) and len(ids) == anchors and ids == sorted(set(ids))
                and (refs is None or set(ids) <= set(refs)), "invalid common references")
    elif refs is not None and anchors == len(refs):
        ids = sorted(refs)  # old reports recorded the complete plan but not the shared list
    if t["ok"] or "tests" in t:
        n = t.get("tests")
        held = t.get("test_ids")
        require(anchors >= 8 and type(n) is int and n == (anchors+3)//4
                and isinstance(held, list) and len(held) == n and held == sorted(set(held))
                and (refs is None or set(held) <= set(refs)) and (ids is None or held == ids[::4]),
                "invalid diagnostic holdout")
        fitted = t.get("fitted")
        require(type(fitted) is int and 4 <= fitted <= anchors-n, "invalid diagnostic fit")
        for kind in ("center", "angle"):
            s = t.get(kind)
            require(isinstance(s, dict) and type(s.get("n")) is int and s["n"] == n
                    and number(s.get("p90")) and s["p90"] >= 0, "invalid diagnostic residual")
        require(t["ok"] == (t["center"]["p90"] <= .5 and t["angle"]["p90"] <= 1.5),
                "diagnostic transform thresholds")
    resolved = []
    for row in rows:
        require(type(row.get("resolved")) is bool and type(row.get("supported")) is bool,
                "invalid pose flags")
        if not row["resolved"]:
            require(not row["supported"], "unresolved diagnostic pose")
            continue
        count, spread = row.get("points"), row.get("spread")
        require(type(count) is int and count >= 0 and number(spread) and 0 <= spread <= 1,
                "invalid diagnostic support")
        require(row["supported"] == (t["ok"] and error <= 2.5 and count >= 40 and spread >= .03),
                "ineligible pose")
        if row["supported"]:
            pose_array(row.get("C"), (3,))
            rotation = pose_array(row.get("R"), (3,3))
            require(np.max(abs(rotation @ rotation.T - np.eye(3))) < 1e-4 and
                    np.linalg.det(rotation) > 0, "diagnostic rotation")
        resolved.append(row)
    require(type(value.get("registered")) is int and value["registered"] == anchors+len(resolved),
            "diagnostic registration count")
    return resolved
