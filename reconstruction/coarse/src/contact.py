"""Fit tyre contacts to the terrain that will actually ship. Missing support stays explicitly marked."""

import numpy as np

from cars import Catalog
from common import qtiles
from geo import sample


def frame(yaw, slope):
    a = np.deg2rad(yaw)
    x = np.array([np.cos(a), np.sin(a), np.dot(slope, [np.cos(a), np.sin(a)])])
    z = np.r_[-np.asarray(slope), 1]
    z = z / np.linalg.norm(z)
    y = np.cross(z, x)
    y = y / np.linalg.norm(y)
    return np.stack((np.cross(y, z), y, z), axis=-1)


def fit_floor(s, placed):
    if not placed:
        return placed
    lib = Catalog(s)
    cars = [v[0] for v in placed]
    for n in range(3):
        pts = np.vstack([d["contacts"] for d in cars])
        z = sample(s, pts[:, :2])
        offset = 0
        for j, q in enumerate(cars):
            k = len(q["contacts"])
            floor = z[offset : offset + k]
            offset += k
            valid = np.isfinite(floor)
            if n == 2:
                delta = q["contacts"][:, 2] - floor
                q["contact_count"] = int(valid.sum())
                q["floor_gap"] = float(np.max(abs(delta[valid]))) if valid.any() else None
                q["touch_uncertain"] = bool(not valid.all() or q["floor_gap"] > 0.15)
                q["floor_error"] = [float(x) if np.isfinite(x) else None for x in delta]
                continue
            if valid.sum() < 3:
                continue
            p = np.asarray(q["xy"])
            a = np.c_[q["contacts"][:, :2] - p, np.ones(k)]
            slope = np.linalg.lstsq(a[valid], floor[valid], rcond=None)[0]
            if np.linalg.norm(slope[:2]) > 0.14 or abs(slope[2] - q["z"]) > 0.45:
                continue
            R = frame(q["yaw"], slope[:2])
            position = np.r_[p, slope[2]]
            m = lib.models[q["kind"]]
            v = (m["v"] * q["scale"]) @ R.T + position
            contact = (m["contacts"] * q["scale"]) @ R.T + position
            q.update(z=slope[2], position=position, rotation=R, contacts=contact, slope=slope[:2])
            placed[j] = (q, v, m["f"], None)
    print(
        "full 4-point support",
        sum(q["contact_count"] == 4 for q in cars),
        "flags",
        sum(q["touch_uncertain"] for q in cars),
        "actual max residuals",
        qtiles([q["floor_gap"] for q in cars if q["floor_gap"] is not None]),
    )
    return placed
