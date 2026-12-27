"""Supported step boundary from terrace, upper plane from the product pieces builder."""

import numpy as np
import shapely as sh
from scipy.spatial import cKDTree

from .topology import need


def edge(Q, Y):
    z = np.sort(Y[:, 2])
    g = np.diff(z)
    k = int(g.argmax())
    need(g[k] > 1.85, "no separate height band")
    low = Y[:, 2] < (z[k] + z[k + 1]) / 2
    L = Y[low]
    H = Y[~low]
    need(
        len(L) >= 24 and len(H) > len(L) * 3 and np.ptp(np.quantile(L[:, 2], [0.05, 0.95])) < 0.4,
        "unstable lower level",
    )
    corners = sh.get_coordinates(Q)[:-1]
    n = len(corners)
    center = L[:, :2].mean(0)
    supported_low = cKDTree(L[:, :2])
    supported_high = cKDTree(H[:, :2])
    lines = []
    for i in range(n):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            a, b = corners[[i, j]]
            chord = sh.LineString([a, b])
            if not Q.contains(chord) or chord.length < 0.3:
                continue
            lower = sh.Polygon(corners[i : j + 1])
            upper = sh.Polygon(np.vstack([corners[j:], corners[: i + 1]]))
            if upper.area < lower.area:
                lower, upper = upper, lower
            if lower.area > Q.area * 0.36 or not lower.is_valid or not upper.is_valid:
                continue
            if not sh.contains_xy(lower, *center):
                continue
            count = sh.contains_xy(lower, *L[:, :2].T).sum()
            if count < 0.7 * len(L):
                continue
            if max(supported_low.query(sh.get_coordinates(lower))[0]) > 1.6:
                continue
            if max(supported_high.query(sh.get_coordinates(upper))[0]) > 1.6:
                continue
            other = sh.contains_xy(lower, *H[:, :2].T).sum()
            lines.append(
                (
                    (int(len(L) - count + other), float(chord.length), int(i), int(j)),
                    lower,
                    upper,
                    count,
                    other,
                )
            )
    need(lines, "no supported boundary")
    (wrong, width, i, j), lower, upper, count, other = min(lines, key=lambda x: x[0])
    info = {
        "n_train": len(Y),
        "low": len(L),
        "gap_m": g[k],
        "area_m2": lower.area,
        "low_supported": count,
        "high_inside_low": other,
        "min_level": z[0],
        "height": np.median(L[:, 2]),
        "upper_height": np.median(H[:, 2]),
        "width": width,
        "endpoints": corners[[i, j]],
        "wrong": wrong,
    }
    need(
        abs(lower.area + upper.area - Q.area) < 0.00001
        and count >= 0.8 * len(L)
        and count >= 3 * max(other, 1),
        "low boundary not supported",
    )
    return sh.orient_polygons(lower), sh.orient_polygons(upper), L, H, info


def stepped(hull, x):
    from .panels import Shell, join_perimeter
    from .planes import fit, predict

    lower, upper, _low, high, notes = edge(hull, x)
    roof = fit(upper, high)
    need(roof["kind"] == "deck", "unsupported upper plane")
    height = notes["height"]
    need(np.min(predict(roof, sh.get_coordinates(upper))) > height + 0.4, "upper faces below step")
    # The terrace remains an actual vertical discontinuity, not a sloped transition.
    shell = Shell()
    shell.face(upper, lambda p: predict(roof, p), 10)
    join_perimeter(shell, upper, upper, height)
    shell.face(lower, lambda p: np.full(len(p), height), 50)
    return shell, {
        "kind": "terrace",
        "upper_plane": roof["planes"][0],
        "step_z": height,
        "low_xy": sh.to_geojson(lower),
        "support": notes,
    }
