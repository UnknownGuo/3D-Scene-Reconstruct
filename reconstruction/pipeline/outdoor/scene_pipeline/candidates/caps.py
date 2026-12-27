"""Measured cylindrical parapet shoulders, from rim.infer and caps.parapet_panels."""

import numpy as np
import shapely as sh
from scipy.ndimage import gaussian_filter1d as smooth

from .lattice import collapse
from .panels import Shell
from .planes import local
from .repeated import binmed, controlled
from .topology import need, normal


def _rim(offset, along, extent, wall, elevations):
    keep = (along > 2.0) & (along < extent - 2.0) & (offset < 2.5)
    need(keep.sum() > 20, "insufficient rim samples")
    step = 0.075
    pos = np.arange(0.0, 2.51, step)
    curve = binmed(offset[keep] / step, elevations[keep], len(pos))
    cap = np.quantile(curve[pos <= 0.62], 0.65)
    base = np.median(curve[pos > 1.8])
    need(cap - base > 0.38, "no clear perimeter step")
    levels = smooth(curve, 1.4)
    margin = max(wall[wall < 0.5 * max(wall)]) + 0.12
    peak = int(np.argmax(levels[pos <= 0.90]))
    crest = float(levels[peak])

    # A neighboring lower surface may precede the crest. Use its inner falling flank.
    def crossing(frac):
        loc = np.flatnonzero(
            (np.arange(len(levels)) >= peak) & (levels < crest - frac * (crest - base))
        )
        need(len(loc) > 0, "no supported return to roof")
        return pos[loc[0]]

    shoulder = max(margin, crossing(0.20) - 0.15)
    inside = max(shoulder + 0.15, min(1.8, crossing(0.80) + 0.04))
    return {
        "h": crest,
        "u": shoulder,
        "inside": inside,
        "median_inner": base,
        "k": (base - crest) / (inside - shoulder),
        "source_samples": int(keep.sum()),
    }


def _sides(hull, frame, x):
    w, h = frame["extent"]
    u, v = local(frame, x).T
    xs, ys = local(frame, sh.get_coordinates(hull)).T
    # All four perimeter steps must be supported. Only the two longitudinal
    # returns are added; the cross-bay fringe is already fitted by controlled().
    return [
        _rim(a, t, size, wall, x[:, 2])
        for a, t, size, wall in (
            (u, v, h, xs),
            (w - u, v, h, w - xs),
            (v, u, w, ys),
            (h - v, u, w, h - ys),
        )
    ]


def _split(region, st, width, caps, field):
    xy = np.asarray(region.exterior.coords[:-1])
    s = st(xy)[:, 0]
    branches = [region]
    for dist, c in zip((s, width - s), caps):
        if np.min(dist) > c["u"] + 5:
            continue
        dz = c["h"] + c["k"] * np.maximum(0.0, dist - c["u"]) - field(xy)
        if dz.min() >= -1.0e-8 or dz.max() <= 1.0e-8:
            continue
        delta = np.c_[xy, np.ones(len(xy))]
        plane = np.linalg.lstsq(delta, dz, rcond=None)[0]
        need(np.max(abs(delta @ plane - dz)) < 1.0e-6, "linear chord")
        length = np.linalg.norm(plane[:2])
        need(length > 0, "degenerate chord crossing")
        n = plane[:2] / length
        direction = np.array([-n[1], n[0]])
        anchor = xy[0] - n * dz[0] / length
        # Chord crossings can occur on roofs wider than a fixed metre window.
        span = 2 * np.linalg.norm(np.ptp(xy, axis=0))
        half = sh.Polygon(
            [
                anchor + span * direction,
                anchor - span * direction,
                anchor + span * (n - direction),
                anchor + span * (n + direction),
            ]
        )
        branches = [
            piece
            for p in branches
            for piece in (p.intersection(half), p.difference(half))
            if piece.area > 1.0e-8
        ]
    return branches


def cylinder_rim(hull, x, model):
    """Return an open Shell on the registered outline. The caller attaches its existing walls."""
    sides = _sides(hull, model["T"], x)
    caps = sides[:2]
    w, h = model["T"]["extent"]
    spec, field = controlled(model, x)
    origin = np.asarray(spec["origin"])
    rot = np.asarray(spec["rotation"])

    def xy(st):
        return (np.asarray(st) + origin) @ rot.T

    def st(points):
        return points @ rot - origin

    def height(points):
        s = st(points)[:, 0]
        z = field(points)
        for dist, c in zip((s, w - s), caps):
            z = np.maximum(z, c["h"] + c["k"] * np.maximum(0, dist - c["u"]))
        return z

    cuts = [hull.exterior]
    for u in (caps[0]["u"], w - caps[1]["u"]):
        cuts.append(sh.LineString(xy([[u, -3], [u, h + 3]])))
    for t in spec["stations"]:
        cuts.append(sh.LineString(xy([[-5, t], [w + 5, t]])))
    graph = sh.node(sh.MultiLineString(cuts))
    cells = sh.get_parts(sh.polygonize(sh.get_parts(graph)))
    shell = Shell()
    count = 0
    for region in cells:
        if not hull.contains(region.representative_point()):
            continue
        for branch in _split(region, st, w, caps, field):
            shell.face(branch, height, count)
            count += 1
    need(count > 0, "no supported parapet panels")
    v, f, _ = shell.make()
    # Each adjacent chord was clipped independently. Fuse coincident cut
    # vertices at the lattice seam tolerance before attaching the lower walls.
    v, f = collapse(v, f, 0.00023)
    area = normal(v, f)[:, 2]
    need((area > 0).all() and abs(area.sum() * 0.5 - hull.area) < 0.005, "covered panels")
    spec.update(
        kind="repeat-cylinder-rim", edge_caps=caps, perimeter_support=sides, roof_cells=count
    )
    joined = Shell()
    joined.put(v[f], 1)
    return joined, spec
