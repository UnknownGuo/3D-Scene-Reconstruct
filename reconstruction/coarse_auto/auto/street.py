"""Select street-side edges from direct terrain faces, never from an object list.
Only trim the narrow band supported by dry, low returns. Eaves keep their own outline.
"""

from functools import lru_cache

import checks as audit
import numpy as np
import shapely as sh
from contact import region
from gable import plane_z
from joints import normfp
from scene import asf, basefile, boxes, data, fused_cloud, hitcells, xy
from scipy.spatial import cKDTree
from shapely.geometry import Point
from surface import area


@lru_cache(None)
def cloud_index(s):
    X, c, _ = fused_cloud(s)
    H, W = data(s)[4]["src"].shape
    idx = np.argsort(c, kind="stable")
    off = np.r_[0, np.cumsum(np.bincount(c, minlength=H * W))]
    return X, c, idx, off, np.load(basefile("evidence.npz"))["labels"]


def hits(s, cc):
    X, c, ix, off, L = cloud_index(s)
    return np.concatenate([ix[off[i] : off[i + 1]] for i in cc] + [np.empty(0, int)])


def raw_ring(P, z):
    xy = np.array(P.exterior.coords[:-1])
    return asf(np.c_[xy, np.full(len(xy), z)])


def conflict(S, T):
    ii = region(S, T)
    b = S.t[ii]
    i, j, a, b = audit.intersect(T, b)
    z = area(T[i])
    return dict(
        pairs=len(i),
        side=int(np.sum(abs(z) < 1.0e-9)),
        length_m=np.linalg.norm(a - b, axis=1).sum(),
        faces=ii[j],
        cells=np.unique(S.c[ii[j]]),
    )


def assess_road(s, k, foot, S, t):
    a = data(s)[4]
    z = a["h"].ravel()
    H, W = a["src"].shape
    rec = conflict(S, t)
    cells0 = rec["cells"]
    cc = cells0[(a["road_direct"].ravel()[cells0]) & (a["src"].ravel()[cells0] == 1)]
    if not len(cc):
        return foot, dict(cells=[], action="no intersecting direct road cells")
    X, c, ix, off, L = cloud_index(s)
    idx = hits(s, cc)
    floor = idx[(abs(X[idx, 2] - z[c[idx]]) < 0.18) & (L[idx] == 2)]
    inside = sh.contains_xy(foot, *X[floor, :2].T)
    intrude = floor[inside]
    rec = dict(
        cells=cc, near=floor, before=intrude, after=intrude, action="review", ambiguous=False
    )
    # Plan intersections can occur on the edge of a grid cell even with no low return inside a wall.
    # Adjacent road support and vertical obstacles are handled separately.
    xy(cc, W)
    pieces = boxes(cc, W)
    patch = sh.union_all(pieces)
    pts = hits(s, hitcells(patch.buffer(0.2), a["src"].shape))
    localBase = np.median(z[cc])
    H0 = X[pts, 2] - localBase
    tall = X[pts[(H0 >= 0.30) & (H0 < 2.40)], :2]
    amb = sh.intersection(foot, patch)
    obstruct = tall[sh.contains_xy(amb.buffer(0.045), *tall.T)] if len(tall) else tall
    rec.update(road_inside_m2=amb.area, vertical_points=len(obstruct))
    # A supported run may graze the side of a wall without containing an interior point.
    n_direct = len(np.unique(c[floor]))
    run = n_direct >= 2 and (len(floor) >= 6 or n_direct == len(cc)) and amb.area >= 0.005
    rec["multi_cell_run"] = run
    if len(obstruct) and len(intrude) <= 1 and not run:
        rec.update(action="keep: possible step or wall", ambiguous=True)
        return foot, rec
    if len(intrude) < 2 and not run:
        rec.update(action="keep: insufficient low returns", ambiguous=True)
        return foot, rec
    # Local eave-corner cuts, planar hull per connected run, with a margin for grid-edge noise.
    # Do not move a whole facade on evidence from one corner.
    cuts = []
    for segment in sh.get_parts(patch.buffer(0.013, join_style="mitre")):
        geom = foot.intersection(segment)
        if geom.area < 0.00002:
            continue
        low = intrude[sh.covers(segment, sh.points(X[intrude, :2]))]
        coords = X[low, :2]
        outer = segment.intersection(foot.boundary)
        if outer.is_empty:
            continue
        p = sh.covers(segment, sh.points(X[floor, :2]))
        # Overlapping half-metre cells provide a bound, not an exact measurement of the wall.
        # Move only to the supported side of the run; save the whole original eave.
        if run and p.sum() >= 3:
            envelope = geom.convex_hull.buffer(0.014, join_style="mitre", mitre_limit=1.5)
            envelope = envelope.intersection(segment.convex_hull.buffer(0.019, join_style="mitre"))
            if envelope.intersection(foot).area < geom.area * 1.7 + 0.08 and (
                not len(obstruct) or not sh.contains_xy(envelope, *obstruct.T).any()
            ):
                cuts.append(envelope)
                continue
            # Protect the union of each obstacle cluster and its connection to the nearest
            # outer edge of the road. A detached obstacle would produce an artificial island.
            if len(obstruct):
                clusters = sh.union_all(sh.buffer(sh.points(obstruct), 0.065, quad_segs=2))
                blocks = []
                for p0 in sh.get_parts(clusters):
                    y = sh.get_coordinates(p0)
                    links = sh.get_coordinates(
                        sh.line_interpolate_point(
                            segment.exterior, sh.line_locate_point(segment.exterior, sh.points(y))
                        )
                    )
                    blocks.append(
                        sh.MultiPoint(np.vstack([y, links])).convex_hull.buffer(
                            0.035, join_style="mitre"
                        )
                    )
                Y = segment.difference(sh.union_all(blocks))
                if not foot.intersection(Y).is_empty:
                    for q in sh.get_parts(Y):
                        if q.intersects(foot.boundary) and not q.interiors:
                            cuts.append(q)
            else:
                cuts.append(segment)
        if not len(low):
            continue
        # Combine supported frontage with its unsplit eave edge; always maintain wall continuity.
        area_cut = sh.union_all([outer, sh.MultiPoint(coords)]).convex_hull.buffer(
            0.05, join_style="mitre", mitre_limit=1.8
        )
        area_cut = area_cut.intersection(segment.buffer(0.025, join_style="mitre"))
        if len(obstruct) and np.any(sh.contains_xy(area_cut, *obstruct.T)):
            rec["ambiguous"] = True
            # Keep elevated returns on the disputed frontage. Only take a local strip between
            # the nearest edge and the low samples. A more distant railing stays untouched.
            near = sh.get_coordinates(
                sh.line_interpolate_point(
                    foot.exterior, sh.line_locate_point(foot.exterior, sh.points(coords))
                )
            )
            outline = sh.MultiPoint(np.vstack([near, coords])).convex_hull
            area_cut = outline.buffer(0.024, join_style="mitre", mitre_limit=1.5)
            if np.any(sh.contains_xy(area_cut, *obstruct.T)):
                area_cut = area_cut.difference(
                    sh.union_all(sh.buffer(sh.points(obstruct), 0.022, quad_segs=2))
                )
                area_cut = sh.union_all(
                    [v for v in sh.get_parts(area_cut) if v.intersects(foot.boundary)]
                )
        cuts.append(area_cut)
    if not cuts:
        rec.update(action="keep: conflicting height")
        return foot, rec
    test = foot.difference(sh.union_all(cuts))
    if test.geom_type != "Polygon" or len(test.interiors) or not test.is_valid:
        rec.update(action="keep: disconnected")
        return foot, rec
    test = sh.orient_polygons(test.simplify(0.007, preserve_topology=True))
    test = normfp(test)
    if (
        not foot.buffer(0.0001).covers(test)
        or test.area < foot.area * 0.96
        or test.boundary.hausdorff_distance(foot.boundary) > 0.54
    ):
        rec.update(action="keep: footprint guard")
        return foot, rec
    if len(obstruct) and np.any(
        sh.contains_xy(foot, *obstruct.T) & ~sh.contains_xy(test, *obstruct.T)
    ):
        rec.update(action="keep: obstacle guard")
        return foot, rec
    aft = floor[sh.contains_xy(test, *X[floor, :2].T)]
    released = amb.area - test.intersection(patch).area
    if (not set(aft) <= set(intrude)) or (
        len(aft) == len(intrude) and (not run or released < 0.004)
    ):
        rec.update(action="keep: no gain")
        return foot, rec
    rec.update(
        action="local setback",
        after=aft,
        removed_m2=foot.area - test.area,
        road_released_m2=released,
    )
    return test, rec


def canopy_candidate(k, q, screen, r):
    # A large observed through-band relative to perimeter with little support for a solid wall,
    # on a small low structure with a clear folded or pitched roof. No assertion of a through route.
    return (
        not q.get("clipped")
        and q["top"] - q["bottom"] < 5.5
        and screen["behind_m"] >= 2.0
        and screen["behind_m"] > 0.085 * screen["perimeter"]
        and screen["support_m"] < 0.05 * screen["perimeter"]
        and r.get("chosen") in ("gable", "shed")
        and r["screen"] == ["wall conflict"]
    )


def supports(s, k, foot, m, base):
    # Seek vertical evidence close to the perimeter. Leave weak or invisible posts unknown.
    C = hits(s, hitcells(foot.buffer(0.35), data(s)[4]["src"].shape))
    X = cloud_index(s)[0][C]
    high = plane_z(X[:, :2], m)
    core = X[
        (X[:, 2] > base + 0.26)
        & (X[:, 2] < high - 0.35)
        & (sh.distance(sh.points(X[:, :2]), foot.boundary) < 0.55)
    ]
    if len(core) < 6:
        return [], len(core)
    c = cKDTree(core[:, :2])
    spots = []
    for i, v in enumerate(core):
        p = core[c.query_ball_point(v[:2], 0.105)]
        if len(p) < 6 or np.ptp(p[:, 2]) < 1.25:
            continue
        bins = np.unique(np.floor((p[:, 2] - base) / 0.45))
        center = np.median(p[:, :2], 0)
        if len(bins) < 4 or not foot.buffer(-0.08).contains(Point(center)):
            continue
        spots.append((len(bins), len(p), center))
    centers = []
    for _, _, center in sorted(spots, key=lambda x: (-x[0], -x[1])):
        if not centers or min(np.linalg.norm(t - center) for t in centers) > 0.9:
            centers.append(center)
    return centers, len(core)
