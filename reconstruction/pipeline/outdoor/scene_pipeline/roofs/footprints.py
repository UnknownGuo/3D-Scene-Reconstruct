"""Convert roof samples to non-overlapping footprints without covering observed ground."""

import cv2
import numpy as np
from scipy import ndimage as nd
import shapely as sh
from shapely.geometry import Polygon
from skimage.morphology import disk

from .evidence import close_holes


def centres(mask):
    return (np.column_stack(np.where(mask)[::-1]) + 0.5) * 0.5


def cells(poly, shape):
    out = np.zeros(shape, bool)
    if poly.is_empty:
        return out
    xmin, ymin, xmax, ymax = poly.bounds
    rows = slice(max(0, int(ymin * 2)), min(shape[0], int(ymax * 2) + 1))
    cols = slice(max(0, int(xmin * 2)), min(shape[1], int(xmax * 2) + 1))
    y, x = np.ogrid[rows, cols]
    out[rows, cols] = sh.contains_xy(poly, x * 0.5 + 0.25, y * 0.5 + 0.25)
    return out


def dominant(mask):
    """Search around the core's own orientation to obtain a trimmed rectangle."""
    core = nd.binary_opening(mask, disk(3))
    if core.sum() < mask.sum() * 0.57:
        core = mask
    points = centres(core)
    if len(points) < 30:
        return None
    box = cv2.boxPoints(cv2.minAreaRect(points.astype("f")))
    edge = box[1] - box[0]
    angle = np.arctan2(edge[1], edge[0])
    candidates = []
    for t in np.radians(np.linspace(-4, 4, 25)) + angle:
        c, s = np.cos(t), np.sin(t)
        rotation = np.array([[c, -s], [s, c]])
        xy = points @ rotation
        (x, y), (x1, y1) = np.percentile(xy, [0.35, 99.65], axis=0)
        area = (x1 - x) * (y1 - y)
        candidates.append((area, rotation, x - 0.37, y - 0.37, x1 + 0.37, y1 + 0.37))
    _, rotation, x, y, x1, y1 = min(candidates, key=lambda v: v[0])
    return Polygon(np.array([[x, y], [x1, y], [x1, y1], [x, y1]]) @ rotation.T)


def _trim_rectangle(poly, intrusion):
    """Trim only the affected sides while preserving straight walls."""
    edge = np.diff(np.array(poly.exterior.coords), axis=0)[0]
    u = edge / np.linalg.norm(edge)
    rotation = np.c_[u, [-u[1], u[0]]]
    box = np.array(poly.exterior.coords) @ rotation
    base, top = box.min(0), box.max(0)
    for point in centres(intrusion) @ rotation:
        if not (np.all(point > base) and np.all(point < top)):
            continue
        side = np.argmin(np.r_[point - base, top - point])
        if side < 2:
            base[side] = point[side] + 0.05
        else:
            top[side - 2] = point[side - 2] - 0.05
    if (top - base).min() < 3:
        return None
    trimmed = Polygon(np.array(sh.box(*base, *top).exterior.coords) @ rotation.T)
    return sh.set_precision(trimmed, 0.01)


def _constrain(name, poly, shape, danger, proposed, domain, largest):
    poly = largest(poly.intersection(domain).difference(proposed.buffer(0.02, join_style="mitre")))
    if not poly or poly.area < 48 or not poly.is_valid:
        return None
    poly = sh.set_precision(poly, 0.01).simplify(0.06, preserve_topology=True)
    if poly.geom_type != "Polygon" or not poly.is_valid:
        return None
    inside = cells(poly, shape)
    intrusion = danger & inside
    if intrusion.sum() > max(24, 0.025 * inside.sum()):
        return None
    if intrusion.any() and name == "box" and len(poly.exterior.coords) == 5 and not poly.interiors:
        poly = _trim_rectangle(poly, intrusion)
        if poly is None:
            return None
        inside = cells(poly, shape)
        intrusion = inside & danger
    if intrusion.any():
        xy = centres(intrusion)
        cut = sh.union_all(
            sh.box(xy[:, 0] - 0.30, xy[:, 1] - 0.30, xy[:, 0] + 0.30, xy[:, 1] + 0.30)
        )
        poly = largest(poly.difference(cut.buffer(0.055, join_style="mitre")))
        if poly is None or poly.area < 48:
            return None
        poly = sh.set_precision(poly, 0.01).simplify(0.025)
        inside = cells(poly, shape)
    if (
        not poly.is_valid
        or poly.geom_type != "Polygon"
        or not inside.any()
        or (inside & danger).any()
    ):
        return None
    return poly, inside


def choose_shape(match, mask, danger, proposed, domain, *, keep, ringmask, largest):
    """Choose the best supported rectangular or boundary proposal, in that order."""
    fill = close_holes(match, 3)
    holes = nd.binary_fill_holes(fill) & ~fill
    fill |= holes & ~keep(holes, 96) & ~danger
    proposals = []
    box = dominant(match)
    if box is not None:
        proposals.append(("box", box))
    for poly in ringmask(fill, 0.68):
        if poly.area >= min(30.0, 0.15 * match.sum()):
            proposals.append(("boundary", poly))
    best = None
    for name, candidate in proposals:
        result = _constrain(name, candidate, mask.shape, danger, proposed, domain, largest)
        if result is None:
            continue
        poly, inside = result
        ratio = (mask & inside).sum() / inside.sum()
        coverage = (inside & match).sum() / max(1, match.sum())
        if ratio < 0.73 or coverage < 0.70 or poly.intersection(proposed).area > 1.0e-6:
            continue
        if 2 * poly.area / poly.length < 2.45:
            continue
        cost = (
            1.6 * coverage
            + ratio
            - 0.002 * min(36, len(poly.exterior.coords))
            + 0.045 * (name == "box")
        )
        if best is None or cost > best[0]:
            best = cost, poly, inside, dict(shape=name, occupied=ratio, core_coverage=coverage)
    return best
