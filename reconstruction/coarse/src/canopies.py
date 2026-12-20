"""Foliage support is estimated from real high returns and local relief. Split conservatively by watershed."""

import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

from common import Scene, base, close, dil, opening, png, qtiles


def split(g, potential, binary, spacing=4.0):
    marks = np.zeros(g.shape, "i")
    components, n = ndi.label(binary)
    if n == 0:
        return marks
    peaks = peak_local_max(
        potential,
        min_distance=max(1, round(spacing / g.s)),
        threshold_abs=1.8,
        exclude_border=False,
        labels=binary.astype("u1"),
    )
    if len(peaks):
        marks[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
    missing = np.setdiff1d(np.arange(1, n + 1), np.unique(components[marks != 0]))
    if len(missing):
        ij = ndi.maximum_position(potential, components, index=missing)
        marks[tuple(np.asarray(ij).T)] = np.arange(len(peaks) + 1, len(peaks) + len(missing) + 1)
    return watershed(-potential, marks, mask=binary).astype("i")


def run(s):
    g, d = base(s)
    a = np.load(s.work / "leaf.npz")
    count = a["count"]
    ip = a["ip"]
    z = a["h"]
    back = np.load(s.work / "ground.npz")
    bad = dil(back["building"], 0.42 / g.s)
    top = np.zeros(g.shape, "f")
    np.maximum.at(top.ravel(), ip, z)
    retain = d["valid"] & ~bad
    # Suppress colour noise from road paint and green tinted windows using neighbourhood support.
    dens = ndi.uniform_filter((count > 0).astype("f"), max(3, round(2.2 / g.s)))
    m = retain & (count >= 1) & (dens >= 0.24)
    height = ndi.gaussian_filter(ndi.maximum_filter(np.where(m, top, 0), size=3), 0.78 / g.s)
    m &= height >= 2.25
    m = opening(close(m, 0.87 / g.s), 0.64 / g.s) & retain
    c, n = ndi.label(m)
    areas = np.bincount(c.ravel()) * g.s**2
    m &= areas[c] >= s.config.get("minimum_crown_m2", 5.0)
    distance = ndi.distance_transform_edt(m) * g.s
    potential = (0.55 * height + 0.82 * distance) * m
    zones = split(g, potential, m, s.config.get("min_peak_m", 4.0))
    print(
        "groups",
        zones.max(),
        "plan m²",
        m.sum() * g.s * g.s,
        "sizes",
        qtiles(np.bincount(zones.ravel())[1:] * g.s * g.s),
    )
    idx = zones.ravel()[ip]
    keep = np.where(idx > 0)[0]
    order = keep[np.argsort(idx[keep], kind="stable")]
    cuts = np.bincount(idx, minlength=int(zones.max()) + 1)
    cuts[0] = 0
    end = np.cumsum(cuts)
    print("returns in regions", len(order), "p/region", qtiles(cuts[1:]))
    np.savez(
        s.work / "zones.npz",
        zones=zones,
        distance=distance.astype("f"),
        height=height,
        order=order.astype("i"),
        end=end,
    )
    col = np.array(s.evidence()["colors"], "u1")
    v = back["cat"]
    rgb = np.where((v == 255)[:, :, None], 235.0, col[np.where(v == 255, 0, v)] * 0.42 + 135).astype(
        "u1"
    )
    rgb[back["building"]] = col[1]
    rgb[m] = col[3]
    png(s.work / "zones.png", rgb[::-1])


if __name__ == "__main__":
    run(Scene())
