"""Extract measured foliage and low points from training cloud in bounded memory."""

import numpy as np
from shapely.geometry import shape

from common import Scene, base, dil, qtiles, read


def extract(s):
    g, d = base(s)
    near_tree = dil((d["label"] == 3) & d["valid"], 1.2 / g.s)
    houses = [shape(x["poly"]).buffer(0.25) for x in read(s.work / "footprints.json")]
    possible = d["valid"] & ~g.draw(houses)
    stem_limit = s.config.get("max_vegetation_m", 22.0)
    pts = []
    cells = []
    ground = np.zeros(g.shape, "i4")
    gsum = np.zeros(g.shape, "f8")
    green_ground = np.zeros(g.shape, "i4")

    for key in s.evidence()["point_sources"]:
        with np.load(s.work / "points" / key) as cloud:
            r, c = cloud["rc"].T
            p = cloud["p"]
            h = p[:, 2] - d["terrain"][r, c]
            color = cloud["rgb"].astype("f4")
            red, green, blue = color.T
            active = possible[r, c] & (h >= 1.55) & (h <= stem_limit)
            keep = active & (
                cloud["green"]
                | (
                    near_tree[r, c]
                    & ((2 * green - red - blue) > -0.043 * (red + green + blue + 6))
                    & (green > 16)
                )
            )
            pts.append(p[keep])
            cells.append((r[keep] * g.w + c[keep]))
            k = (abs(h) < 0.72) & (cloud["nz"] > 0.68) & d["valid"][r, c]
            ix = r[k], c[k]
            np.add.at(ground, ix, 1)
            np.add.at(gsum, ix, p[k, 2])
            np.add.at(green_ground, ix, cloud["green"][k].astype(int))
    p = np.concatenate(pts, axis=0)
    ip = np.concatenate(cells)
    count = np.bincount(ip, minlength=g.w * g.h).reshape(g.shape)
    h = p[:, 2] - d["terrain"].ravel()[ip]
    print(
        "leaf returns",
        len(p),
        "cells",
        np.count_nonzero(count),
        "ground returns",
        ground.sum(),
        "height",
        qtiles(h),
    )
    np.savez(s.work / "leaf.npz", p=p, ip=ip, h=h, count=count)
    np.savez(
        s.work / "grade.npz",
        n=ground,
        green=green_ground,
        z=np.divide(gsum, np.maximum(1, ground)).astype("f"),
    )


if __name__ == "__main__":
    extract(Scene())
