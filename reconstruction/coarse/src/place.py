"""Resolve scene-level overlaps after fitting. Keep linked prototype transforms and evidence."""

from collections import Counter, defaultdict

import numpy as np
import shapely as sh
from shapely.geometry import shape

from cars import Catalog, outline
from common import Scene, base, groupfile, qtiles, read, save, tile_name
from contact import fit_floor, frame


def solve(s):
    g, d = base(s)
    sol = read(s.work / "car_solutions.json")
    lib = Catalog(s) if sol["candidates"] else None
    roof = [shape(obj["poly"]) for obj in read(s.work / "footprints.json")]
    b = sh.STRtree(roof)
    placed = []
    boxes = []
    flags = []
    comps = defaultdict(list)
    for q in sorted(sol["candidates"], key=lambda x: -x["score"]):
        p = np.array(q["xy"])
        sx, sy, sz = q["size"]
        rect = outline(p, q["yaw"], sx, sy)
        indices = b.query(rect)
        why = None
        if not g.value(d["valid"], p, False):
            why = "invalid_support"
        elif any(rect.intersection(roof[j]).area > 0.025 for j in indices):
            why = "building"
        else:
            xmin, ymin, xmax, ymax = np.floor(np.asarray(rect.bounds) / 10).astype("i")
            bins = [(x, y) for x in range(xmin, xmax + 1) for y in range(ymin, ymax + 1)]
            for j in set(j for k in bins for j in comps[k]):
                t = boxes[j]
                m = rect.intersection(t).area
                if m > 0.025:
                    why = "duplicate" if m > 0.35 * min(t.area, rect.area) else "overlap"
                    break
        if why:
            flags.append(dict(**q, reason=why))
            continue
        R = frame(q["yaw"], q["slope"])
        position = np.r_[p, q["z"]]
        model = lib.models[q["kind"]]
        v = (model["v"] * q["scale"]) @ R.T + position
        contact = (model["contacts"] * q["scale"]) @ R.T + position
        delta = contact[:, 2] - g.bilinear(d["terrain"], contact[:, :2])
        n = len(placed)
        for k in bins:
            comps[k].append(n)
        boxes.append(rect)
        meta = dict(
            **q,
            id="V%04d" % (n + 1),
            tile=tile_name(p, s.config["tile_m"]),
            cat=7,
            in_core=bool(g.value(d["core"], p, False)),
            rotation=R,
            position=position,
            contacts=contact,
            delta=delta,
        )
        placed.append((meta, v, model["f"], None))

    placed = fit_floor(s, placed)
    groupfile(s, "vehicles", placed)
    save(s.work / "vehicle_flags.json", flags)
    print(
        "rejected",
        Counter(t["reason"] for t in flags),
        "core",
        sum(t[0]["in_core"] for t in placed),
        "types",
        Counter(t[0]["kind"] for t in placed),
    )
    print(
        "uncertain",
        sum(t[0]["uncertain"] for t in placed),
        "direction",
        sum(t[0]["direction_uncertain"] for t in placed),
        "initial fit residual (before grounding) m",
        qtiles([np.max(abs(t[0]["delta"])) for t in placed]),
    )


if __name__ == "__main__":
    solve(Scene())
