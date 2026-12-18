#!/usr/bin/env python3
"""T02: freeze sample-block photo lists (continuous-strip collect).

Cycles = groups of 5 consecutive filename indices = one full direction
cycle (nadir + 4 obliques). Assignment keeps cycles whole. Modeling uses
every Nth cycle (dense along-line overlap kept); holdout/backup take
other cycles inside the same rect (same structures, different frames).
Photos shown in selection sheets mark their whole cycle dev_seen and are
never holdout/backup. Trial photos force their cycle into modeling.
"""
import csv, hashlib, json, math, re, sys, time
from collections import defaultdict
from pathlib import Path

PIPE = Path.home() / "data3/3D-Reconstruction/pipeline"
ROOTS = {"reservoir": "水库", "village_farm": "村庄农田"}
TRIAL = {"reservoir": ("DJI_202607310910_005_溧水水库", 484, 515),
         "village_farm": ("DJI_202607301643_001_溧水村庄农田", 484, 515)}


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sheet_seen(meta_csv, cell):
    rows = list(csv.DictReader(open(meta_csv)))
    for r in rows:
        for k in ("lat", "lon", "gimbal_pitch"):
            r[k] = fnum(r[k])
    lat0 = sum(r["lat"] for r in rows) / len(rows)
    lon0 = sum(r["lon"] for r in rows) / len(rows)
    for r in rows:
        r["x"] = (r["lon"] - lon0) * math.cos(math.radians(lat0)) * 111320.0
        r["y"] = (r["lat"] - lat0) * 110540.0
    nad = [r for r in rows if r["gimbal_pitch"] and r["gimbal_pitch"] < -88]
    xs = [r["x"] for r in rows]; ys = [r["y"] for r in rows]
    x0, y0 = min(xs), min(ys)
    grid = defaultdict(list)
    for r in nad:
        grid.setdefault((int((r["x"] - x0) // cell), int((r["y"] - y0) // cell)), []).append(r)
    seen = set()
    for rs in grid.values():
        rs.sort(key=lambda r: r["filename"])
        seen.add(rs[len(rs) // 2]["rel_path"])
    return seen


def main(site, x0, x1, y0, y1, stride=3, n_hold=5, n_backup=4, n_dev=4):
    meta_csv = PIPE / f"runs/meta/{site}_meta.csv"
    root = Path.home() / f"data3/dji_data/溧水/倾斜摄影/{ROOTS[site]}"
    rows = list(csv.DictReader(open(meta_csv)))
    for r in rows:
        for k in ("lat", "lon", "rel_alt", "abs_alt", "gimbal_yaw", "gimbal_pitch", "rtk_flag"):
            r[k] = fnum(r[k])
        m = re.search(r"_(\d{4})\.JPG$", r["filename"])
        r["idx"] = int(m.group(1)) if m else -1
    lat0 = sum(r["lat"] for r in rows) / len(rows)
    lon0 = sum(r["lon"] for r in rows) / len(rows)
    for r in rows:
        r["x"] = (r["lon"] - lon0) * math.cos(math.radians(lat0)) * 111320.0
        r["y"] = (r["lat"] - lat0) * 110540.0
    tbatch, ti0, ti1 = TRIAL[site]
    for r in rows:
        r["trial"] = (r["batch"] == tbatch and ti0 <= r["idx"] <= ti1)

    # cycles: 5 consecutive indices within a batch, positionally in-rect
    by_batch = defaultdict(list)
    for r in rows:
        by_batch[r["batch"]].append(r)
    cycles = []
    for b, rs in by_batch.items():
        rs.sort(key=lambda r: r["idx"])
        i = 0
        while i < len(rs):
            grp = rs[i:i + 5]
            if len(grp) == 5 and grp[-1]["idx"] - grp[0]["idx"] == 4:
                cx = sum(g["x"] for g in grp) / 5
                cy = sum(g["y"] for g in grp) / 5
                if x0 <= cx <= x1 and y0 <= cy <= y1:
                    cycles.append({"batch": b, "grp": grp, "cx": cx, "cy": cy,
                                   "trial": any(g["trial"] for g in grp)})
                i += 5
            else:
                i += 1
    print(f"[{site}] rect x[{x0},{x1}] y[{y0},{y1}]: photos-in-rect={sum(len(c['grp']) for c in cycles)} cycles={len(cycles)}")

    seen = sheet_seen(meta_csv, 130.0) | sheet_seen(meta_csv, 65.0)
    for c in cycles:
        c["seen"] = any(g["rel_path"] in seen for g in c["grp"])

    cyc_sorted = sorted(cycles, key=lambda c: (c["batch"], c["grp"][0]["idx"]))
    # per batch line order: sort by (batch, y-band, x) so stride walks the block evenly
    cyc_sorted.sort(key=lambda c: (c["batch"], round(c["cy"] / 25.0), c["cx"]))

    modeling, hold, backup, rest = [], [], [], []
    k = 0
    for c in cyc_sorted:
        if c["trial"]:
            modeling.append(c)
            continue
        if k % stride == 0:
            modeling.append(c)
        else:
            rest.append(c)
        k += 1
    # holdout/backup from rest: spread, skip seen/trial
    others = [c for c in rest if not c["seen"]]
    for j, c in enumerate(others):
        if len(hold) < n_hold and j % 4 == 0:
            hold.append(c)
        elif len(backup) < n_backup and j % 4 == 2:
            backup.append(c)
    # dev-check subset: spread over modeling
    dev = modeling[:: max(1, len(modeling) // n_dev)][:n_dev]

    dev_ids = {id(c) for c in dev}

    assign = []
    for c in modeling:
        assign.append((c, "modeling", id(c) in dev_ids))
    for c in hold:
        assign.append((c, "holdout", False))
    for c in backup:
        assign.append((c, "backup", False))

    out = {"site": site, "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "rect_xy_m": [x0, x1, y0, y1], "local_origin_latlon": [lat0, lon0],
           "cycle_stride": stride,
           "collect_style": "continuous strip, 5-shot direction cycle",
           "notes": ["cycle integrity: one 5-shot cycle never crosses groups",
                     "holdout/backup cycles contain no sheet-seen, no trial photos",
                     "trial cycles forced into modeling (dev side)"],
           "counts": defaultdict(int), "photos": []}
    used = set()
    for c, g, isdev in assign:
        for r in c["grp"]:
            if r["rel_path"] in used:
                continue
            used.add(r["rel_path"])
            fp = root / r["batch"] / r["filename"]
            out["photos"].append({
                "rel_path": r["rel_path"], "group": g, "dev_check": isdev, "dev_check": isdev,
                "cycle": f"{r['batch']}#{c['grp'][0]['idx']}",
                "sha256": sha256(fp) if fp.exists() else None,
                "x": round(r["x"], 2), "y": round(r["y"], 2), "rel_alt": r["rel_alt"],
                "gimbal_yaw": r["gimbal_yaw"], "gimbal_pitch": r["gimbal_pitch"],
                "trial": r["trial"], "dev_seen_thumb": r["rel_path"] in seen})
            out["counts"][g] += 1
    out["counts"] = dict(out["counts"])
    d = PIPE / f"runs/{site}/freeze"
    d.mkdir(parents=True, exist_ok=True)
    (d / "freeze_v1.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    with open(d / "per_photo_v1.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rel_path", "group", "cycle", "trial", "dev_seen_thumb", "sha256"])
        for p in out["photos"]:
            w.writerow([p["rel_path"], p["group"], p["cycle"], p["trial"],
                        p["dev_seen_thumb"], p["sha256"]])
    pits = [p for p in out["photos"] if p["gimbal_pitch"] and p["gimbal_pitch"] < -88]
    obs = [p for p in out["photos"] if p["gimbal_pitch"] and p["gimbal_pitch"] > -88]
    print(f"  counts={out['counts']} total={len(out['photos'])} nadir={len(pits)} oblique={len(obs)}")
    by_g = defaultdict(lambda: defaultdict(int))
    for p in out["photos"]:
        by_g[p["group"]]["n"] += 1
        by_g[p["group"]][int(((p["gimbal_yaw"] or 0) % 360) // 90 * 90)] += 1
    for g, d2 in by_g.items():
        print(f"  {g}: {dict(d2)}")
    xs = [p["x"] for p in out["photos"]]; ys = [p["y"] for p in out["photos"]]
    print(f"  block extent x[{min(xs):.0f},{max(xs):.0f}] y[{min(ys):.0f},{max(ys):.0f}]")
    print(f"  -> {d}/freeze_v1.json")


if __name__ == "__main__":
    a = sys.argv
    main(a[1], *[float(v) for v in a[2:6]], stride=int(a[6]) if len(a) > 6 else 3)
