#!/usr/bin/env python3
"""T02: full B-zone double isolation.

Stage A: digest check (renamed copies) for B candidates vs A train/val.
Stage B: directed ground-coverage isolation vs the 140 sealed A-test photos
         (yaw inferred from the 5-shot station cycle of same-batch openable
         neighbours; no sealed image is ever opened).
Stage C: station-proximity exclusion, near-duplicate grouping.
Output: runs/t02_b_zone/ (survivors.csv, exclusions.csv, report.json, map.png)
"""
import csv, hashlib, json, math, re, time
from collections import defaultdict
from pathlib import Path

HOME = Path.home()
GATE = HOME / "data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/sfm_branch/gate1"
FRAMES = HOME / "data2/colmap_dense/m1/frames.csv"
ROOT = HOME / "data3/dji_data/溧水/倾斜摄影/小区"
PIPE = HOME / "data3/3D-Reconstruction/pipeline"
OUT = PIPE / "runs/t02_b_zone"

# Zenmuse P1, 35 mm lens, 8192x5460 (36x24 mm equiv): hFOV=54.4 vFOV=37.8
HFOV, VFOV = 54.4, 37.8
AGL_MARGIN = 15.0      # test AGL uncertainty (m, one-sided)
DIST_MARGIN = 20.0      # footprint distance margin (m)
STATION_D, STATION_T = 6.0, 4.0   # same-station proximity rule
NDUP_D, NDUP_T, NDUP_YAW = 0.6, 3.0, 6.0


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


def fname_index(name):
    m = re.search(r"_(\d{4})\.JPG$", name)
    return int(m.group(1)) if m else None


def fname_ts(name):
    m = re.match(r"DJI_(\d{14})_", name)
    return m.group(1) if m else None


def quad_cells(cx, cy, agl, pitch, yaw, cell=5.0, dist_margin=DIST_MARGIN, agl_margin=AGL_MARGIN):
    """Ground cells covered by one photo. Returns set of (gx, gy) ints or None=unknown-yaw disk."""
    if pitch is None or agl is None or agl <= 0:
        return set()
    agl += agl_margin
    if pitch < -88:  # nadir
        r = agl * math.tan(math.radians(HFOV / 2)) + dist_margin
        n = int(r / cell) + 1
        icx, icy = int(cx // cell), int(cy // cell)
        return {(i, j) for i in range(icx - n, icx + n + 1) for j in range(icy - n, icy + n + 1)
                if (i * cell - cx) ** 2 + (j * cell - cy) ** 2 <= r * r}
    if yaw is None:  # unknown direction -> conservative far-corner disk
        zen = min(89.0, -pitch + VFOV / 2 + 5 + agl_margin / 6)
        rad = math.degrees(math.acos(math.cos(math.radians(zen)) * math.cos(math.radians(HFOV / 2 + 5))))
        r = agl * math.tan(math.radians(rad)) + dist_margin
        n = int(r / cell) + 1
        icx, icy = int(cx // cell), int(cy // cell)
        return {(i, j) for i in range(icx - n, icx + n + 1) for j in range(icy - n, icy + n + 1)
                if (i * cell - cx) ** 2 + (j * cell - cy) ** 2 <= r * r}
    pv = -pitch  # zenith angle of view centre
    corners = []
    for dzen, dyaw in ((pv - VFOV / 2, -HFOV / 2), (pv - VFOV / 2, HFOV / 2),
                       (pv + VFOV / 2, HFOV / 2), (pv + VFOV / 2, -HFOV / 2)):
        d = agl * math.tan(math.radians(max(1.0, dzen))) + dist_margin
        a = math.radians(yaw + dyaw)
        corners.append((cx + d * math.sin(a), cy + d * math.cos(a)))
    xs = [p[0] for p in corners]
    ys = [p[1] for p in corners]
    gx0, gx1 = int(min(xs) // 5.0) - 1, int(max(xs) // 5.0) + 1
    gy0, gy1 = int(min(ys) // 5.0) - 1, int(max(ys) // 5.0) + 1
    if (gx1 - gx0) * (gy1 - gy0) > 400000:
        return set()
    inside = lambda px, py: _point_in_quad(px, py, corners)
    cells = set()
    for i in range(gx0, gx1 + 1):
        for j in range(gy0, gy1 + 1):
            if inside(i * 5.0, j * 5.0):
                cells.add((i, j))
    return cells


def _point_in_quad(px, py, poly):
    n, c = len(poly), False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if (yi > py) != (yj > py) and px < (xj - xi) * (py - yi) / (yj - yi + 1e-12) + xi:
            c = not c
        j = i
    return c


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    A = [l.strip() for l in open(GATE / "A/image_list.txt") if l.strip()]
    B = [l.strip() for l in open(GATE / "B/image_list.txt") if l.strip()]
    a_set = set(A)
    splits = defaultdict(list)
    for r in csv.DictReader(open(FRAMES)):
        splits.setdefault(r["split"], []).append(r["relative_path"])
    sealed = set(splits["test"])
    cand = [p for p in B if p not in a_set]
    audit_a = {r["file"]: r for r in csv.DictReader(open(GATE / "A/01_rtk_audit.csv"))}
    audit_b = {r["file"]: r for r in csv.DictReader(open(GATE / "B/01_rtk_audit.csv"))}
    meta = {r["rel_path"]: r for r in csv.DictReader(open(PIPE / "runs/meta/estate_meta.csv"))}
    for r in meta.values():
        for k in ("rel_alt", "gimbal_yaw", "gimbal_pitch", "lat", "lon", "abs_alt"):
            r[k] = fnum(r[k])

    rep = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "camera": "Zenmuse P1 35mm hFOV=54.4 vFOV=37.8",
           "margins": {"agl_one_sided": AGL_MARGIN, "dist": DIST_MARGIN,
                       "station_d_m": STATION_D, "station_t_s": STATION_T},
           "funnel": {}}

    # ---- Stage A: digests (renamed copies), cached ----
    cache = OUT / "digests.json"
    if cache.exists():
        cd = json.loads(cache.read_text())
        b_digest, a_digests = cd["b"], {}
        for plist in cd["a"].values():
            for q in plist:
                a_digests.setdefault(q, []).append(q)
        a_digests = {k: v for k, v in cd["a"].items()}
        print("Stage A: digest cache hit", flush=True)
    else:
        print("Stage A: digesting B candidates + A train/val …", flush=True)
        a_hashable = [p for p in splits["train"] + splits["val"]]
        a_digests = {}
        for p in a_hashable:
            a_digests.setdefault(sha256(ROOT / p), []).append(p)
        b_digest = {}
        for p in cand:
            b_digest[p] = sha256(ROOT / p)
        cache.write_text(json.dumps({"b": b_digest, "a": a_digests}, ensure_ascii=False))
    renamed = [p for p in cand if b_digest[p] in a_digests]
    rep["funnel"]["path_shared_excluded"] = len(B) - len(cand)
    rep["funnel"]["renamed_copy_excluded"] = len(renamed)
    print(f"  B={len(B)} after-path={len(cand)} renamed-copies={len(renamed)}")
    cand = [p for p in cand if p not in set(renamed)]
    rep["sealed_digest_unverified"] = len(sealed)

    # ---- Stage B: A-test protection union ----
    print("Stage B: building A-test coverage union …", flush=True)
    by_batch_idx = defaultdict(list)
    for rp, r in meta.items():
        idx = fname_index(r["filename"])
        if idx is not None:
            by_batch_idx[(r["batch"], idx % 5)].append(r)
    # median yaw + rel_alt per (batch, residue) from openable photos
    def med(vals):
        v = sorted(vals)
        return v[len(v) // 2] if v else None

    prof = {}
    for k, rs in by_batch_idx.items():
        yaws = [r["gimbal_yaw"] for r in rs if r["gimbal_yaw"] is not None]
        alts = [r["rel_alt"] for r in rs if r["rel_alt"] is not None]
        prof[k] = (med(yaws), med(alts),
                   (max(yaws) - min(yaws)) if yaws else 999)

    # local metric frame for estate lat/lon
    lats = [m["lat"] for m in meta.values() if m["lat"]]
    lons = [m["lon"] for m in meta.values() if m["lon"]]
    lat0, lon0 = sum(lats) / len(lats), sum(lons) / len(lons)
    for m in meta.values():
        m["lx"] = (m["lon"] - lon0) * math.cos(math.radians(lat0)) * 111320.0
        m["ly"] = (m["lat"] - lat0) * 110540.0
    # index openable photos by (batch, idx)
    bykey = {(m["batch"], m["idx"] if "idx" in m else None): m for m in meta.values()}
    import re as _re
    for m in meta.values():
        mm = _re.search(r"_(\d{4})\.JPG$", m["filename"])
        m["idx"] = int(mm.group(1)) if mm else -1
    by_batch_open = defaultdict(dict)
    for m in meta.values():
        by_batch_open[m["batch"]][m["idx"]] = m

    protect = set()
    n_disk_fallback, n_directed = 0, 0
    test_geo = []
    for p in sorted(sealed):
        r = audit_a.get(p)
        if r is None:
            continue
        b = p.split("/")[0]
        name = p.split("/")[-1]
        idx = fname_index(name)
        tl = fnum(r["xmp_lat"]); tn = fnum(r["xmp_lon"])
        if tl is None or tn is None:
            continue
        tx = (tn - lon0) * math.cos(math.radians(lat0)) * 111320.0
        ty = (tl - lat0) * 110540.0
        # data-driven yaw-cycle inference in a +-12 idx window (openable only)
        win = []
        for d in range(-12, 13):
            if d == 0:
                continue
            m = by_batch_open[b].get(idx + d)
            if m is not None and m["gimbal_yaw"] is not None and math.hypot(m["lx"] - tx, m["ly"] - ty) <= 220.0:
                win.append(m)
        yaw = None
        if len(win) >= 4:
            for k in range(1, 9):
                cls = defaultdict(list)
                for m in win:
                    cls[m["idx"] % k].append(m["gimbal_yaw"])
                if any(len(v) < 2 for v in cls.values()):
                    continue
                def spread(v):
                    return max(abs((a_ - b_ + 180) % 360 - 180) for a_ in v for b_ in v)
                if all(spread(v) <= 12.0 for v in cls.values()):
                    same = cls[idx % k]
                    ys = sorted(same)
                    yaw = ys[len(ys) // 2]
                    break
        alts = [m["rel_alt"] for m in win if m["rel_alt"] is not None and abs(m["idx"] - idx) <= 6]
        pitch = fnum(r["gimbal_pitch"])
        cx, cy = fnum(r["local_x"]), fnum(r["local_y"])
        use_agl = med(alts) if alts else None
        if use_agl is None:
            use_agl = 110.0  # estate flight altitude, reported as fallback
        if yaw is None:
            n_disk_fallback += 1
            yaw_use = None
        else:
            n_directed += 1
            yaw_use = yaw
        ts = fname_ts(name)
        test_geo.append((p, yaw_use, use_agl, pitch, cx, cy, ts))
        protect |= quad_cells(cx, cy, use_agl + 2, pitch, yaw_use)
    rep["funnel"]["a_test_total"] = len(sealed)
    rep["a_test_yaw_inferred"] = n_directed
    rep["a_test_disk_fallback"] = n_disk_fallback
    rep["protect_union_cells_5m"] = len(protect)
    print(f"  test photos: directed={n_directed} disk-fallback={n_disk_fallback} protect-cells={len(protect)}")

    # ---- Stage C: per-B-candidate checks ----
    print("Stage C: per-candidate coverage / station checks …", flush=True)
    rows_out, excl = [], defaultdict(list)
    for p in cand:
        m = meta.get(p)
        r = audit_b[p]
        cx, cy = fnum(r["local_x"]), fnum(r["local_y"])
        reasons = []
        if m is None or m["gimbal_yaw"] is None:
            reasons.append("meta_missing")
            yaw = None
        else:
            yaw = m["gimbal_yaw"]
        pitch = m["gimbal_pitch"] if m else None
        agl = m["rel_alt"] if m else None
        cells = quad_cells(cx, cy, (agl or 110), pitch, yaw, dist_margin=10.0, agl_margin=2.0)
        if cells and (cells and protect) and not cells.isdisjoint(protect):
            reasons.append("coverage_overlap")
        ts = fname_ts(p.split("/")[-1])
        for (tp, tyaw, tagl, tpitch, tcx, tcy, tts) in test_geo:
            if math.hypot(cx - tcx, cy - tcy) < STATION_D and ts and tts and abs(int(ts) - int(tts)) <= STATION_T:
                reasons.append("same_station_as_test")
                break
        if reasons:
            excl[reasons[0]].append(p)
        else:
            rows_out.append(p)
    rep["funnel"]["coverage_overlap_excluded"] = len(excl["coverage_overlap"])
    rep["funnel"]["same_station_excluded"] = len(excl["same_station_as_test"])
    rep["funnel"]["meta_missing_excluded"] = len(excl["meta_missing"])
    rep["funnel"]["survivors"] = len(rows_out)
    print(f"  survivors={len(rows_out)}  coverage-excl={len(excl['coverage_overlap'])}  station-excl={len(excl['same_station_as_test'])}")

    # spatial distribution of survivors (audit local frame, 50 m cells)
    grid = defaultdict(list)
    for p in rows_out:
        r = audit_b[p]
        grid[(int(fnum(r["local_x"]) // 50), int(fnum(r["local_y"]) // 50))].append(p)
    rep["survivor_grid_50m"] = {f"{k[0]},{k[1]}": len(v) for k, v in sorted(grid.items())}

    # near-duplicate groups among survivors
    groups = []
    surv = sorted(rows_out, key=lambda p: (meta[p]["batch"], fname_ts(p.split("/")[-1]) or ""))
    used = set()
    for i, p in enumerate(surv):
        if p in used:
            continue
        grp = [p]
        used.add(p)
        for q in surv[i + 1:]:
            if q in used:
                continue
            if meta[q]["batch"] != meta[p]["batch"]:
                break
            t1, t2 = fname_ts(p.split("/")[-1]), fname_ts(q.split("/")[-1])
            if t1 and t2 and int(t2) - int(t1) > 3600:
                break
            r1, r2 = audit_b[p], audit_b[q]
            d = math.hypot(fnum(r1["local_x"]) - fnum(r2["local_x"]), fnum(r1["local_y"]) - fnum(r2["local_y"]))
            if d < NDUP_D and t1 and t2 and abs(int(t2) - int(t1)) <= NDUP_T and abs((meta[p]["gimbal_yaw"] or 0) - (meta[q]["gimbal_yaw"] or 0)) < NDUP_YAW:
                grp.append(q)
                used.add(q)
        if len(grp) > 1:
            groups.append(grp)
    rep["near_dup_groups"] = [[len(g), g[0]] for g in groups]
    rep["near_dup_photos_in_groups"] = sum(len(g) for g in groups)

    with open(OUT / "survivors.csv", "w") as f:
        f.write("rel_path,batch,gimbal_yaw,gimbal_pitch,rel_alt,local_x,local_y\n")
        for p in rows_out:
            r = audit_b[p]
            m = meta.get(p, {})
            f.write(f"{p},{m.get('batch','')},{m.get('gimbal_yaw','')},{m.get('gimbal_pitch','')},"
                    f"{m.get('rel_alt','')},{fnum(r['local_x'])},{fnum(r['local_y'])}\n")
    (OUT / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print(json.dumps(rep["funnel"], ensure_ascii=False, indent=1))
    print("survivor grid 50m (count):", rep["survivor_grid_50m"])


if __name__ == "__main__":
    main()
