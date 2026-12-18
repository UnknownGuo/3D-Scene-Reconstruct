#!/usr/bin/env python3
"""T02: freeze the B-zone block (file-level isolation only, per user
decision of 2026-12-19; geographic co-vis waiver documented).

Unit = run of 5 consecutive filename indices in one batch, positionally
inside the audit-frame rect. Units never split across groups.
"""
import csv, hashlib, json, math, re, time
from collections import defaultdict
from pathlib import Path

HOME = Path.home()
GATE = HOME / "data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/sfm_branch/gate1"
ROOT = HOME / "data3/dji_data/溧水/倾斜摄影/小区"
PIPE = HOME / "data3/3D-Reconstruction/pipeline"
OUT = PIPE / "runs/b_block/freeze"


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


def main(x0, x1, y0, y1, stride=3, n_hold=5, n_backup=4, n_dev=4):
    A = {l.strip() for l in open(GATE / "A/image_list.txt") if l.strip()}
    B = [l.strip() for l in open(GATE / "B/image_list.txt") if l.strip()]
    cand = [p for p in B if p not in A]
    meta = {r["rel_path"]: r for r in csv.DictReader(open(PIPE / "runs/meta/estate_meta.csv"))}
    audit_b = {r["file"]: r for r in csv.DictReader(open(GATE / "B/01_rtk_audit.csv"))}
    for m in meta.values():
        mm = re.search(r"_(\d{4})\.JPG$", m["filename"])
        m["idx"] = int(mm.group(1)) if mm else -1
        for k in ("rel_alt", "gimbal_yaw", "gimbal_pitch"):
            m[k] = fnum(m[k])

    # units: 5 consecutive idx per batch, mean position inside rect
    byb = defaultdict(list)
    for p in cand:
        if p not in meta or p not in audit_b:
            continue
        byb[meta[p]["batch"]].append(p)
    units = []
    for b, ps in byb.items():
        ms = sorted((meta[p] for p in ps), key=lambda m: m["idx"])
        i = 0
        while i + 4 < len(ms):
            grp = ms[i:i + 5]
            if grp[-1]["idx"] - grp[0]["idx"] == 4:
                px = [fnum(audit_b[g["rel_path"]]["local_x"]) for g in grp]
                py = [fnum(audit_b[g["rel_path"]]["local_y"]) for g in grp]
                cx, cy = sum(px) / 5, sum(py) / 5
                if x0 <= cx <= x1 and y0 <= cy <= y1:
                    units.append({"batch": b, "grp": grp, "cx": cx, "cy": cy})
                i += 5
            else:
                i += 1
    print(f"[b_block] rect x[{x0},{x1}] y[{y0},{y1}]: units={len(units)} "
          f"photos={len(units)*5}")
    # dev_seen: the 32 photos shown in b_overview.png (one per 100m cell, most vertical)
    seen = set()
    for r in csv.DictReader(open(PIPE / "runs/t02_b_zone/b_overview_seen.csv")) if (PIPE / "runs/t02_b_zone/b_overview_seen.csv").exists() else []:
        seen.add(r["rel_path"])
    if not seen:
        gridv = defaultdict(list)
        for p in cand:
            if p not in meta or p not in audit_b:
                continue
            cx, cy = fnum(audit_b[p]["local_x"]), fnum(audit_b[p]["local_y"])
            if cx is None or meta[p]["gimbal_pitch"] is None:
                continue
            gridv[(int(cx // 100), int(cy // 100))].append((meta[p]["gimbal_pitch"], p))
        for lst in gridv.values():
            lst.sort(key=lambda t: t[0])
            seen.add(lst[0][1])
    for u in units:
        u["seen"] = any(g["rel_path"] in seen for g in u["grp"])

    units.sort(key=lambda u: (u["batch"], round(u["cy"] / 25.0), u["cx"]))
    modeling, hold, backup, rest = [], [], [], []
    for k, u in enumerate(units):
        if k % stride == 0:
            modeling.append(u)
        else:
            rest.append(u)
    others = [u for u in rest if not u["seen"]]
    for j, u in enumerate(others):
        if len(hold) < n_hold and j % 4 == 0:
            hold.append(u)
        elif len(backup) < n_backup and j % 4 == 2:
            backup.append(u)
    dev = modeling[:: max(1, len(modeling) // n_dev)][:n_dev]
    dev_ids = {id(u) for u in dev}

    out = {"site": "b_block", "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "rect_xy_m_audit_frame": [x0, x1, y0, y1],
           "isolation": "file-level only (214 shared paths excluded, 0 renamed copies); "
                        "geographic co-vis waiver per user decision 2026-12-19 "
                        "(runs/t02_b_zone/DECISION_USER_20261219.md)",
           "unit": "run of 5 consecutive indices per batch",
           "notes": ["unit integrity: a 5-shot run never crosses groups",
                     "holdout/backup units contain no sheet-seen photos",
                     "A-zone sealed photos never opened; candidates exclude all A-list paths"],
           "counts": defaultdict(int), "photos": []}
    used = set()
    for u, g, isdev in ([(u, "modeling", id(u) in dev_ids) for u in modeling] +
                        [(u, "holdout", False) for u in hold] +
                        [(u, "backup", False) for u in backup]):
        for r in u["grp"]:
            if r["rel_path"] in used:
                continue
            used.add(r["rel_path"])
            fp = ROOT / r["rel_path"]
            ab = audit_b[r["rel_path"]]
            out["photos"].append({
                "rel_path": r["rel_path"], "group": g, "dev_check": isdev,
                "cycle": f"{r['batch']}#{u['grp'][0]['idx']}",
                "sha256": sha256(fp) if fp.exists() else None,
                "x": round(fnum(ab["local_x"]), 2), "y": round(fnum(ab["local_y"]), 2),
                "rel_alt": r["rel_alt"], "gimbal_yaw": r["gimbal_yaw"],
                "gimbal_pitch": r["gimbal_pitch"], "trial": False,
                "dev_seen_thumb": r["rel_path"] in seen})
            out["counts"][g] += 1
    out["counts"] = dict(out["counts"])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "freeze_v1.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    with open(OUT / "per_photo_v1.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rel_path", "group", "cycle", "trial", "dev_seen_thumb", "sha256"])
        for p in out["photos"]:
            w.writerow([p["rel_path"], p["group"], p["cycle"], p["trial"],
                        p["dev_seen_thumb"], p["sha256"]])
    pits = [p for p in out["photos"] if p["gimbal_pitch"] and p["gimbal_pitch"] < -88]
    print(f"  counts={out['counts']} total={len(out['photos'])} nadir={len(pits)}")
    xs = [p["x"] for p in out["photos"]]; ys = [p["y"] for p in out["photos"]]
    print(f"  extent x[{min(xs):.0f},{max(xs):.0f}] y[{min(ys):.0f},{max(ys):.0f}]")
    print(f"  -> {OUT}/freeze_v1.json")


if __name__ == "__main__":
    import sys
    a = sys.argv
    main(*[float(v) for v in a[1:5]], stride=int(a[5]) if len(a) > 5 else 3)
