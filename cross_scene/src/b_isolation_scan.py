#!/usr/bin/env python3
"""T02 step 1: B-zone isolation scan from existing metadata only."""
import csv, math
from pathlib import Path

GATE = Path.home() / "data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/sfm_branch/gate1"
FRAMES = Path.home() / "data2/colmap_dense/m1/frames.csv"


def read_list(p):
    return [l.strip() for l in open(p) if l.strip()]


def read_audit(p):
    return {r["file"]: r for r in csv.DictReader(open(p))}


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def main():
    A = read_list(GATE / "A/image_list.txt")
    B = read_list(GATE / "B/image_list.txt")
    a_set, b_set = set(A), set(B)
    inter = a_set.intersection(b_set)
    print(f"A list={len(A)} unique={len(a_set)}  B list={len(B)} unique={len(b_set)}  AB-intersection={len(inter)}")

    splits = {}
    for r in csv.DictReader(open(FRAMES)):
        splits.setdefault(r["split"], []).append(r["relative_path"])
    for k, v in sorted(splits.items()):
        print(f"frames.csv split[{k}]={len(v)} (unique {len(set(v))})")

    audit_a = read_audit(GATE / "A/01_rtk_audit.csv")
    audit_b = read_audit(GATE / "B/01_rtk_audit.csv")
    print(f"audit A rows={len(audit_a)}  audit B rows={len(audit_b)}")

    test_paths = set(splits.get("test", []))
    a_test = sorted(p for p in test_paths if p in audit_a)
    missing_meta = test_paths.difference(audit_a)
    print(f"A sealed test={len(test_paths)} with-metadata={len(a_test)} missing-metadata={len(missing_meta)}")
    if missing_meta:
        print("  missing sample:", sorted(missing_meta)[:5])

    tpos = []
    for p in a_test:
        r = audit_a[p]
        tpos.append((p, fnum(r["local_x"]), fnum(r["local_y"]), fnum(r["xmp_alt_abs"]),
                     fnum(r["gimbal_pitch"]), fnum(r["xmp_lat"]), fnum(r["xmp_lon"])))
    alt = [t[3] for t in tpos if t[3] is not None]
    pit = [t[4] for t in tpos if t[4] is not None]
    xs = [t[1] for t in tpos if t[1] is not None]
    ys = [t[2] for t in tpos if t[2] is not None]
    if xs:
        print(f"A-test local x=[{min(xs):.0f},{max(xs):.0f}] y=[{min(ys):.0f},{max(ys):.0f}] "
              f"alt_abs=[{min(alt):.1f},{max(alt):.1f}] pitches={sorted(set(round(p) for p in pit))}")

    cand = [p for p in B if p not in a_set]
    print(f"B candidates after path-isolation={len(cand)}")
    with_meta = [p for p in cand if p in audit_b]
    print(f"  with audit metadata={len(with_meta)}")
    bxs = [fnum(audit_b[p]["local_x"]) for p in with_meta]
    bys = [fnum(audit_b[p]["local_y"]) for p in with_meta]
    balt = [fnum(audit_b[p]["xmp_alt_abs"]) for p in with_meta]
    print(f"B cand x=[{min(bxs):.0f},{max(bxs):.0f}] y=[{min(bys):.0f},{max(bys):.0f}] alt=[{min(balt):.1f},{max(balt):.1f}]")

    if xs:
        dmin_all = []
        for p in with_meta:
            bx, by = fnum(audit_b[p]["local_x"]), fnum(audit_b[p]["local_y"])
            d = min(math.hypot(bx - tx, by - ty) for tx, ty in zip(xs, ys))
            dmin_all.append((d, p))
        dmin_all.sort()
        ds = [d for d, _ in dmin_all]
        print(f"B cand dist-to-nearest-A-test: min={ds[0]:.0f} p10={ds[len(ds)//10]:.0f} "
              f"median={ds[len(ds)//2]:.0f} max={ds[-1]:.0f}")
        for thr in (200, 400, 600, 800, 1000):
            n = sum(1 for d in ds if d > thr)
            print(f"  dist>{thr}m: {n} ({100*n/len(ds):.0f}%)")
        print("closest 5:", [(f"{d:.0f}m", p.split("/")[-1]) for d, p in dmin_all[:5]])
        # cluster A-test points coarsely for reporting
        cells = {}
        for tx, ty in zip(xs, ys):
            cells[(int(tx // 100), int(ty // 100))] = cells.get((int(tx // 100), int(ty // 100)), 0) + 1
        print("A-test 100m-cells (count):", sorted(cells.items(), key=lambda kv: -kv[1])[:12])


if __name__ == "__main__":
    main()
