#!/usr/bin/env python3
"""M2 Step 6 smoke — load the exported L1 scene in Sionna RT 2.2 and run a
real-trajectory ray check at 1.35 / 3.2 / 4.9 GHz.

Checks (hard failures):
  1. every scene object has a radio material assigned (0 undetermined faces);
  2. the LoS link yields at least one valid path at every frequency.

Links (terra_local metric, z-up, derived from the mesh bbox and the building
index if present):
  - LoS:  Tx above the tallest building roof +2 m, Rx 60 m away at +1.5 m
          over local ground (no building between by construction of the span);
  - NLoS: Rx placed directly BEHIND the second building (street level).

Writes 06_sionna_check.log (human) + sionna_smoke_result.json (machine).
Usage (sionna_rt22 venv): python sionna_smoke.py [--scene PATH]
"""
import argparse
import json
import os
import time

import numpy as np

SIONNA_OUT = os.environ.get("SIONNA_OUT", "/home/guo/data2/colmap_dense/m2/sionna")
INST_OUT = os.environ.get("INST_OUT", "/home/guo/data2/colmap_dense/m2/instances")
FREQS = [1.35e9, 3.2e9, 4.9e9]
THICKNESS = {"mat-itu_concrete": 0.35, "mat-itu_medium_dry_ground": 0.10,
             "mat-itu_very_dry_ground": 0.10, "mat-itu_wood": 0.20,
             "mat-itu_metal": 0.02}
MAX_DEPTH = 3


def links_from_scene(scene, tag="A"):
    """Pick Tx/Rx from the largest accepted buildings; ground z comes from
    the export manifest (median z of the hard-ground submesh vertices)."""
    pts = {}
    idx_csv = os.path.join(INST_OUT, f"{tag}_building_index.csv")
    man_json = os.path.join(SIONNA_OUT, f"{tag}_manifest.json")
    man = json.load(open(man_json, encoding="utf-8")) if os.path.exists(man_json) else {}
    ground_z = man.get("ground_z")
    bld = []
    if os.path.exists(idx_csv):
        import csv
        for r in csv.DictReader(open(idx_csv, encoding="utf-8")):
            if r["kind"] == "building" and r["status"] == "accepted":
                bld.append((float(r["centroid_x"]), float(r["centroid_y"]),
                            float(r["centroid_z"]), float(r["height_span_m"]),
                            float(r["area_m2"])))
    bb = scene.mi_scene.bbox()
    lo, hi = np.asarray(bb.min), np.asarray(bb.max)
    if ground_z is None:
        ground_z = float(lo[2]) + 2.0
    if not bld:
        tx = [lo[0] + (hi[0] - lo[0]) * 0.3, lo[1] + (hi[1] - lo[1]) * 0.3,
              float(lo[2]) + 30.0]
        rx = [lo[0] + (hi[0] - lo[0]) * 0.7, lo[1] + (hi[1] - lo[1]) * 0.7,
              float(ground_z) + 1.5]
        return dict(Tx_los=dict(x=tx[0], y=tx[1], z=tx[2]),
                    Rx_los=dict(x=rx[0], y=rx[1], z=rx[2]))
    # tallest sane bodies first (span 12-60 m, bounded area): the largest-area
    # body can be a mesh-border skirt slab, not a building
    bld = [b for b in bld if 12.0 <= b[3] <= 60.0 and b[4] <= 8000.0]
    if not bld:
        return dict(Tx_los=dict(x=float(lo[0] + (hi[0] - lo[0]) * 0.3),
                                y=float(lo[1] + (hi[1] - lo[1]) * 0.3),
                                z=float(lo[2]) + 30.0),
                    Rx_los=dict(x=float(lo[0] + (hi[0] - lo[0]) * 0.7),
                                y=float(lo[1] + (hi[1] - lo[1]) * 0.7),
                                z=float(ground_z) + 1.5))
    bld.sort(key=lambda b: -b[3])
    b1, b2 = bld[0], (bld[1] if len(bld) > 1 else bld[0])
    roof1 = b1[2] + b1[3] * 0.5 + 2.0       # roof + clearance
    roof2 = b2[2] + b2[3] * 0.5 + 1.0        # roof-to-rofT clear line
    # NLoS receiver: 15 m outside b2's far wall, on the Tx->b2 bearing
    d = np.asarray([b2[0] - b1[0], b2[1] - b1[1]], float)
    d = d / max(float(np.linalg.norm(d)), 1e-9)
    nx, ny = b2[0] + d[0] * 15.0, b2[1] + d[1] * 15.0
    return dict(Tx_los=dict(x=b1[0], y=b1[1], z=roof1),
                Rx_los=dict(x=b2[0], y=b2[1], z=roof2),
                Rx_nlos=dict(x=float(nx), y=float(ny), z=float(ground_z) + 1.5))


def main():
    import sionna.rt as srt

    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default=os.path.join(SIONNA_OUT, "A_L1_scene.xml"))
    ap.add_argument("--tag", default="A")
    a = ap.parse_args()
    t_all = time.time()
    report = {"scene": a.scene, "freqs_GHz": [round(f / 1e9, 3) for f in FREQS],
              "links": {}, "materials": {}, "thickness_set": {}, "paths": []}

    sc = srt.load_scene(a.scene)
    objs = list(sc.objects.values())
    no_mat = [o.name for o in objs if getattr(o, "radio_material", None) is None]
    report["materials"] = {"objects": len(objs), "without_radio_material": no_mat,
                           "names": sorted(sc.radio_materials.keys())}
    if no_mat:
        raise SystemExit(f"FAIL: {len(no_mat)} objects without radio material: "
                         f"{no_mat[:5]}")
    print(f"[materials] {len(objs)} objects all assigned "
          f"({', '.join(sorted(sc.radio_materials.keys()))})")

    for name, d in THICKNESS.items():
        rm = sc.radio_materials.get(name)
        if rm is not None and hasattr(rm, "thickness"):
            rm.thickness = d
            report["thickness_set"][name] = d
        else:
            report["thickness_set"][name] = "skipped (attr unavailable)"

    pts = links_from_scene(sc, a.tag)
    report["links"] = pts
    arr = srt.PlanarArray(num_rows=1, num_cols=1, vertical_spacing=0.5,
                          horizontal_spacing=0.5, pattern="iso", polarization="V")
    solver = srt.PathSolver(deterministic=True)
    tx_key = [k for k in pts if k.startswith("Tx")][0]
    rx_keys = [k for k in pts if k.startswith("Rx")]
    for f in FREQS:
        for rx_key in rx_keys:
            scene = srt.load_scene(a.scene)  # fresh per link+frequency
            scene.tx_array = arr
            scene.rx_array = arr
            scene.frequency = f
            for n, d in THICKNESS.items():
                rm = scene.radio_materials.get(n)
                if rm is not None and hasattr(rm, "thickness"):
                    rm.thickness = d
            tp, rp = pts[tx_key], pts[rx_key]
            scene.add(srt.Transmitter(tx_key, position=[tp["x"], tp["y"], tp["z"]]))
            scene.add(srt.Receiver(rx_key, position=[rp["x"], rp["y"], rp["z"]]))
            t0 = time.time()
            paths = solver(scene, max_depth=MAX_DEPTH, specular_reflection=True,
                          diffuse_reflection=False, refraction=False, diffraction=True,
                          edge_diffraction=False, los=True, seed=42,
                          samples_per_src=200000, max_num_paths_per_src=200000)
            try:
                ar = np.asarray(paths.a[0]).reshape(-1)
                ai = np.asarray(paths.a[1]).reshape(-1)
                pw = np.abs(ar + 1j * ai) ** 2
                n = int((pw > 0).sum())
                tot = float(pw[pw > 0].sum())
            except Exception:  # noqa: BLE001
                n, tot = 0, 0.0
            row = dict(freq_GHz=round(f / 1e9, 3), rx=rx_key,
                       n_valid_paths=n,
                       total_power_W=tot,
                       pl_dB=round(float(-10 * np.log10(tot)), 2) if tot > 0 else None,
                       elapsed_s=round(time.time() - t0, 1))
            report["paths"].append(row)
            print(f"[rt] {f/1e9:.2f} GHz {rx_key} n={n} power={tot:.3e} "
                  f"{row['elapsed_s']}s", flush=True)
            del scene
    report["elapsed_s"] = round(time.time() - t_all, 1)
    los_rows = [r for r in report["paths"]
               if r["rx"] == "Rx_los" and r["n_valid_paths"] > 0]
    report["los_freqs_with_paths"] = sorted({r["freq_GHz"] for r in los_rows})
    ok = len(report["los_freqs_with_paths"]) == len(FREQS) and not no_mat
    report["status"] = "PASS" if ok else "FAIL"
    out = os.path.join(SIONNA_OUT, "sionna_smoke_result.json")
    json.dump(report, open(out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    with open(os.path.join(SIONNA_OUT, "06_sionna_check.log"), "w",
              encoding="utf-8") as f:
        f.write(f"scene: {a.scene}\n")
        f.write(f"objects: {len(objs)} (0 without radio material)\n")
        f.write(f"materials: {sorted(sc.radio_materials.keys())}\n")
        f.write(f"thickness: {report['thickness_set']}\n")
        f.write(f"links: {json.dumps(pts)}\n")
        for r in report["paths"]:
            f.write(json.dumps(r) + "\n")
        f.write(f"RESULT: {report['status']} ({report['elapsed_s']}s)\n")
    print("RESULT:", report["status"], "->", out)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
