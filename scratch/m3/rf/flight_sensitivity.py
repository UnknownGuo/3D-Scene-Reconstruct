#!/usr/bin/env python3
"""Light three-band flight-track material sensitivity (dev split only).

For each band, pick a deterministic stride-subsample of development-split,
rt_eligible, in-geometry seconds from the prepared flight table. For each of
the four material ablation scenarios, run Sionna on the frozen M2 L1 scene
with Tx at the per-second trajectory position and the band's fixed Rx, and
record total power, path count, LoS presence (shortest delay vs geometric
LoS delay) and power-weighted mean delay. No absolute comparison to the
level-corrected measurements; scenario deltas are relative within this scene.
"""
import csv
import json
import os
import time

import numpy as np
import mitsuba as mi

mi.set_variant("llvm_ad_mono_polarized")
import sionna.rt as srt  # noqa: E402

XML = os.environ.get("SCENE_XML", "/home/guo/data2/colmap_dense/m2/sionna_aug/A_L1_scene.xml")
OUT = os.environ.get("RF_OUT", "/home/guo/data2/colmap_dense/m3_20261215/rf")
FLIGHTS = os.environ.get("FLIGHTS_CSV", os.path.join(OUT, "flights", "samples_all.csv"))
FREQS = [1.35e9, 3.2e9, 4.9e9]
PER_BAND = 12
THICKNESS = {"itu_concrete": .35, "itu_medium_dry_ground": .10, "itu_very_dry_ground": .10,
             "itu_wood": .20, "itu_metal": .02, "unknown_wall_or_high": .35,
             "unknown_low_flat": .10, "water_placeholder": .01}
SCENARIOS = {"baseline": [], "remove_wood_proxy": ["itu_wood"],
             "remove_metal_proxy": ["itu_metal"],
             "remove_unknown_conservative_proxy": ["unknown_wall_or_high", "unknown_low_flat"]}


def select_points(rows):
    picked = {}
    for f in FREQS:
        band = f / 1e9
        sub = [r for r in rows
               if abs(float(r["freq_GHz"]) - band) < 1e-9
               and r["split"] == "development" and r["rt_eligible"] == "True"
               and r["tx_in_E_geometry"] == "True" and r["rx_in_E_geometry"] == "True"]
        sub.sort(key=lambda r: int(r["second"]))
        step = max(1, len(sub) // PER_BAND)
        picked[band] = sub[::step][:PER_BAND]
    return picked


def simulate(rows, picked, rx_used):
    arr = srt.PlanarArray(num_rows=1, num_cols=1, vertical_spacing=.5, horizontal_spacing=.5,
                          pattern="iso", polarization="V")
    solver = srt.PathSolver(deterministic=True)
    out = {}
    t0 = time.perf_counter()
    for scen, drop in SCENARIOS.items():
        out[scen] = []
        for f in FREQS:
            band = f / 1e9
            rx_z = float(rx_used[str(band)]["rx_z_used"])
            sc = srt.load_scene(XML)
            sc.tx_array = arr
            sc.rx_array = arr
            for n, d in THICKNESS.items():
                rm = sc.radio_materials.get(n)
                if rm is None:
                    continue
                rm.thickness = float(d)
            for obj in list(sc.objects.values()):
                if obj.radio_material and obj.radio_material.name in drop:
                    sc.remove(obj.name)
            r0 = picked[band][0]
            sc.add(srt.Transmitter("Tx", position=[float(r0["tx_x_m"]), float(r0["tx_y_m"]),
                                                   float(r0["tx_z_m"])]))
            sc.add(srt.Receiver("Rx", position=[float(r0["rx_x_m"]), float(r0["rx_y_m"]),
                                                 rx_z]))
            tx = sc.get("Tx")
            rx = sc.get("Rx")
            for r in picked[band]:
                txx = [float(r["tx_x_m"]), float(r["tx_y_m"]), float(r["tx_z_m"])]
                rxx = [float(r["rx_x_m"]), float(r["rx_y_m"]), rx_z]
                tx.position = txx
                rx.position = rxx
                sc.frequency = f
                paths = solver(sc, max_depth=3, specular_reflection=True, diffuse_reflection=False,
                               refraction=False, diffraction=True, edge_diffraction=False,
                               los=True, seed=42, samples_per_src=200000,
                               max_num_paths_per_src=200000)
                re = np.asarray(paths.a[0]); im = np.asarray(paths.a[1])
                amp2 = re ** 2 + im ** 2
                pw = float(np.sum(amp2))
                tau = np.asarray(paths.tau).reshape(-1)
                w = amp2.reshape(-1)
                npath = int(tau.size)
                geom_tau = float(np.linalg.norm(np.asarray(txx) - np.asarray(rxx)) / 299792458.0)
                has_los = bool(npath > 0 and float(np.min(tau)) <= geom_tau * 1.001 + 1e-12)
                mean_tau = float(np.sum(tau * w) / max(pw, 1e-300)) if npath else None
                rec = dict(second=int(r["second"]), tx=txx, rx=rxx,
                           power_W=pw, pl_dB=float(-10 * np.log10(pw)) if pw > 0 else None,
                           n_paths=npath, has_los=has_los,
                           mean_delay_ns=(mean_tau * 1e9 if mean_tau is not None else None))
                out[scen].append(dict(band=band, **rec))
            print(f"[flight-sens] {scen} {band} GHz done {time.perf_counter() - t0:.0f}s", flush=True)
            del sc
    return out


def summarize(out):
    base = {}
    for row in out["baseline"]:
        base[(row["band"], row["second"])] = row
    summary = {}
    for scen, rows in out.items():
        if scen == "baseline":
            continue
        per = {}
        for row in rows:
            b = base[(row["band"], row["second"])]
            band = str(row["band"])
            s = per.setdefault(band, dict(n=0, dpl=[], flips=0, npath_change=0, ddelay=[]))
            s["n"] += 1
            if row["pl_dB"] is not None and b["pl_dB"] is not None:
                s["dpl"].append(row["pl_dB"] - b["pl_dB"])
            if bool(row["has_los"]) != bool(b["has_los"]):
                s["flips"] += 1
            if row["n_paths"] != b["n_paths"]:
                s["npath_change"] += 1
            if row["mean_delay_ns"] is not None and b["mean_delay_ns"] is not None:
                s["ddelay"].append(abs(row["mean_delay_ns"] - b["mean_delay_ns"]))
        per_out = {}
        for band, s in per.items():
            d = np.asarray(s["dpl"]) if s["dpl"] else np.zeros(0)
            dd = np.asarray(s["ddelay"]) if s["ddelay"] else np.zeros(0)
            per_out[band] = dict(n=s["n"], median_abs_dPL_dB=float(np.median(np.abs(d))) if d.size else None,
                                 max_abs_dPL_dB=float(np.max(np.abs(d))) if d.size else None,
                                 los_flips=s["flips"], pathcount_changes=s["npath_change"],
                                 median_abs_dDelay_ns=float(np.median(dd)) if dd.size else None,
                                 max_abs_dDelay_ns=float(np.max(dd)) if dd.size else None)
        summary[scen] = per_out
    return summary


def main():
    rows = list(csv.DictReader(open(FLIGHTS, encoding="utf-8-sig")))
    rx_used = json.load(open(os.path.join(OUT, "rx_surface_check.json")))
    picked = select_points(rows)
    print("picked:", {k: len(v) for k, v in picked.items()}, flush=True)
    out = simulate(rows, picked, rx_used)
    report = dict(schema="m3_rf_flight_sensitivity_v1", scene=XML,
                  rx_z_used=rx_used,
                  selection="development split, rt_eligible, tx/rx in E geometry, stride-subsampled",
                  frequencies_GHz=[f / 1e9 for f in FREQS],
                  scenarios={k: v for k, v in out.items()},
                  summary=summarize(out),
                  caveats=["Relative within-scene ablation only; measurement levels are level-corrected.",
                           "1.35 and 4.9 GHz survey RX z sits ~7 m below the L1 mesh surface (buried) and is lifted to surface+1.5 m at the same XY; 3.2 GHz keeps the survey z (clearance 1.66 m).",
                           "M2 material submeshes aggregate semantic classes; metal removal also removes metal roofs.",
                           "wood submesh is a vegetation proxy, not independently classified trees.",
                           "Single fixed Rx per band, Tx on the measured trajectory (dev split only)."])
    path = os.path.join(OUT, "flight_sensitivity.json")
    with open(path, "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report["summary"], indent=1))
    print("written", path)


if __name__ == "__main__":
    main()
