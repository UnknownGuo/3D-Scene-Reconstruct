#!/usr/bin/env python3
"""Prepare per-second flight references from explicit input paths."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import numpy as np

FIELDS = [
    "second",
    "time_basis",
    "freq_GHz",
    "stem",
    "tx_x_m",
    "tx_y_m",
    "tx_z_m",
    "rx_x_m",
    "rx_y_m",
    "rx_z_m",
    "tx_minus_rx_z_m",
    "metric_pl_meas",
    "metric_ds_ns",
    "metric_mean_delay_ns",
    "metric_k_pdp_db",
    "metric_n_mpc",
    "n_frames",
    "valid_sec",
    "clipped",
    "levelfix",
    "quality_status",
    "tx_in_E_geometry",
    "rx_in_E_geometry",
    "tx_rx_segment_in_E_geometry",
    "whole_flight_tx_xy_in_E_geometry",
    "rt_eligible",
    "time_block",
    "split",
    "phase_convention",
]
METRICS = ("pl_meas", "ds_ns", "mean_delay_ns", "k_pdp_db", "n_mpc")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def inside(mask, g, x, y):
    ix = int(math.floor((x - g["x0"]) / g["step"]))
    iy = int(math.floor((y - g["y0"]) / g["step"]))
    return 0 <= iy < mask.shape[0] and 0 <= ix < mask.shape[1] and bool(mask[iy, ix])


def seg_inside(mask, g, a, b):
    d = math.hypot(b[0] - a[0], b[1] - a[1])
    n = max(1, int(math.ceil(d / (g["step"] * 0.5))))
    return all(
        inside(mask, g, a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n)
        for i in range(n + 1)
    )


def split(seconds, fraction=0.2, guard=2):
    cut = int(len(seconds) * (1 - fraction))
    return [
        ("guard" if cut - guard <= i < cut + guard else "development" if i < cut else "frozen_test")
        for i in range(len(seconds))
    ]


def run(flights_csv, obs_csv, mask_npz, summary_json, outdir, test_fraction=0.2, guard=2, block=10):
    obs = {}
    with open(obs_csv, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            k = (r["stem"], int(r["second"]))
            if k in obs:
                raise ValueError(f"duplicate observation key {k}")
            obs[k] = r
    with np.load(mask_npz, allow_pickle=False) as z:
        if "geometry" not in z:
            raise ValueError("coverage has no geometry mask")
        mask = z["geometry"].astype(bool)
    summ = json.load(open(summary_json))
    g = summ["grid"]
    if mask.shape != (int(g["ny"]), int(g["nx"])):
        raise ValueError("coverage mask/grid dimensions mismatch")
    allrows = []
    meta = {
        "schema": "m3_rf_flights_v1",
        "coordinate_policy": "preserve input coordinates; no shift or fitting",
        "phase_convention": "peak-aligned PDP-derived power/delay; no absolute carrier phase",
        "inputs": {},
        "flights": [],
    }
    for path in flights_csv:
        with np.load(path, allow_pickle=False) as z:
            req = {"second", "tx", "rx", "freq_hz", "n_frames", "stem"}
            if not req.issubset(z.files):
                raise ValueError(f"{path}: missing {req - set(z.files)}")
            sec = z["second"].astype(int)
            tx = z["tx"].astype(float)
            rx = z["rx"].astype(float)
            nf = z["n_frames"].astype(int)
            stem = str(z["stem"].item())
            freq = float(z["freq_hz"]) / 1e9
        if tx.shape != (len(sec), 3) or rx.shape != (3,) or nf.shape != (len(sec),):
            raise ValueError(f"{path}: array shape mismatch")
        if not len(sec) or np.any(np.diff(sec) != 1):
            raise ValueError(f"{path}: noncontiguous seconds")
        if not np.isfinite(tx).all() or not np.isfinite(rx).all() or np.any(nf <= 0):
            raise ValueError(f"{path}: invalid coordinates/frame counts")
        trk = np.array([inside(mask, g, p[0], p[1]) for p in tx])
        whole = bool(trk.all())
        rxok = inside(mask, g, rx[0], rx[1])
        splits = split(sec, test_fraction, guard)
        fr = []
        for i, s in enumerate(sec):
            r = obs.get((stem, int(s)))
            if r is None:
                raise ValueError(f"{path}: missing observation {stem}/{s}")
            if abs(float(r["f_ghz"]) - freq) > 1e-6:
                raise ValueError(f"{path}: frequency mismatch at {s}")
            if int(r["n_frames"]) != nf[i]:
                raise ValueError(f"{path}: frame mismatch {stem}/{s}")
            valid = r["valid_sec"].lower() in ("true", "1")
            clip = r["clipped"].lower() in ("true", "1")
            txok = bool(trk[i])
            segok = seg_inside(mask, g, rx, tx[i])
            flags = []
            if not valid:
                flags.append("quality_invalid")
            if clip:
                flags.append("clipped")
            if not txok:
                flags.append("tx_outside_E_geometry")
            if not rxok:
                flags.append("rx_outside_E_geometry")
            if not segok:
                flags.append("tx_rx_xy_segment_outside_E_geometry")
            if splits[i] == "guard":
                flags.append("split_guard")
            if r.get("levelfix", "").lower() in ("true", "1"):
                flags.append("absolute_level_uncalibrated")
            eligible = valid and not clip and txok and rxok and segok and splits[i] != "guard"
            row = {
                "second": int(s),
                "time_basis": "relative_second_from_window_start",
                "freq_GHz": freq,
                "stem": stem,
                "tx_x_m": tx[i, 0],
                "tx_y_m": tx[i, 1],
                "tx_z_m": tx[i, 2],
                "rx_x_m": rx[0],
                "rx_y_m": rx[1],
                "rx_z_m": rx[2],
                "tx_minus_rx_z_m": tx[i, 2] - rx[2],
                "n_frames": int(nf[i]),
                "valid_sec": valid,
                "clipped": clip,
                "levelfix": r.get("levelfix", ""),
                "quality_status": ";".join(flags) or "quality_ok",
                "tx_in_E_geometry": txok,
                "rx_in_E_geometry": rxok,
                "tx_rx_segment_in_E_geometry": segok,
                "whole_flight_tx_xy_in_E_geometry": whole,
                "rt_eligible": eligible,
                "time_block": int(s) // block,
                "split": splits[i],
                "phase_convention": "peak-aligned averaged PDP; phase-invariant",
            }
            for m in METRICS:
                row["metric_" + m] = r.get(m, "")
            fr.append(row)
            allrows.append(row)
        meta["inputs"][str(path)] = {
            "sha256": sha(path),
            "stem": stem,
            "freq_GHz": freq,
            "rows": len(sec),
            "second_min": int(sec[0]),
            "second_max": int(sec[-1]),
            "frames_sum": int(nf.sum()),
            "tx_z_minus_rx_z_min_m": float((tx[:, 2] - rx[2]).min()),
            "tx_z_minus_rx_z_max_m": float((tx[:, 2] - rx[2]).max()),
            "rx_xyz_m": rx.tolist(),
            "tx_inside_fraction": float(trk.mean()),
            "whole_flight_inside_E_geometry": whole,
            "rx_inside_E_geometry": rxok,
        }
        meta["flights"].append(
            {
                "stem": stem,
                "rows": len(fr),
                "rt_eligible": sum(r["rt_eligible"] for r in fr),
                "valid_unclipped": sum(r["valid_sec"] and not r["clipped"] for r in fr),
                "splits": {
                    k: sum(r["split"] == k for r in fr)
                    for k in ("development", "guard", "frozen_test")
                },
                "whole_flight_inside_E_geometry": whole,
            }
        )
    os.makedirs(outdir, exist_ok=True)
    out = Path(outdir) / "samples_all.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(allrows)
    meta["outputs"] = {
        "samples_all.csv_sha256": sha(out),
        "coverage_masks_sha256": sha(mask_npz),
        "observations_sha256": sha(obs_csv),
    }
    json.dump(meta, open(Path(outdir) / "metadata.json", "w"), indent=2)
    with open(Path(outdir) / "curve_anomalies.md", "w") as f:
        f.write(
            "# Flight quality and coordinate review\n\nCoordinates are retained verbatim. No local-height correction or model fit is applied. RX vs local mesh surface observations must be reviewed separately; they are flags, not grounds for moving or deleting data. Absolute level-corrected PL is invalid. Development-only diagnostics; frozen-test rows must not inform bias estimates.\n\n"
        )
        for x in meta["flights"]:
            f.write(
                f"- {x['stem']}: {x['rows']} s, {x['rt_eligible']} eligible; whole TX route in E={x['whole_flight_inside_E_geometry']}; splits={x['splits']}\n"
            )
    return meta


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--flight-npz", action="append", required=True)
    p.add_argument("--observations-csv", required=True)
    p.add_argument("--coverage-npz", required=True)
    p.add_argument("--coverage-summary", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--test-fraction", type=float, default=0.2)
    p.add_argument("--guard-seconds", type=int, default=2)
    p.add_argument("--block-seconds", type=int, default=10)
    a = p.parse_args()
    if not 0.05 <= a.test_fraction <= 0.5 or a.guard_seconds < 0 or a.block_seconds < 1:
        p.error("invalid split parameters")
    print(
        json.dumps(
            run(
                a.flight_npz,
                a.observations_csv,
                a.coverage_npz,
                a.coverage_summary,
                a.output_dir,
                a.test_fraction,
                a.guard_seconds,
                a.block_seconds,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
