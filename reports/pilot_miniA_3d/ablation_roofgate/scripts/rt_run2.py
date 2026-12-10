#!/usr/bin/env python3
"""mini-A 最小 RT 验证 + unknown 材质敏感性对照。

用法：
  python rt_run2.py --mode spec                    # 按需求：镜面反射 + 绕射，max_depth=3
  python rt_run2.py --mode diffuse --scatter 0.5   # 补充：开漫散射，量化 unknown 材质影响
"""
import argparse
import csv
import json
import os
import time

import numpy as np
import sionna.rt as srt

REPO = "/home/guo/data/南航读博/19.code/3D-Scene-Construct"
R = f"{REPO}/reports/pilot_miniA_3d/ablation_roofgate"
SCENE = f"{R}/gate4/miniA_C2D_scene.xml"
PTS = f"{R}/gate4/rt_check/points.json"
BASE = f"{R}/gate4/rt_check"
FREQS = [1.35e9, 3.2e9, 4.9e9]
VARIANTS = ["default", "all_very_dry", "all_absorber"]
MAX_DEPTH = 3
UNKNOWN_OBJS = ("sm_unknown_wall_or_high", "sm_unknown_low_flat")


def group_of(name):
    if "NLoS" in name:
        return "NLoS"
    if "_LoS_" in name:
        return "LoS"
    return "low"


def build(scene_path, freq, variant, scatter):
    sc = srt.load_scene(scene_path)
    arr = srt.PlanarArray(num_rows=1, num_cols=1, vertical_spacing=0.5,
                          horizontal_spacing=0.5, pattern="iso", polarization="V")
    sc.tx_array = arr
    sc.rx_array = arr
    sc.frequency = freq
    if scatter:
        for m in list(sc.radio_materials.values()):
            if hasattr(m, "scattering_coefficient"):
                m.scattering_coefficient = scatter
    if variant == "all_very_dry":
        for obj in UNKNOWN_OBJS:
            m = srt.ITURadioMaterial(f"{obj}_switch_vd", itu_type="very_dry_ground",
                                     scattering_coefficient=scatter)
            sc.add(m)
            sc.objects[obj].radio_material = m
    elif variant == "all_absorber":
        for obj in UNKNOWN_OBJS:
            m = srt.AbsorberRadioMaterial(f"{obj}_switch_abs")
            sc.add(m)
            sc.objects[obj].radio_material = m
    return sc


def solve(sc, txs, rxs, scatter):
    for p in txs:
        sc.add(srt.Transmitter(p["name"], position=[p["x"], p["y"], p["z"]]))
    for p in rxs:
        sc.add(srt.Receiver(p["name"], position=[p["x"], p["y"], p["z"]]))
    solver = srt.PathSolver(deterministic=True)
    return solver(sc, max_depth=MAX_DEPTH, specular_reflection=True,
                  diffuse_reflection=bool(scatter), refraction=False,
                  diffraction=True, edge_diffraction=False, los=True, seed=42,
                  samples_per_src=200000, max_num_paths_per_src=200000)


def extract(paths, sc, num_rx, num_tx):
    a = paths.a
    ar = np.array(a[0]).reshape(num_rx, num_tx, -1)
    ai = np.array(a[1]).reshape(num_rx, num_tx, -1)
    pw = np.abs(ar + 1j * ai) ** 2
    tau = np.array(paths.tau).reshape(num_rx, num_tx, -1)
    valid = np.array(paths.valid).reshape(num_rx, num_tx, -1)
    obj = np.array(paths.objects).reshape(MAX_DEPTH, num_rx, num_tx, -1)
    ids = {s.id(): i for i, s in enumerate(sc.mi_scene.shapes())}
    unk = sorted({ids[n] for n in UNKNOWN_OBJS if n in ids})
    out = []
    for i in range(num_rx):
        row = []
        for j in range(num_tx):
            m = valid[i, j] & (pw[i, j] > 0)
            p = pw[i, j][m]
            t = tau[i, j][m]
            if len(p) == 0:
                row.append(dict(n=0, power=0.0, pl=None, tau=None, p_unk=0.0, share=None))
                continue
            tot = float(p.sum())
            mean_t = float((p * t).sum() / tot)
            rms = float(np.sqrt(max((p * t ** 2).sum() / tot - mean_t ** 2, 0.0)))
            o = obj[:, i, j, :][:, m]
            touched = np.isin(o, unk).any(axis=0) if unk else np.zeros(len(p), bool)
            p_unk = float(p[touched].sum())
            row.append(dict(n=int(len(p)), power=tot, pl=float(-10 * np.log10(tot)),
                            tau=rms * 1e9, p_unk=p_unk,
                            share=float(p_unk / tot) if tot > 0 else None))
        out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["spec", "diffuse"], default="spec")
    ap.add_argument("--scatter", type=float, default=0.0)
    args = ap.parse_args()
    scatter = args.scatter if args.mode == "diffuse" else 0.0
    outdir = f"{BASE}/{args.mode}" if args.mode == "spec" else f"{BASE}/diffuse_S{scatter}"
    os.makedirs(outdir, exist_ok=True)

    pts = json.load(open(PTS))["points"]
    txs = [p for p in pts if p["name"].startswith("Tx")]
    rxs = [p for p in pts if p["name"].startswith("Rx")]
    rows = []
    t_all = time.time()
    for variant in VARIANTS:
        for f in FREQS:
            sc = build(SCENE, f, variant, scatter)
            t0 = time.time()
            paths = solve(sc, txs, rxs, scatter)
            res = extract(paths, sc, len(rxs), len(txs))
            print(f"[{variant}] {f/1e9:.2f} GHz  {time.time()-t0:5.1f}s  "
                  f"n={[r['n'] for rr in res for r in rr]}", flush=True)
            for i, rxp in enumerate(rxs):
                for j, txp in enumerate(txs):
                    d = res[i][j]
                    rows.append(dict(mode=args.mode, scatter=scatter, variant=variant,
                                     freq_GHz=round(f / 1e9, 3), tx=txp["name"], rx=rxp["name"],
                                     group=group_of(rxp["name"]), n_paths=d["n"],
                                     power_W=f"{d['power']:.6e}",
                                     pl_dB="" if d["pl"] is None else round(d["pl"], 3),
                                     tau_rms_ns="" if d["tau"] is None else round(d["tau"], 2),
                                     p_unknown_W=f"{d['p_unk']:.6e}",
                                     unknown_share_pct="" if d["share"] is None else round(100 * d["share"], 3)))
            del sc

    with open(f"{outdir}/rt_results.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    base = {(r["freq_GHz"], r["tx"], r["rx"]): r for r in rows if r["variant"] == "default"}
    d_rows = []
    for r in rows:
        if r["variant"] == "default":
            continue
        b = base[(r["freq_GHz"], r["tx"], r["rx"])]
        dpl = (float(r["pl_dB"]) - float(b["pl_dB"])) if (r["pl_dB"] != "" and b["pl_dB"] != "") else ""
        dtau = (float(r["tau_rms_ns"]) - float(b["tau_rms_ns"])) if (r["tau_rms_ns"] != "" and b["tau_rms_ns"] != "") else ""
        d_rows.append(dict(variant=r["variant"], freq_GHz=r["freq_GHz"], group=r["group"],
                           tx=r["tx"], rx=r["rx"], pl_default=b["pl_dB"], pl_variant=r["pl_dB"],
                           dPL_dB="" if dpl == "" else round(dpl, 3),
                           tau_default=b["tau_rms_ns"], tau_variant=r["tau_rms_ns"],
                           dtau_ns="" if dtau == "" else round(dtau, 2),
                           base_unknown_share_pct=b["unknown_share_pct"]))
    with open(f"{outdir}/rt_delta_vs_default.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(d_rows[0].keys()))
        w.writeheader(); w.writerows(d_rows)

    def agg(sel):
        if not sel:
            return None
        v = [float(x) for x in sel]
        return dict(n=len(v), mean=round(float(np.mean(v)), 2),
                    median=round(float(np.median(v)), 2),
                    min=round(float(np.min(v)), 2), max=round(float(np.max(v)), 2))

    summ = {}
    for v in VARIANTS:
        for f in sorted({r["freq_GHz"] for r in rows}):
            for g in ("LoS", "NLoS", "low"):
                sel = [r for r in rows if r["variant"] == v and r["freq_GHz"] == f and r["group"] == g]
                ok = [r for r in sel if r["pl_dB"] != ""]
                dl = [r for r in d_rows if r["variant"] == v and r["freq_GHz"] == f and r["group"] == g]
                summ[f"{v}|{f}|{g}"] = dict(
                    n_links=len(sel), n_with_paths=len(ok),
                    pl_mean=round(float(np.mean([float(r["pl_dB"]) for r in ok])), 2) if ok else None,
                    tau_mean=round(float(np.mean([float(r["tau_rms_ns"]) for r in ok])), 1) if ok else None,
                    unknown_share_mean=round(float(np.mean([float(r["unknown_share_pct"]) for r in ok])), 2) if ok else None,
                    dPL=agg([r["dPL_dB"] for r in dl if r["dPL_dB"] != ""]),
                    dtau=agg([r["dtau_ns"] for r in dl if r["dtau_ns"] != ""]),
                )
    json.dump(dict(mode=args.mode, scatter=scatter, freqs_GHz=[round(f / 1e9, 3) for f in FREQS],
                   max_depth=MAX_DEPTH, solver="PathSolver(deterministic=True)",
                   specular=True, diffuse=bool(scatter), diffraction=True,
                   edge_diffraction=False, refraction=False, los=True, seed=42,
                   arrays="PlanarArray 1x1 iso V", variants=VARIANTS,
                   note="dPL>0 表示该组材质更差（接收功率更低）",
                   summary=summ), open(f"{outdir}/rt_summary.json", "w"), ensure_ascii=False, indent=2)
    print("done", round(time.time() - t_all, 1), "s ->", outdir)


if __name__ == "__main__":
    main()
