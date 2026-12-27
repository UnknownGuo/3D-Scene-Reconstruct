"""Supplement acceptance evidence without changing the signed scene assets."""
from pathlib import Path
from collections import Counter

import numpy as np
from core import P, load, req, save, sha, sites
from exchange import read
from inspect_bodies import cgal, inspect

batch = Path(__file__).resolve().parents[1]
evidence = batch / "evidence"


def plane_error(v, triangles):
    xyz = v[np.unique(triangles)]
    local = xyz - xyz.mean(axis=0, dtype=np.float64)
    n = np.linalg.svd(local, full_matrices=False)[2][-1]
    return float(abs(local @ n).max())


def run():
    source = P / "buildings/final4h"
    fit = load(evidence / "stage2_decisions.json")
    one = load(evidence / "stage1_receipt.json")
    two = load(evidence / "stage2_receipt.json")
    row_keys = {(r["site"],r["id"]):r for r in fit["rows"]}
    fn = cgal()
    samples = {}
    visibility_sources = {}
    curve = []
    planar = {"skylight":[], "wall":[]}
    median_flags = []
    insufficient_walls = []
    recovery = {}
    for site in sites:
        old = P / ("revision2/release/stage1" if site=="reservoir" else "outputs/release/stage1")
        measured = inspect(old, site, fn)
        req(measured["manifest"] == one["sites"][site]["manifest"], f"stage1 asset drift {site}")
        req(all(not measured["summary"][k]["topology"] for k in ("all","auxiliary")),
            f"stage1 direct topology {site}")
        save(evidence / f"stage1/{site}.bodies_direct.json", measured)
        current = load(evidence / f"stage2/{site}.bodies_direct.json")
        req(current["manifest"] == two["sites"][site]["manifest"]
            and not current["summary"]["changed"]["wall"]["violations"], (site,"wall audit"))
        recovery[site] = dict(over_1mm_old_auxiliary=current["summary"]["auxiliary"]["roof"]["violations"],
                              peak_m=current["summary"]["auxiliary"]["roof"]["peak_m"])
        samples[site] = Counter(reason for r in fit["rows"] if r["site"]==site and not r["promoted"]
                                for reason in r["reasons"])
        if site == "reservoir":
            continue
        # Bind the per-building ray record to the release's exact source groups,
        # then verify its admitted cohort and serious conflict counts.
        record = P / f"buildings/historical4h/{site}/ready.json"
        ray = load(record)
        manifest = load(batch / f"release/extracted/{site}/stage2/rt/manifest.json")
        req(Path(ray["base"]) == source/"base" and Path(ray["overlay"]) == source/"lod22"
            and ray["terrain"] == one["sites"][site]["terrain_sha"]
            and manifest["assembly_receipts"]["terrain"] == sha(P/"terrain/final4h/out"/site/"ready.json"),
            (site,"ray source bindings"))
        req(manifest["assembly_receipts"]["building"] == sha(source/"base"/site/"ready.json")
            and manifest["assembly_receipts"]["replacement"] == sha(source/"lod22"/site/"ready.json"),
            (site,"final manifest source receipts"))
        req(set(row["id"] for row in ray["rows"]) == {key[1] for key in row_keys if key[0]==site}
            and {row["id"] for row in ray["rows"] if row["adopted"]} == set(manifest["building_updates"]),
            (site,"visibility roster"))
        for row in ray["rows"]:
            req(row["added_vs_original_scene_serious"] == row["added_vs_joint_neighbors_serious"] == 0,
                (site,row["id"],"new serious occlusion"))
        visibility_sources[site] = dict(ray_record=sha(record), final_manifest=two["sites"][site]["manifest"],
                                   ready_base=manifest["assembly_receipts"]["building"],
                                   ready_lod22=manifest["assembly_receipts"]["replacement"])
        for uid in manifest["building_updates"]:
            r = row_keys[site,uid]
            volume = read(source/"lod22"/site/(uid+".npz"),coded=True)
            v, f = volume["v"], volume["f"]
            req(v.dtype==np.float64,(site,uid,"source precision"))
            for grp in np.unique(volume["groups"]):
                name = volume["meta"]["group_names"][str(grp)]
                typ = name.split("_",1)[0]
                if typ in planar:
                    plan = plane_error(v, f[volume["groups"]==grp])
                    planar[typ].append(dict(site=site,id=uid,group=name,max_m=plan))
            roof_fit = volume["meta"]["fit"]
            if "sagitta_limit" in roof_fit and "modeling_p90" in roof_fit:
                curve.append(dict(site=site,id=uid,n=roof_fit["n"],
                      measured_fit_median_m=roof_fit["modeling_med"], measured_fit_p90_m=roof_fit["modeling_p90"],
                      model_discretization_m=roof_fit["sagitta_limit"]))
            for surface in ("roof","wall"):
                info = r["stats"][surface]
                b, a = info["before"],info["after"]
                if a["n"] < 12:
                    insufficient_walls.append(f"{site}/{uid}/{surface}")
                    continue
                delta = a["mean_clipped_1m"] - b["mean_clipped_1m"]
                req(delta <= r["noise_m"],(site,uid,surface,"frozen mean residual gate",delta))
                change = a["med"] - b["med"]
                if change > r["noise_m"]:
                    median_flags.append(dict(site=site,id=uid,surface=surface,n=a["n"],
                         median_change_m=change, clipped_mean_change_m=delta, noise_m=r["noise_m"]))
        print(site, "stage1 CGAL passed; stage2 extra evidence bound", flush=True)
    contrast = load(P/"qa/release/contrast.json")
    req(contrast["passed"] and contrast["parent"] == two["sites"][contrast["site"]]["manifest"],
        "optional split mode binding")
    req(all(p["on"]["pass_physics"] and (p["type"]!="diffraction" or not p["off"]["pass_physics"])
            for p in contrast["probes"]), "optional split mode proof")
    output = dict(visibility=visibility_sources, split_proof_sha=sha(P/"qa/release/contrast.json"),
              fallback_reasons=samples, auxiliary=recovery, insufficient_surface=insufficient_walls,
              surface_median_flags=median_flags, curves=curve,
              additional_groups={n:dict(count=len(g), max_m=max(r["max_m"] for r in g),
                   exceed=[r for r in g if r["max_m"]>.001])for n,g in planar.items()})
    save(evidence / "review_followup.json",output)
    print("Extra checks", [(k,len(g)) for k,g in planar.items()], "median warnings",len(median_flags), flush=True)


if __name__ == "__main__":
    run()
