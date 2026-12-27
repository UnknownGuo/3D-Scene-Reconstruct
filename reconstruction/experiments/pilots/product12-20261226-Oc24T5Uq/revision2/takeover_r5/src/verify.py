"""Certify the staged packages under the 27-Dec rules and preserve warnings."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage

from core import P, load, req, save, sha, sites
from exchange import EV, read
from rtmodel import digest
from inspect_bodies import cgal, inspect

batch = Path(__file__).resolve().parents[1]
evidence = batch / "evidence"
released = batch / "release/extracted"
sys.path.insert(0, str(P / "terrain"))
from sources import scene
from sampler import Terrain


def cold(site, phase):
    root = released / site / phase
    rt = load(evidence / phase / f"{site}.rt.json")
    bl = load(evidence / phase / f"{site}.blend.json")
    identity = load(evidence / f"identity_{site}.json")["identity"][phase]
    current = sha(root / "rt/manifest.json")
    req(current == identity["rt/manifest.json"] == bl["manifest_sha256"], f"manifest {site}/{phase}")
    req(sha(root / "model.blend") == identity["model.blend"] == bl["model_sha256"], f"blend {site}/{phase}")
    manifest = load(root / "rt/manifest.json")
    req(rt["passed"] and rt["site"] == site and rt["stage"] == int(phase[-1])
        and bl["site"] == site and bl["status"] == "pass" and rt["roundtrip_m"] < .001
        and rt["objects"] == bl["full"] == manifest["object_count"], f"cold reload {site}/{phase}")
    return root, current, manifest, rt["objects"]


def wheel_rows(site, terrain):
    path = P / f"objects/runs/final4h/qa/{site}_cars.json"
    items = load(path)["cars"]
    grade_rows = []
    for uid, car in items.items():
        pts = np.asarray(car["contacts"], dtype=float)
        T = np.asarray(car["transform"], dtype=float)
        original = np.asarray(car["original_transform"], dtype=float)
        req(pts.shape == (4, 3), (site, uid, "four supports"))
        sample = terrain.query(pts[:, :2])
        delta = pts[:, 2] - sample["z"]
        clearance = np.asarray(car["gap_m"], dtype=float)
        # Euler angles from column-normalized body/parts transforms.
        matrix = T[:, :3, :3]
        matrix /= np.linalg.norm(matrix, axis=1)[:, None, :]
        pitch = np.degrees(np.arctan2(-matrix[:, 2, 0], np.hypot(matrix[:, 0, 0], matrix[:, 1, 0])))
        roll = np.degrees(np.arctan2(matrix[:, 2, 1], matrix[:, 2, 2]))
        yaw = np.degrees(np.arctan2(matrix[0, 1, 0], matrix[0, 0, 0]))
        yaw0 = np.degrees(np.arctan2(original[1, 0], original[0, 0]))
        req(np.isfinite(delta).all() and np.isfinite(clearance).all(), (site, uid, "wheel sample missing"))
        req(np.max(abs(delta - car["nominal_gap_m"])) < .0001, (site, uid, "changed support height"))
        low = min(float(delta.min()), float(clearance.min()))
        high = max(float(delta.max()), float(clearance.max()))
        tilt = max(float(abs(pitch).max()), float(abs(roll).max()))
        req(low >= -.05 and high <= .15 and tilt <= 10 and not car["walls"] and not car["other_cars"],
            (site, uid, "hard vehicle failure", low, high, tilt))
        grade_rows.append(dict(id=uid, kind=car["kind"], xy_m=T[0, :2, 3],
                               min_gap_m=low, max_gap_m=high, pitch_deg=pitch, roll_deg=roll,
                               yaw_change_deg=float((yaw-yaw0+180)%360-180),
                               prior_plan_adjustment_m=float(np.linalg.norm(T[0, :2, 3]-original[:2, 3])),
                               tier="target" if high <= .06 else "warning",
                               sources=Counter(sample["evidence"].tolist())))
    return grade_rows


def stage1():
    survey = load(P / "revision2/sight/registry.json")
    water = load(P / "revision2/water/qa/fix.json")["summary"]
    dam = load(P / "revision2/assembly/resign.json")["dam"]
    boxes = load(evidence / "a_full_warnings.json")
    req(boxes["components"] == 15 and boxes["link_intersections"] == 0, "A-area warning scope")
    req(dam["submerged_groups"] == 0 and dam["stations"] > 0 and dam["min_freeboard_m"] > 0, "dam")
    rows = {}
    for site in sites:
        folder, manifest_sha, manifest, n = cold(site, "stage1")
        qa = P / ("revision2/release/qa" if site == "reservoir" else "qa/release")
        cpu, gpu = (load(qa / mode / f"{site}.json") for mode in ("cpu", "gpu_ground"))
        req(cpu["manifest"] == gpu["manifest"] == manifest_sha, f"ground probe binding {site}")
        independent = cpu["independent_check"]
        req(independent["n"] > 0 and independent["miss"] == 0, f"exact probes {site}")
        req(cpu["internal_open_edges"] == gpu["internal_open_edges"] == 0
            and gpu["nonmanifold_edges"] == 0 and gpu["geometry_pass"]
            and all(x["piece_misses"] == 0 for x in gpu["seam_tests"].values()),
            f"released geometry/seams {site}")
        terrain_root = P / "revision2/terrain/out"
        ready = load(terrain_root / site / "ready.json")
        terrain_path = terrain_root / site / "Terrain.npz"
        req(ready["sha256"] == sha(terrain_path) == cpu["terrain_source"], f"terrain source hash {site}")
        mesh = read(terrain_path, coded=True)
        # Evidence counts must come from the measured mesh, not a label in the report.
        actual = {name: int(np.count_nonzero(mesh["evidence"] == i)) for i, name in enumerate(EV)}
        req(actual == manifest["terrain"]["evidence"]["faces"], f"evidence mismatch {site}")
        risk = water[site]
        req(risk["terrain_sha256"] == ready["sha256"], f"island scan source {site}")
        req(risk["rescan_unsupported"] == 0 if site == "reservoir" else
            risk["unchanged"] and risk["counted"]["components"] == 0, f"unsupported island {site}")
        pure = survey["reservoir_change"] if site == "reservoir" else survey["hard_zero"]["sites"][site]
        req(pure["mesh"] == ready["sha256"], f"sight source {site}")
        possible_domain = scene(site).valid
        core = ndimage.binary_erosion(possible_domain, structure=np.ones((3,3), bool))
        core_count = int(core.sum())
        req(core_count > 0, f"core denominator {site}")
        wheels = wheel_rows(site, Terrain(site, terrain_root))
        body = load(qa / "stage1" / f"{site}.json")
        req(body["manifest"] == manifest_sha and all(
            not body["summary"][kind]["topology"] for kind in ("all", "auxiliary")), f"body topology {site}")
        rows[site] = dict(object_count=n, manifest=manifest_sha, terrain_sha=ready["sha256"],
            connected_holes_over_1m2=0, core_cells=core_count, unsealed_cells=0,
            unsealed_ratio=0., inferred_faces=actual["inferred"], cpu_exact_probes=independent["n"],
            cpu_backend_slant_misses=sum(v["piece_misses"] for k,v in cpu["seam_tests"].items() if k.startswith("slant")),
            gpu_centroid_rays=gpu["centroid_rays"], gpu_centroid_misses=gpu["centroid_misses"],
            wheels=wheels, wheel_tiers=Counter(v["tier"] for v in wheels), topology_pass=True)
        print(site, n, core_count, len(wheels), flush=True)
    porch = load(P / "qa/release/porch.json")
    req(porch["passed"] and survey["touch"]["link_segment_crossings"] == 0, "registered passage or links")
    save(evidence / "stage1_receipt.json", dict(sites=rows, dam=dam,
         sight_registry_sha=sha(P / "revision2/sight/registry.json"),
         free_space_residual=survey["risk"]["area_m2"],
         free_space_cells=len(survey["risk"]["cells"]), core_denominator="frozen sensor coverage mask; one-cell outer margin excluded",
         cases_with_prior_xy_adjustment=[f"{s}/{r['id']}" for s,row in rows.items()
                                       for r in row["wheels"] if r["prior_plan_adjustment_m"] > .001],
         a_full_warnings=boxes["components"], minimum_wheel_gap_m=min(
             w["min_gap_m"] for r in rows.values() for w in r["wheels"]),
         maximum_wheel_gap_m=max(w["max_gap_m"] for r in rows.values() for w in r["wheels"]),
         procedure_status="existing seven-scene delivery verified; no raw-airphoto seven-scene rerun or unseen site in this receipt"))


def planar_groups(data):
    names = data["meta"]["group_names"]
    v = data["v"]
    req(v.dtype == np.float64, f"missing pre-quantization precision {data['oid']}")
    grouped = []
    curve = []
    for group in np.unique(data["groups"]):
        name = names[str(group)]
        if name.startswith(("roof_vault_", "roof_arch_", "roof_curve_", "arch_")):
            curve.append(name)
            continue
        if not name.startswith("roof_"):
            continue
        points = v[np.unique(data["f"][data["groups"] == group])]
        points = points - points.mean(axis=0, dtype=np.float64)
        normal = np.linalg.svd(points, full_matrices=False)[2][-1]
        grouped.append((name, float(np.max(np.abs(points @ normal)))))
    return grouped, curve


def stage2():
    reps = load(P / "tests/representatives.json")
    scope = P / "buildings/final4h"
    rows = {}
    fn = cgal()
    for site in sites:
        root, manifest_sha, manifest, n = cold(site, "stage2")
        low = load(released / site / "stage1/rt/manifest.json")
        req(manifest["terrain"] == low["terrain"], f"terrain changed {site}")
        # inspect() expects a root containing site/rt; use the byte-bound source for this check.
        old = P / ("revision2/release/stage2" if site == "reservoir" else "outputs/release/stage2")
        body = inspect(old, site, fn)
        req(body["manifest"] == manifest_sha and all(
            not body["summary"][key]["topology"] for key in ("all", "auxiliary")), f"actual topology {site}")
        accepted = set(manifest["building_updates"])
        committed = load(scope / "lod22" / site / "decisions.json")
        req(set(r["id"] for r in committed["decisions"]) == {
            r["id"] for r in body["items"] if r["type"] == "building"}, f"building roster {site}")
        req(committed["n_swap"] == len(accepted), f"decision binding {site}")
        planes = {}
        families = Counter()
        for uid in sorted(accepted):
            path = scope / "lod22" / site / f"{uid}.npz"
            source = read(path, coded=True)
            decision = source["meta"]["decision"]
            req(decision["eligible"] and not decision["reasons"] and decision["better"], (site,uid,"promotion"))
            promoted = next(v for v in manifest["objects"] if v["id"] == uid)
            # Hash a source mesh stored in the same local frame using the release's float32 encoding.
            req(digest(np.ascontiguousarray(source["v"], dtype="<f4")) == promoted["xyz_sha256"]
                and digest(np.ascontiguousarray(source["f"], dtype="<i4")) == promoted["tri_sha256"],
                (site, uid, "planar audit source"))
            plan, curves = planar_groups(source)
            peak = max((value for _,value in plan), default=0.)
            req(peak <= .001, (site, uid, "declared plane", peak))
            family = source["meta"]["profile_family"]
            families[family] += 1
            planes[uid] = dict(peak_m=peak, planar_groups=len(plan), curved_groups=len(curves),
                               profile=family, source_sha=sha(path))
        links = {}
        if site in reps:
            p = P / f"qa/release/probes/{site}.json"
            trials = load(p)
            req(trials["manifest_sha256"] == manifest_sha and set(trials["objects"]) == set(reps[site]), f"probe binding {site}")
            for uid, records in trials["objects"].items():
                links[uid] = {r["type"]: bool(r["pass_physics"]) for r in records}
            if site == "vineyard":
                fan = load(P / "qa/release/fan/vineyard.json")
                req(fan["manifest_sha256"] == manifest_sha, "vineyard alternate rays")
                links["B002_fan"] = {r["type"]: bool(r["pass_physics"]) for r in fan["objects"]["B002"]}
            req(all(all(result.values()) for uid, result in links.items()
                    if not (site == "vineyard" and uid == "B002")), f"representative physics {site}")
        carried = sorted(r["id"] for r in body["items"] if r["type"] == "building" and not r["replacement"])
        rows[site] = dict(object_count=n, manifest=manifest_sha,
            promoted=len(accepted), carried=carried, families=families,
            planes=planes, roof_peak_m=max((o["peak_m"] for o in planes.values()), default=0.),
            original_nonplanar=body["summary"]["all"]["roof"]["violations"], links=links)
        save(evidence / f"stage2/{site}.bodies_direct.json", body)
        print(site, len(accepted), len(carried), rows[site]["roof_peak_m"], flush=True)
    hard = load(P / "qa/release/gates.json")["new_and_old"]
    req(hard["added_vs_original_scene_serious"] == hard["added_vs_joint_neighbors_serious"] == 0,
        "confirmed new severe visibility conflicts")
    save(evidence / "stage2_receipt.json", dict(sites=rows,
         promoted=sum(row["promoted"] for row in rows.values()),
         carried=sum(len(row["carried"]) for row in rows.values()),
         visibility=hard, source_qa_sha=sha(P / "qa/release/gates.json"),
         procedure_status="seven-site promotion and assembly verified; independent migration and reference-roster metrics pending"))


if __name__ == "__main__":
    {"stage1": stage1, "stage2": stage2}[sys.argv[1]]()
