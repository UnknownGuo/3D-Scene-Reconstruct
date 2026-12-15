"""Verify real survey endpoints, linking previous development picks to the expanded grid."""
import argparse
from collections import Counter
import csv
from pathlib import Path
import json

import numpy as np

from scratch.m3.merge_seg import digest


def paired_points(rows, old):
    index = {}
    for r in rows:
        key = (float(r["freq_GHz"]), int(r["second"]))
        if key in index:
            raise ValueError("duplicate flight observation")
        index[key] = r
    result = {}
    for prior in old:
        key = (float(prior["band"]), int(prior["second"]))
        r = index[key]
        if r["split"]!="development" or r["rt_eligible"]!="True" or key in result:
            raise ValueError(f"invalid development observation {key}")
        tx, rx = [np.array([float(r[f"{k}_{i}_m"]) for i in "xyz"]) for k in ("tx","rx")]
        if (not np.isfinite(np.r_[tx,rx]).all()
                or not np.allclose(prior["tx"], tx, atol=1e-5, rtol=0)
                or not np.allclose(prior["rx"][:2], rx[:2], atol=1e-5, rtol=0)):
            raise ValueError(f"trajectory drift {key}")
        result[key] = dict(band=key[0], second=key[1], tx=tx.tolist(), rx=rx.tolist(),
                           prior_rx_shift_m=float(prior["rx"][2]-rx[2]))
    return list(result.values())


def sample(scene, xy, sky):
    rays = np.zeros((*xy.shape[:-1],6), dtype=np.float32)
    rays[..., :2] = xy
    rays[..., 2], rays[..., 5] = sky, -1
    hits = scene.cast_rays(rays, nthreads=2)
    return sky-hits['t_hit'].numpy(), hits['primitive_ids'].numpy()


def assess(v, f, mask, grid, points, opts):
    from roof_evidence import terrain
    import open3d as o
    scene = o.t.geometry.RaycastingScene(nthreads=2)
    scene.add_triangles(np.ascontiguousarray(v,np.float32),f.astype(np.uint32))
    sky = float(v[:,2].max()+50)
    e, c = [mask[k].astype(bool) for k in ("geometry","core")]
    yy, xx = np.indices(e.shape)
    step = grid["step"]
    xy = np.stack((grid["x0"]+(xx+.5)*step, grid["y0"]+(yy+.5)*step), axis=-1)
    z, _ = sample(scene, xy, sky)
    groups = {}
    for name, m in (("all",e),("core_intersection",c&e),("periphery",e&~c),("solid_core",c)):
        groups[name] = dict(area_m2=float(m.sum()*step**2),
                            hit_m2=float(np.isfinite(z[m]).sum()*step**2))
    tx,rx = [np.array([p[k] for p in points]) for k in ("tx","rx")]
    trace = np.linspace(rx[:,:2], tx[:,:2], 401)
    level, face = sample(scene, trace, sky)
    floor = terrain(v, rx, opts)
    rays = tx-rx
    length = np.linalg.norm(rays,axis=1)
    unit = rays/length[:,None]
    first = scene.cast_rays(np.column_stack((rx,unit)).astype('f'),nthreads=2)
    dist = first["t_hit"].numpy()
    for i,p in enumerate(points):
        surface = float(level[0,i])
        clearance = rx[i,2]-surface
        p.update(support=int(np.isfinite(level[:,i]).sum()), tx_hit=bool(np.isfinite(level[-1,i])),
                 face=int(face[0,i]) if np.isfinite(surface) else None,
                 clearance_m=float(clearance) if np.isfinite(surface) else None,
                 rx_above_local_terrain_m=float(rx[i,2]-floor[i]) if np.isfinite(floor[i]) else None,
                 obstruction_from_rx_m=float(dist[i]) if dist[i] < length[i] else None,
                 survey_review=bool(not np.isfinite(surface) or clearance<=0))
    return dict(regions=groups, links=points,
                summary=dict(tx_hits=sum(p["tx_hit"] for p in points),
                             complete_xy=sum(p["support"]==401 for p in points),
                             require_survey_review=sum(p["survey_review"] for p in points)))


def main():
    from building_instances import load_mesh_entry
    from common import load_config
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "coverage", "flights", "prior", "out"):
        ap.add_argument(name,type=Path)
    args = ap.parse_args()
    table = args.flights/"samples_all.csv"
    masks = args.coverage/"coverage_masks.npz"
    cov = args.coverage/"coverage_summary.json"
    meta = json.loads((args.flights/"metadata.json").read_text())
    hashes = meta["outputs"]
    if (digest(table)!=hashes["samples_all.csv_sha256"]
            or digest(masks)!=hashes["coverage_masks_sha256"]):
        raise ValueError("flight table or coverage mismatch")
    prior = json.loads(args.prior.read_text())["scenarios"]["baseline"]
    with table.open(newline="",encoding="utf-8-sig") as stream:
        points = paired_points(csv.DictReader(stream), prior)
    if Counter(r['band'] for r in points)!={1.35:12,3.2:12,4.9:12}:
        raise ValueError("require all 36 paired observations")
    v, f, entry, _ = load_mesh_entry(args.manifest, "A")
    with np.load(masks) as mask:
        report = assess(v,f,mask,json.loads(cov.read_text())["grid"],points,
                        load_config()["m3"]["building"])
    report.update(mesh_digest=entry["digest"],inputs={file.name:digest(file) for file in
                  (args.manifest, cov, table, masks, args.prior)},
                  note="XY hit is not reconstruction accuracy. Topmost surface can be a canopy. "
                  "Never lift the receiver to the top surface.")
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(report["summary"], report["regions"])


if __name__=="__main__":
    main()
