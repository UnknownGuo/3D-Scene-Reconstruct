"""Bind repeated tree placements to the candidate terrain's protected portions."""
import argparse
import ctypes as ct
import json
from pathlib import Path

import numpy as np


def load(path):
    return json.loads(path.read_text())


def cgal_check(npz, probe):
    with np.load(npz, allow_pickle=False) as data:
        v = np.ascontiguousarray(data['v'], dtype=np.float64)
        f = np.ascontiguousarray(data['f'], dtype=np.int32)
    positions = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
    indices = np.ctypeslib.ndpointer(dtype=np.int32, flags='C_CONTIGUOUS')
    verify = ct.CDLL(str(probe)).verify
    verify.argtypes = [positions, ct.c_int, indices, ct.c_int]
    verify.restype = ct.c_int
    error = verify(v, len(v), f, len(f))
    if error:
        raise ValueError(f'CGAL rejected the downloaded crown derivative with status {error}')
    return dict(status='closed_no_self_intersections', vertices=len(v), faces=len(f), cgal=error)


def check(standalone, combined, prototype, probe, output):
    sites = sorted(p.name for p in standalone.iterdir() if (p / 'trees.reopen.json').exists())
    if set(sites) != set(p.name for p in combined.iterdir() if (p / 'display_cold.json').exists()):
        raise ValueError('Cold-loaded scene scope differs')
    rows = {}
    for site in sites:
        original_run = standalone / site
        multi_stage = combined / site
        independent = load(original_run / 'trees.reopen.json')
        integrated = load(multi_stage / 'display_cold.json')
        standalone_plan = load(original_run / 'model.crowns.json')
        combined_plan = load(multi_stage / 'model.crowns.json')
        protection = load(multi_stage / 'terrain_audit.json')
        if standalone_plan['objects'] != combined_plan['objects'] or integrated['status'] != 'passed':
            raise ValueError(f'Upgrade/fallback, coordinates or save-and-reopen differs for {site}')
        if (protection['protected_top_faces_exact'] != 2 * protection['protected_cells'] or
                integrated['frozen_terrain_sha256'] != protection['source_sha256'] or
                integrated['current_terrain_sha256'] != protection['candidate_sha256']):
            raise ValueError(f'Candidate terrain cannot inherit the exact protected-height proof for {site}')
        if independent['rt_tree_shapes_equal'] != integrated['rt_tree_shapes_equal']:
            raise ValueError(f'RT tree scope differs for {site}')
        rows[site] = dict(crowns_assessed=integrated['assessed'], updated=integrated['updated'],
                          fallback=integrated['assessed'] - integrated['updated'],
                          plans_equal=True, protected_top_faces_exact=protection['protected_top_faces_exact'],
                          min_crown_clearance_m=integrated['persisted_min_clearance_m'],
                          rt_tree_shapes_equal=integrated['rt_tree_shapes_equal'],
                          max_deviations_m=integrated['max_deviations_m'],
                          prototype_mesh_count=integrated['unique_display_crown_meshes'])
    result = dict(status='passed', main_scene_count=len(rows),
                  tree_crowns_assessed=sum(x['crowns_assessed'] for x in rows.values()),
                  candidate_display_crowns=sum(x['updated'] for x in rows.values()),
                  fallback_crowns=sum(x['fallback'] for x in rows.values()),
                  min_conservative_crown_clearance_m=min(x['min_crown_clearance_m'] for x in rows.values()),
                  unchanged_rt_tree_shapes=sum(x['rt_tree_shapes_equal'] for x in rows.values()),
                  protected_top_faces_exact=sum(x['protected_top_faces_exact'] for x in rows.values()),
                  vlm_calls=0, prototype_topology=cgal_check(prototype, probe), sites=rows)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('standalone', 'combined', 'prototype', 'probe', 'output'):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    check(args.standalone, args.combined, args.prototype, args.probe, args.output)
