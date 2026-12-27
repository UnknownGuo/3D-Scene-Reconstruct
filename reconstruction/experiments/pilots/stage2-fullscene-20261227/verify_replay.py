"""Bind repeatable terrain, original and new RT geometry, and cold-load results."""
import argparse
import hashlib
import json
from pathlib import Path

SITES = ('a_full','b_block','village_farm','reservoir','plymouth','industrial','vineyard')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def load(path):
    return json.loads(path.read_text())


def verify(root, frozen, material_roster):
    results = {}
    for site in SITES:
        model0 = frozen/site/'stage2'
        candidate = root/'candidate_v2'/site
        source = load(model0/'rt/manifest.json')
        rt = load(candidate/'rt/manifest.json')
        a = root/'terrain/out_v2'/site
        b = root/'terrain/repeat_v2'/site
        audit = load(a/'audit.json')
        if load(b/'audit.json') != audit or sha(b/'Terrain.npz') != audit['candidate_sha256']:
            raise ValueError(('Replay differs',site))
        if rt['entities']['Terrain']['source_hash'] != audit['candidate_sha256'] or any(k in rt for k in ('decision_terrain_replay','assembly_receipts','building_decision_sha256')):
            raise ValueError(('Terrain hash, or scope of baseline evidence',site))
        earlier = load(root/'terrain/paired'/site/'rt/manifest.json')
        comparison_keys = ('id','entity','xyz_sha256','tri_sha256','material','shape_id')
        keys = lambda doc: [tuple(r[k] for k in comparison_keys) for r in doc['objects']]
        if keys(earlier) != keys(rt) or earlier['solver_options'] != rt['solver_options']:
            raise ValueError(('Prior physics replay not equivalent',site))
        # The engine uses these files, not the evidence ledger.
        for path in ('scene.xml','materials.json'):
            if sha(root/'terrain/paired'/site/'rt'/path) != sha(candidate/'rt'/path):
                raise ValueError(('Prior physics input changed',site,path))
        be = load(candidate/'cold.json')
        sionna = load(candidate/'rt_check.json')
        if be['status'] != 'pass' or sionna['status'] != 'pass':
            raise ValueError(('Candidate cold loads incomplete',site))
        physics = load(root/'terrain/paired_v2'/site/'physics.json')
        tree = load(root/'integrated'/site/'model.crowns.json')
        receipt = load(material_roster/site/'receipt.json')
        footprint = root/'integrated'/site
        variant_check = footprint/'material_rt_cold.json'
        display = load(footprint/'display_cold.json')
        if display['status'] != 'passed' or display['updated'] != tree['summary']['upgraded']:
            raise ValueError(('Integrated display cold open incomplete',site))
        if display['current_terrain_sha256'] != audit['candidate_sha256']:
            raise ValueError(('Display checker did not compare current RT',site))
        counts = {}
        for record in receipt['rows']:
            status = record['status']
            counts[status] = counts.get(status,0)+1
        if len(receipt['rows']) != sum(r['kind']=='building' for r in source['entities'].values()):
            raise ValueError(('Existing building roster changed',site))
        updates = counts.get('evidence_backed_candidate',0)
        if updates:
            visual = load(footprint/'material_overlay.json')
            opened = load(footprint/'material_blender_cold.json')
            split = load(variant_check)
            if (visual['updated_buildings'] != updates or opened['checked_buildings'] != updates
                    or split['status'] != 'pass'):
                raise ValueError(('Integrated material checks incomplete',site))
        if any(r['regression'] for r in physics['roof']) or (physics['water'] and physics['water']['status'] != 'pass'):
            raise ValueError(('Fixed physics regression',site))
        results[site] = {
            'terrain':audit,'welded_rt_version':sionna['version'],'welded_shapes':sionna['mesh_id_count'],
            'terrain_blender_cold':be,'frozen_mib':(model0/'model.blend').stat().st_size/(1<<20),
            'terrain_candidate_mib':(candidate/'model.blend').stat().st_size/(1<<20),
            'display_candidate_mib':(footprint/'model.blend').stat().st_size/(1<<20),
            'display_cold':display,
            'trees':{k:tree['summary'][k] for k in ('source_count','upgraded','fallbacks','fallback_reasons',
                   'prototype_triangles','display_stems_extended','candidate_crown_clearance_min_m')},
            'buildings':{'source_count':len(receipt['rows']),'status':counts,
                         'material_types':{m:sum(r.get('material')==m and r['status']=='evidence_backed_candidate'
                                            for r in receipt['rows']) for m in ('tile','roof_metal')}},
            'material_rt_shapes':load(variant_check)['mesh_id_count'] if variant_check.is_file() else None,
            'water_link':physics['water']['status'] if physics['water'] else None,
            'links':[{k:r[k] for k in ('object','kind','regression')} | {
                'baseline':r['baseline']['pass_physics'],'candidate':r['candidate']['pass_physics']
            } for r in physics['roof']],
        }
    return results


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ('root','frozen','materials','output'):
        cli.add_argument(key,type=Path)
    opts=cli.parse_args()
    payload=verify(opts.root,opts.frozen,opts.materials)
    opts.output.write_text(json.dumps(payload,indent=2,ensure_ascii=False)+'\n')
    print('Validated seven scenes and their fixed physics inputs')
