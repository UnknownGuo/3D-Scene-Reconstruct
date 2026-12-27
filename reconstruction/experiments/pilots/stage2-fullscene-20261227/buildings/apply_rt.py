"""Write a traceable optional RT material variant from a geometry-matching scene."""
import argparse
import json
from pathlib import Path

import numpy as np

from core import load, req, save, sha
from contrast_selected import split
from rtmodel import FACETS, digest, readmesh


def run(source, receipt_file, dest, report):
    md=load(source/'manifest.json')
    receipt=load(receipt_file)
    req(receipt['site']==md['site'] and md['mode']=='welded','site or topology mismatch')
    bld={x['id']:x for x in md['objects'] if x['kind']=='building'}
    bank=np.memmap(source/'faces.bin',dtype=FACETS,mode='r')
    definitions={}
    audit={}
    for row in receipt['rows']:
        if row['status']!='evidence_backed_candidate':
            continue
        oid=row['id']
        q=bld.get(oid)
        audit[oid]={'status':'fallback_geometry_or_labels_mismatch'}
        if q is None:
            continue
        labels=bank[q['face_start']:q['face_start']+q['faces']]
        v,f=readmesh(source/q['mesh'])
        if digest(v)!=row['world_vertex_sha256'] or digest(f)!=row['polygon_index_sha256'] or digest(labels)!=row['face_labels_sha256']:
            continue
        definitions[oid]=dict(roof=row['material'],wall=q['material'],confidence='identified',
                              selected_faces=row['face_indices'],
                              evidence='Interpreted material class from two geometrically corroborated modeling views; see material_evidence.json; remainder retains baseline engineering proxy.')
        audit[oid]={'status':'split_candidate','material':row['material'],'reason':row['reason'],
                    'areas_m2':row['areas_m2'], 'faces':row['selected_faces'],
                    'input_patches_sha256':[v['crop_sha256'] for v in row['evidence']]}
    if not definitions:
        save(report,dict(site=md['site'],variant_created=False,objects=audit))
        return
    returned=split(definitions,dest,source)
    split_map=load(dest/'manifest.json')
    channels=np.memmap(dest/'faces.bin',dtype=FACETS,mode='r')
    with np.load(dest/'topology/split_membership.npz',allow_pickle=False) as indices:
        outmap={x['id']:x for x in split_map['objects']}
        for row in receipt['rows']:
            oid=row['id']
            if oid not in definitions:
                continue
            old=bld[oid]
            v,f=readmesh(source/old['mesh'])
            attrs=bank[old['face_start']:old['face_start']+old['faces']]
            selected=np.sort(np.asarray(row['face_indices'],dtype='i4'))
            covered=[]
            for name in split_map['entities'][oid]['children']:
                face_ids=indices[name+'_face']
                point_ids=indices[name+'_vertex']
                child=outmap[name]
                vv,ff=readmesh(dest/child['mesh'])
                req(np.array_equal(v[point_ids],vv) and np.array_equal(f[face_ids],point_ids[ff]),'geometry changed in split '+name)
                labels=channels[child['face_start']:child['face_start']+child['faces']]
                target=attrs[face_ids].copy()
                if name.endswith('__roof'):
                    req(np.array_equal(face_ids,selected),'assigned face mismatch '+name)
                    target['material']=md['material_names'].index(row['material'])
                req(np.array_equal(target,labels),'non-material face attributes changed '+name)
                covered.extend(face_ids.tolist())
            req(np.array_equal(np.sort(covered),np.arange(len(f))), 'partition lost geometry '+oid)
    summary=dict(site=md['site'],variant_created=True,objects=audit,scope='experimental radio variant',
                 receipt_sha256=sha(receipt_file),source_manifest_sha256=sha(source/'manifest.json'),
                 shapes=returned['object_count'],faces=returned['face_count'],closed_parent_geometry='same vertices, faces and validated partition',
                 note='An identified image material class does not measure dielectric properties. The welded input is retained.')
    save(report,summary)
    save(dest/'material_evidence.json',summary)
    print(md['site'],len(definitions),returned['object_count'],returned['face_count'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for k in ('source','receipt','dest','report'):
        parser.add_argument(k,type=Path)
    a=parser.parse_args()
    run(a.source,a.receipt,a.dest,a.report)
