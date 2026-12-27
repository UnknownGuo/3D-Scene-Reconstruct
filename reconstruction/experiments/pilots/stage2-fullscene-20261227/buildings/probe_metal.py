"""Trace a geometrically matched metal roof reflection, welded vs split."""
import argparse
import hashlib
from pathlib import Path
import json

import mitsuba
mitsuba.set_variant('llvm_ad_mono_polarized')
import drjit
drjit.set_thread_count(3)
import numpy as np

from rtlinks import geom, jsonready, test, unit, visible
from sionna.rt import load_scene, PathSolver, PlanarArray, Transmitter, Receiver


def load_context(folder):
    scene=load_scene(str(folder/'scene.xml'),merge_shapes=False)
    scene.frequency=3.5e9
    scene.tx_array=PlanarArray(num_rows=1,num_cols=1,pattern='iso',polarization='V')
    scene.rx_array=PlanarArray(num_rows=1,num_cols=1,pattern='iso',polarization='V')
    tx=Transmitter('material_tx',[0.,0.,1.])
    rx=Receiver('material_rx',[0.,1.,1.])
    scene.add(tx)
    scene.add(rx)
    return scene,PathSolver(),tx,rx


def targets(folder, oid, indices):
    _,_,_,v,f,triangles,group,normal,areas,_,_=geom(folder,oid)
    edges=np.roll(triangles,-1,axis=1)-triangles
    lens=np.linalg.norm(edges,axis=2)
    r=2*areas/lens.sum(axis=1)
    usable=indices[(normal[indices,2]>.2)&(r[indices]>.10)]
    ranked=usable[np.argsort(-r[usable],kind='stable')]
    for i in ranked[:9]:
        p=triangles[i]
        target=np.average(p,axis=0,weights=lens[i][[1,2,0]])
        n=normal[i]
        axis=unit(edges[i,lens[i].argmax()])
        length=float(np.clip(r[i]*5.,1.5,5.))
        yield dict(test='specular',primitive=int(i),group=int(group[i]),target=target,tx=target+length*(n-.50*axis),
                   rx=target+length*(n+.50*axis),inradius_m=float(r[i]))


def run(welded,variant,report):
    manifest=json.loads((variant/'manifest.json').read_bytes())
    baseline,split=load_context(welded),load_context(variant)
    cases=[]
    with np.load(variant/'topology/split_membership.npz',allow_pickle=False) as indices:
        materials=manifest['split_entities']
        for oid, rec in materials.items():
            if rec['materials']['roof']!='roof_metal':
                continue
            roof=oid+'__roof'
            tries=list(targets(welded,oid,indices[roof+'_face']))
            visible_base,gate=visible(baseline[0],tries)
            record=dict(object=oid,visibility=gate,attempts=[],paired_found=False)
            for p in visible_base[:4]:
                if p['scale']!=1.:
                    continue
                evidence=[]
                for seed in (42,73):
                    old=test(*baseline,oid,p,262144,seed)
                    new=test(*split,[roof],p,262144,seed,split=variant)
                    evidence.append(dict(seed=seed,welded=old,split=new))
                both=all(z['welded']['pass_physics'] and z['split']['pass_physics'] for z in evidence)
                record['attempts'].append(dict(target=p,paired_pass=both,trials=evidence))
                print(oid,int(p['primitive']),both,flush=True)
                if both:
                    record['paired_found']=True
                    break
            cases.append(record)
    result=dict(site=manifest['site'],frequency_hz=3.5e9,mode='engine diagnostic, engineered links',
                threshold_target_and_path_length_m=.02,incident='symmetric around selected triangle normal',
                candidate_welded_default=True,edge_diffraction=False,
                caution='Gains use uncalibrated engineering proxies; no physical channel claim or split-edge acceptance.',
                welded_manifest_sha256=hashlib.sha256((welded/'manifest.json').read_bytes()).hexdigest(),
                split_manifest_sha256=hashlib.sha256((variant/'manifest.json').read_bytes()).hexdigest(),
                initialized_cases=len(cases),paired_pass=sum(r['paired_found'] for r in cases),records=cases)
    report.write_text(json.dumps(result,indent=1,default=jsonready)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('welded','variant','report'):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    run(a.welded.resolve(),a.variant.resolve(),a.report.resolve())
