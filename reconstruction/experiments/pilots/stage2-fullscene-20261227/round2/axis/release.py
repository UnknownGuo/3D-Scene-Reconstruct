"""CPU-only cold seven-site replay. Launch with bash run.sh NEW_TAG."""
from pathlib import Path
import sys,os,subprocess
import axis
import observations as ob
import numpy as np

def summarize(out,sites):
    report=[];totals=[]
    for s in sites:
        home=out/s;patch=ob.load(home/'patch.json');r=ob.load(home/'report.json');c=ob.load(home/'candidates.json')
        if not (patch['site']==r['site']==c['site']==s and len(patch['extras'])==r['accepted'] and
                r['accepted']+r['fallback']==len(c['rows']) and r['source_code_sha256']==ob.sha(axis.HERE/'axis.py') and
                r['split']=='modeling' and not r['vlm_calls']):raise ValueError('inconsistent trial')
        objects=[]
        for x in patch['extras']:
            e=x['evidence'];p=home/x['mesh'];detail=ob.load(home/e['detail']);qa=detail['qa'];views=ob.load(home/e['views'])
            if not (p.is_relative_to(home) and ob.sha(p)==e['mesh_sha256'] and not qa['reject'] and
                    not detail['mesh_reprojection']['reject'] and detail['candidate_sha256']==ob.sha(home/'candidates.json')):
                raise ValueError('stale or rejected artifact')
            with np.load(p,allow_pickle=False) as z:
                v,f=z['v'],z['f'];assert v.shape==(qa['vertices'],3) and f.shape==(qa['faces'],3) and np.isfinite(v).all()
                assert f.min()==0 and f.max()==len(v)-1
            info=dict(id=x['id'],host=x['parent'],mesh=x['mesh'],mesh_sha256=e['mesh_sha256'],width=e['width_m'],height=e['height_m'],
                    length=e['length_m'],clamps=e['feet']//2,faces=qa['faces'],depth_two=e['depth_two'],edge_median_px=e['edge_median_px'],edge_p90_px=e['edge_p90_px'],
                    centerline=detail['geometry']['centers'],angle_degrees=qa['turn_degrees'],axis_breaks=qa['axis_breaks'],section_changes=qa['section_changes'],
                    views=[dict(camera=v['camera'],sequence=v['sequence'],uv_box=v['uv_box'],pair=v['pair']) for v in views if 'pair' in v])
            objects.append(info);totals.append(info)
        report.append(dict(site=s,status=r['status'],patch_sha256=ob.sha(home/'patch.json'),points=c['point_count'],cameras=c['camera_count'],
                tracks=c['tracks'],wall_pairs=c['pairs'],round=c['round_candidates'],fallback=r['fallback'],accepted=r['accepted'],objects=objects))
    res=dict(sites=report,total=len(totals),length_m=sum(o['length'] for o in totals),faces=sum(o['faces'] for o in totals),clamps=sum(o['clamps'] for o in totals),
             hypotheses=sum(t['tracks']+t['wall_pairs'] for t in report),fallback=sum(t['fallback'] for t in report),code_sha256=ob.sha(axis.HERE/'axis.py'),
             scope='modeling only; inferred candidates; no equipment or gas identity; Blender and RT not run')
    axis.save_json(out/'summary.json',res);return res

def release(out,sites):
    out=Path(out).resolve();sites=list(sites)
    if axis.HERE not in out.parents or not sites or not set(sites).issubset(ob.sites) or len(set(sites))!=len(sites):raise ValueError('scope')
    out.mkdir()
    for s in sites:
        axis.scan(s,out/s);axis.publish(out/s)
    return summarize(out,sites)

if __name__=='__main__':
    if len(sys.argv)!=2:raise SystemExit('supply new output tag')
    r=release(axis.HERE/sys.argv[1],ob.sites);print('complete',len(r['sites']),r['total'],r['length_m'])
