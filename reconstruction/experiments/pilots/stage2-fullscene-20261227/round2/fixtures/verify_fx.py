"""Offline validation; no Blender/RT invocation. Edge counts are indexed, not a self-intersection test."""
import sys,json
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from core import sites,sha,save,load,req,total
from rtmodel import stats_of_area
from reconstruct import F,ST
from deliver_fx import verify
from library_fx import SPECS,fetch


def inspect(root):
    summaries=[];counts=Counter();files={};labels=Counter();parts=set();licenses={};all_residuals=[]
    for p in sorted((F/'models').glob('*.json')):
        record=load(p);rec,src=fetch(record['id'],False)
        req(rec['license']==record['license']=='CC0-1.0' and record['sha256']==sha(p.with_suffix('.npz')),'changed asset')
        licenses[p.stem]=dict(provider=rec['provider'],id=rec['id'],license=rec['license'],page=rec['page'],license_url=rec['license_url'],terms=rec['terms_url'],
                              authors=rec['authors'],lock_sha=sha(src.parent/'asset-lock.json'),normalized=record['sha256'],topology=record['topology'])
    for site in sites:
        folder=root/site;patch=folder/'patch.json';n=verify(patch);data=load(patch);stats=load(folder/'stats.json')
        req(n==stats['accepted'] and data['site']==site,'wrong site or count')
        req(stats['masks']==stats['mask_ledger_count'] and stats['fused']==n+stats['rejected_fused'] and stats['proposals']==stats['votes_in_fused']+stats['rejected_votes'],'accounting')
        for lock in stats['locks']:
            b=lock['batch'];parts.add(b);p=F/'estimates'/b/site/'ledger.json';req(sha(p)==lock['ledger_sha'],'ledger mismatch')
        for k in ['patch.json','stats.json','fallback.json']:files[str((folder/k).relative_to(root))]=sha(folder/k)
        names=load(ST/'integrated'/site/'rt/manifest.json')['material_names'];residuals=defaultdict(list);angle=[];observations=[];fences=[];axis_px=[]
        for e in data['extras']:
            info=e['evidence'];labels[e['kind']]+=1;counts['objects']+=1
            req(e['material'] in names and e['source']==info['source']=='inferred' and info['role']=='modeling','wrong source')
            req(e['material']==SPECS[e['kind']][1] and info['fit']['sha256'] in {k['normalized'] for k in licenses.values()},'unregistered model')
            req(sum(x['inlier'] for x in info['reproject'])>=2 and info['angle_deg']>=6,'unsubstantiated')
            req(all(a['site']==site for a in info['supports']),'cross-site support')
            residuals[e['kind']].append(info['residual_m']);all_residuals.append(info['residual_m']);angle.append(info['angle_deg'])
            observations.append(len(info['supports']));axis_px.extend(i['coverage_3p5_px'] for i in info['reproject'])
            if e['kind']=='fence':
                fences.append(info['length']);counts['bays']+=info['fit']['bays'];req(info['fit']['bays']+1==len(e['feet_xyz']),'bad posts')
            counts['feet']+=len(e['feet_xyz']);counts['unique_object_photo_votes']+=len(e['cameras'])
            req(np.isfinite(e['feet_xyz']).all() and len(e['feet_xyz'])>=1 and np.array(e['feet_xyz']).shape[1]==3,'contact missing')
            for key,typ in [('mesh','visual'),('rt_mesh','rt')]:
                p=folder/e[key];files[str(p.relative_to(root))]=sha(p)
                with np.load(p,allow_pickle=False) as a:v,f=a['v'],a['f']
                req(len(v)==len(np.unique(f)) and np.isfinite(v).all(),'loose or invalid vertices')
                faces=np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]).astype(np.int64)
                ids=faces.min(axis=1)*len(v)+faces.max(axis=1);occ=np.unique(ids,return_counts=True)[1]
                counts[typ+'_open_edges']+=int(sum(occ==1));counts[typ+'_nonmanifold']+=int(sum(occ>2))
                counts[typ+'_degenerate']+=int(sum(stats_of_area(v.astype('f4'),f)<=0));counts[typ+'_faces']+=len(f)
                req(abs(float(v[:,2].min())-np.array(e['feet_xyz'])[:,2].min())<.04,'wrong base')
        summaries.append(dict(stats,by_kind_xy_m={k:total(v) for k,v in residuals.items()},angle_deg=total(angle),
                         views_per_object=total(observations),sum_fence_m=sum(fences),support_axis_mask_3p5px=total(axis_px)))
    gpu=[load(F/'pred'/(b+'.ok')) for b in sorted(parts)]
    req(all(row['sha256']==sha(F/'pred'/(row['part']+'.jsonl')) and row['code']==sha(F/'detect.py') for row in gpu),'prediction locks')
    frames=sum(a['frames'] for a in summaries);req(frames==sum(r['frames'] for r in gpu),'frame count mismatch')
    req(not any(counts[k] for k in ['visual_nonmanifold','rt_nonmanifold','rt_open_edges','visual_degenerate','rt_degenerate']),'topology')
    return dict(sites=summaries,frames=frames,registered=sum(a['registered_total'] for a in summaries),masks=sum(a['masks'] for a in summaries),
                counts=counts,kinds=labels,xy_m=total(all_residuals),licenses=licenses,gpu=gpu,files=files,
                code={p.name:sha(p) for p in sorted(F.glob('*.py')) if not p.name.startswith('.')},
                limits='visual external components may have intentional boundaries; no self-intersection, independent scene accuracy, new-ground contact or final integration certification')


def compare(a,b):
    req(a['files']==b['files'] and a['code']==b['code'] and len(a['files'])>0,'replay differs')
    return True

if __name__=='__main__':
    src=F/sys.argv[1];req(src.resolve().is_relative_to(F),'scope');result=inspect(src)
    if len(sys.argv)>2:result['byte_equal']=compare(result,inspect(F/sys.argv[2]))
    save(src/'validation.json',result)
    print(json.dumps({k:result.get(k) for k in ['frames','registered','masks','counts','kinds','xy_m','byte_equal']},default=int))
