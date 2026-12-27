"""Independent exported NPZ cross-section checks; no generating vertex indices."""
import numpy as np


def ray_hits(tri,origins,d):
    # Vectorised line/triangle intersection; only the closest forward hit counts.
    a,b,c=tri.transpose(1,0,2); e=b-a; g=c-a; p=np.cross(d,g)
    det=(e*p).sum(1); use=abs(det)>1e-12
    t=origins[:,None,:]-a[use]; q=np.cross(t,e[use]);inv=1/det[use]
    v=(q@d)*inv;u=(t*p[use]).sum(2)*inv;dist=(g[use]*q).sum(2)*inv
    good=(u>=-1e-8)&(v>=-1e-8)&(u+v<=1+1e-8)&(dist>0)
    return np.min(np.where(good,dist,np.inf),axis=1,initial=np.inf)


def cross_sections(v,f,meta):
    # Cast four rays each 8 cm from the continuous fitted axis, including each
    # collar centre. Omit miter wedges where a transverse plane cuts two limbs.
    C=np.asarray(meta['centers'],float);tri=v.astype(float)[f];size=np.array([meta['width'],meta['height']]);
    thick=meta['collar_outset_m'];half=.5*meta['collar_length_m'];eps=.0001
    tang=np.diff(C,axis=0); lengths=np.linalg.norm(tang,axis=1); tang/=lengths[:,None]
    margin=.5*size.max()*np.tan(.5*np.arccos(np.clip((tang[1:]*tang[:-1]).sum(1),-1,1)))+.002
    margin=np.r_[.001,margin,.001];center=[];extent=[];not_hit=0;clamps=0;segments=[]
    for k,(O,D,L) in enumerate(zip(C,tang,lengths)):
        N=np.cross([0.,0.,1.],D);N/=np.linalg.norm(N);U=np.cross(D,N)
        marks=np.array([(np.asarray(r['center'])-O)@D for r in meta['rings'] if r['segment']==k and r['collar']>0])
        collars=marks.reshape(-1,2).mean(1);clamps+=len(collars)
        s=np.arange(margin[k]+.001,L-margin[k+1],.08)
        if len(marks):s=s[np.min(abs(s[:,None]-marks),axis=1)>.001]
        s=np.r_[s,collars];change=(abs(s[:,None]-collars)<half).any(1)
        pts=O+s[:,None]*D;hits=np.stack([ray_hits(tri,pts,d) for d in (N,-N,U,-U)],axis=1)
        ok=np.isfinite(hits).all(1);miss=int((~np.isfinite(hits)).sum());not_hit+=miss
        pos=hits[ok,::2];neg=hits[ok,1::2];target=size+2*thick*change[ok,None]
        center.extend(np.linalg.norm((pos-neg)/2.,axis=1));extent.extend(abs(pos+neg-target).max(1))
        segments.append(dict(index=k,probes=len(s),measured=int(ok.sum()),missing_rays=miss,clamps=len(collars)))
    return dict(measured=len(center),missing_rays=not_hit,clamp_stations=clamps,segments=segments,
                center_error_m=max(center,default=None),section_error_m=max(extent,default=None),
                axis_errors=int((np.asarray(center)>eps).sum()),changes=int((np.asarray(extent)>eps).sum()))


def receipt(root):
    import observations as ob
    summary=ob.load(root/'summary.json');objects=[];tags=[r['site'] for r in summary['sites']]
    if len(tags)!=len(set(tags)) or not set(tags).issubset(ob.sites) or set(tags)!={p.parent.name for p in root.glob('*/patch.json')}:
        raise ValueError('incomplete or extraneous site')
    for site in summary['sites']:
        p=root/site['site'];patch=p/'patch.json';j=ob.load(patch);seen=set()
        if ob.sha(patch)!=site['patch_sha256'] or j['site']!=site['site'] or site['accepted']!=len(j['extras']):raise ValueError('stale patch')
        for x in j['extras']:
            e=x['evidence'];info=ob.load(p/e['detail']);mesh=(p/x['mesh']).resolve();uid=x['id']
            if uid in seen or not uid.startswith('AX') or not uid==info['id'] or not mesh.parent==p.resolve() or ob.sha(mesh)!=e['mesh_sha256']:raise ValueError('bad payload')
            seen.add(uid);m=info['geometry'];feet=m['feet'];q=info['qa'];pr=info['mesh_reprojection'];fit=info['fit']
            with np.load(mesh,allow_pickle=False) as src:
                a,b=[cross_sections(src['v'].astype(dtype),src['f'],m) for dtype in ('f4','f8')]
            names=sorted(set(v['camera'] for v in pr['views'] if v['role']=='modeling'))
            low=min(k['gap_min'] for k in feet);high=max(k['gap_max'] for k in feet)
            gate=(not q['reject'] and not pr['reject'] and q['closed'] and 0<=low<=high<.001 and
                  all(j['axis_errors']==j['missing_rays']==j['changes']==0 and j['measured']>0 for j in (a,b)) and
                  len(names)==len(pr['views']) and len(names)>=3 and pr['depth_two']>.9 and e['source']=='inferred')
            objects.append(dict(site=site['site'],id=uid,mesh_sha256=e['mesh_sha256'],fp32=a,fp64=b,camera_names=names,
                stations=pr['stations'],matched_two_views=int(round(pr['stations']*pr['depth_two'])),top_two=pr['depth_two'],
                edge_samples=pr['edge_samples'],edge_median_px=pr['edge_med_px'],edge_p90_px=pr['edge_p90_px'],
                fitted_points=fit['top_inliers']+fit['wall_inliers'],arm_top_p90_m=fit['top_p90'],arm_wall_p90_m=fit['wall_p90'],
                arm_center_p90_m=fit['center_p90'],arm_width_p90_m=fit['width_p90'],arm_height_p90_m=fit['height_p90'],
                bend_top_p90_m=info['turn'].get('top_p90'),bend_width_p90_m=info['turn'].get('width_change_p90'),
                bend_center_p90_m=info['turn'].get('center_p90'),foot_count=len(feet),min_sole_gap_m=low,max_sole_gap_m=high,
                **{'pass':bool(gate)}))
    if len(objects)!=summary['total']:raise ValueError('count mismatch')
    totals={k:sum(x['fp32'][k] for x in objects) for k in ('axis_errors','changes','missing_rays','measured','clamp_stations')}
    return dict(sites=len(tags),total=len(objects),objects=objects,summary_sha256=ob.sha(root/'summary.json'),
        method='8 cm independent cross rays + collar centres, miter wedges excluded; miter checks in per-object qa. Count once in fp32; also run fp64.',
        **totals,**{'pass':all(x['pass'] for x in objects)})


if __name__=='__main__':
    import sys
    from pathlib import Path
    here=Path(__file__).resolve().parent
    if len(sys.argv)!=3:raise SystemExit('usage: verify.py OUTPUT_DIR FRESH_RESULT.json')
    source,dest=[(here/s).resolve() for s in sys.argv[1:]]
    if here not in source.parents or here not in dest.parents or dest.exists() or dest.suffix!='.json':raise SystemExit('scope or stale receipt')
    import axis
    data=receipt(source);axis.save_json(dest,data)
    print('objects=%d sections=%d errors=%d changes=%d missing_rays=%d pass=%s'%(data['total'],data['measured'],data['axis_errors'],data['changes'],data['missing_rays'],data['pass']))
    if not data['pass']:raise SystemExit(1)
