"""Post-fit metric cloud support, all straight, ramp and elbow-adjacent legs.
Conditional inlier residuals, not independent accuracy or an underside survey.
"""
import hashlib
import numpy as np
import axis as ax
import observations as ob


def vote(site,objects):
    tracks=[];segments=[];out=[]
    for uid,m in objects:
        C=np.array(m['centers']);w,h=m['width'],m['height'];record=dict(id=uid,site=site,width_m=w,height_m=h,segments=[])
        out.append(record)
        for i,(a,b) in enumerate(zip(C,C[1:])):
            u=ax.unit(b-a);v=np.r_[ax.perp(ax.unit(u[:2])),0.];Z=np.cross(u,v);L=ax.norm(b-a);A=np.stack([u,v,Z]);M=(a+b)/2
            segments.append((record,i,L,w,h,a,A));tracks.append(dict(p=M[:2],d=ax.unit(u[:2]),width=w,span=L,top=M[2]+h/2))
    for (record,i,L,w,h,a,Q),(p,idx) in zip(segments,ax.survey(site,tracks)):
        s,u,z=((p-a)@Q.T).T;in_seg=(s>min(.62,.22*L))&(s<L-min(.62,.22*L))
        zt=z-h/2;top=in_seg&(abs(u)<.4*w)&(abs(zt)<.20)
        side=in_seg&(abs(abs(u)-w*.5)<.15)&(zt<-.15)&(zt>-h+.12)
        lower=in_seg&(abs(u)<.4*w)&(abs(zt+h)<.22)
        wide=in_seg&(abs(abs(u)-w*.5)<.12)&(zt<-.17)&(zt>-1.5*h)
        paired=[]
        for base in np.arange(.02,L-.4,.4):
            interval=(s>base)&(s<=base+.4);l=interval&side&(u<0);r=interval&side&(u>0)
            if min(l.sum(),r.sum())>=5:paired.append([base+.2,np.median(u[l]),np.median(u[r])])
        row=dict(index=i,top=int(top.sum()),left=int((side&(u<0)).sum()),right=int((side&(u>0)).sum()),lower_band=int(lower.sum()),
             paired_stations=len(paired),paired=paired,points_sha256=hashlib.sha256(idx[top|side].astype('<i8').tobytes()).hexdigest(),
             wide_depth_hist_10cm=np.histogram(-zt[wide],bins=np.arange(0.,2.1,.1))[0],median_top_delta_m=float(np.median(zt[top])) if top.any() else None,
             median_width_m=float(np.median(np.diff(np.array(paired)[:,1:],axis=1))) if paired else None)
        row['pass']=bool(min(row['left'],row['right'])>=10 and row['top']>100 and len(paired)>=2 and
                         abs(row['median_top_delta_m'])<.10 and abs(row['median_width_m']-w)<.08)
        record['segments'].append(row)
    for r in out:
        paired=[x for s in r['segments'] for x in s['paired']];r['paired_stations']=len(paired);ok=False
        if paired:
            _,l,v=np.array(paired).T;r.update(pooled_width_m=np.median(v-l),pooled_center_m=np.median(.5*(l+v)))
            ok=len(paired)>15 and abs(r['pooled_width_m']-r['width_m'])<.06 and abs(r['pooled_center_m'])<.07
        r['pass']=bool(ok and all(s['pass'] for s in r['segments']))
    return out


def pooled(root):
    rows=[];sites=[]
    for site in ob.sites:
        path=root/site;patch=ob.load(path/'patch.json');j=ob.load(path/'candidates.json')
        if patch['site']!=site or j['split']!='modeling' or j['source_sha256']!=ob.clouds(site)[1]:raise ValueError('mismatch')
        objs=[];sites.append(site)
        for r in patch['extras']:
            if ob.sha(path/r['mesh'])!=r['evidence']['mesh_sha256']:raise ValueError('payload changed')
            objs.append((r['id'],ob.load(path/r['evidence']['detail'])['geometry']))
        rows.extend(vote(site,objs))
    return {'sites':len(sites),'objects':rows,'pass':all(x['pass'] for x in rows),'summary_sha256':ob.sha(root/'summary.json'),
            'method':'Modeling-only. 0.4m paired wall median votes in local normal planes, 15cm lateral and 20cm top windows. lower_band counts alone do not verify an underside: deck and near-foot background may intrude. Height outside visible wall inferred from shared section.'}


if __name__=='__main__':
    import sys
    if len(sys.argv)!=3:raise SystemExit('usage: cloud_vote.py OUTPUT_DIR FRESH_RESULT.json')
    source,dest=[(ax.HERE/s).resolve() for s in sys.argv[1:]]
    if ax.HERE not in source.parents or ax.HERE not in dest.parents or dest.exists() or dest.suffix!='.json':raise SystemExit('scope or stale receipt')
    data=pooled(source);ax.save_json(dest,data)
    print('objects=%d segments=%d paired=%d pass=%s'%(len(data['objects']),sum(len(r['segments']) for r in data['objects']),sum(r['paired_stations'] for r in data['objects']),data['pass']))
    if not data['pass']:raise SystemExit(1)
