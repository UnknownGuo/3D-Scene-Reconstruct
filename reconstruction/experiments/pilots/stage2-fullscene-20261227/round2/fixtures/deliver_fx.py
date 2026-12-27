"""Assemble calibrated candidates only; keep the original objects for all failed fits."""
import sys, json
from pathlib import Path
from collections import Counter
import numpy as np
from shapely.geometry import LineString,Point
from core import req,sha,load,save,total,sites
from rtmodel import stats_of_area
from reconstruct import F,Scene,KINDS,fuse,rays
from observations import geometry,depth
from mount import assemble,SPECS


def readvotes(site,parts):
    rows=[];records=[];frames=0;counts=Counter();seen=set();locks=[]
    for part in parts:
        p=F/'estimates'/part/site/'ledger.json';a=load(p);v=a['stats']
        req(v['code']==sha(F/'reconstruct.py') and v['mask_sha']==sha(F/'pred'/(part+'.jsonl')),'stale observations')
        req(v['masks']==len(a['ledger']) and v['candidates']==len(a['candidates']),'ledger mismatch')
        locks.append(dict(batch=part,ledger_sha=sha(p),mask_sha=v['mask_sha']))
        counts.update(v['reasons']);frames+=v['frames']
        for r in a['candidates']:
            for key in ('xy','axis','view','perp'):
                if key in r:r[key]=np.array(r[key],float)
            r['batch']=part;r['site']=site;rows.append(r)
        for m in a['ledger']:
            key=(m['name'],m['index']);req(key not in seen,'duplicate measurement');seen.add(key)
            records.append(dict(m,batch=part))
    return rows,records,frames,counts,locks


def checked(v,f):
    a=v.astype('<f4');b=f.astype('<i4')
    req(np.isfinite(a).all() and a.shape[1]==b.shape[1]==3 and len(b) and b.min()>=0 and b.max()<len(a),'invalid_mesh')
    req((stats_of_area(a,b)>0).all(),'float32_degenerate')


def contact_depth(cams,item,feet):
    hits=[[] for _ in feet]
    for support in item['supports']:
        c=cams[support['sequence']];req(c['name']==support['name'],'contact camera')
        d=depth(c);q=(feet-c['C'])@c['R'].T@c['K'].T
        uv=np.rint(q[:,:2]/q[:,2:]).astype(int)
        for i,((u,w),foot) in enumerate(zip(uv,feet)):
            if not (10<=u<d.shape[1]-10 and 10<=w<d.shape[0]-10 and q[i,2]>0):continue
            ys,xs=np.mgrid[w-10:w+11,u-10:u+11];dz=d[ys,xs].ravel()
            xyz=rays(c,np.c_[xs.ravel()+.5,ys.ravel()+.5])*dz[:,None]+c['C']
            delta=xyz-foot;dist=np.linalg.norm(delta[:,:2],axis=1)
            use=(dz>1)&(dist<.35)&(abs(delta[:,2])<.095)
            if use.sum()>=8:hits[i].append(dict(name=c['name'],samples=int(use.sum()),median_z=float(np.median(delta[use,2]))))
    return hits


def retry_ground(sc,cams,records,frames,parts):
    # Revisit only physically clear unknown cells; require two fresh metric depth supports at final placement.
    from reconstruct import pixels,pole
    extra=[]
    for m in records:
        if m['reason']!='outside_water_or_occupied' or m['k']>=2:continue
        c=cams[m['sequence']];frame=frames[f"{sc.site}_{c['sequence']:05d}.jpg"]
        req(frame['name']==m['name']==c['name'] and frame['role']=='modeling' and m['batch'] in parts,'retry mismatch')
        raw=frame['instances'][m['index']];p=pole(c,pixels(raw)+.5,sc.ground)
        if not p:continue
        x,y=2*(p['xy']-sc.origin)
        if not (0<=x<sc.w and 0<=y<sc.h and sc.src[int(y),int(x)]>=2):continue
        if sc.blocked[int(2*y),int(2*x)] or sc.materials[sc.mat[int(y),int(x)]]=='water':continue
        extra.append(dict(m,**p,site=sc.site,source_sha=frame['sha256'],requires_depth=True))
    return extra


def safety(sc,item,feet,v,existing,contact=None):
    k=item['kind'];p=item['xy'];axis=item['axis']
    retry=any(v.get('requires_depth') for v in item.get('supports',[]))
    measured=(k in ('bench','picnic_table') or retry) and contact is not None and len(contact)==len(feet) and all(len(m)>=2 for m in contact)
    def physical(point):
        if sc.valid(point):return True
        if not measured:return False
        x,y=2*(point-sc.origin)
        return (0<=x<sc.w and 0<=y<sc.h and not sc.blocked[int(2*y),int(2*x)] and sc.materials[sc.mat[int(y),int(x)]]!='water')
    if retry:req(measured,'no_stereo_contact')
    req((sc.valid(p) or (retry and physical(p))) and all(physical(x[:2]) for x in feet),'occupied_base')
    if k in ('lamp','pole'):
        footprint=Point(p).buffer(.49)
    else:
        x=(v[:,:2]-p)@axis
        line=LineString([p+x.min()*axis,p+x.max()*axis]);w=max(.075,.5*np.ptp((v[:,:2]-p)@np.array([-axis[1],axis[0]])))
        footprint=line.buffer(w,cap_style=2)
        pts=p+np.outer(np.linspace(x.min(),x.max(),max(6,int(np.ptp(x)*5))),axis)
        req(all(physical(x) for x in pts),'span_obstruction')
        if k in ('gate','fence'):
            ix,iy=np.floor(2*(pts-sc.origin)).astype(int).T
            road=sc.mat[iy,ix]==sc.materials.index('asphalt')
            if k=='gate':req(not road.any(),'gate_passage_risk')
            if k=='fence':
                req(not (.08<road.mean()<.85 and not road[0] and not road[-1]),'road_crossing_risk')
                predicted=np.interp((pts-p)@axis,(feet[:,:2]-p)@axis,feet[:,2])
                req(abs(sc.ground(pts)-predicted).max()<.2,'unresolved_terrain_break')
    req(not any(footprint.intersects(g) for g in existing),'overlapping_fit')
    return footprint


def measure(item,cams,ground,frames):
    from reconstruct import pixels,cKDTree
    h=item['height'];xy=item['xy'];base=np.r_[xy,ground(xy)]
    xi=np.linspace(-.4,.4,16)
    if item['k']<2:line=base+np.outer(xi+.5,[0.,0.,h])
    else:
        pts=xy+np.outer(xi,item['axis']*item['length'])
        line=np.c_[pts,ground(pts)+h*.6]
    out=[]
    for support in item['supports']:
        c=cams[support['sequence']]
        raw=frames[f"{support['site']}_{c['sequence']:05d}.jpg"]
        req(raw['name']==c['name']==support['name'] and raw['sha256']==support['source_sha'],'reprojection camera collision')
        uv=pixels(raw['instances'][support['index']])+.5
        uvw=(line-c['C'])@c['R'].T@c['K'].T
        px=uvw[:,:2]/np.maximum(uvw[:,2:],.01)
        distances=cKDTree(uv).query(px)[0];hit=float(np.mean(distances<=3.5))
        out.append(dict(name=c['name'],sample_count=len(px),coverage_3p5_px=hit,mask_distance_p90_px=float(np.quantile(distances,.9)),
                        inlier=bool(np.min(uvw[:,2])>1 and hit>=.65),line_px=px[[0,-1]].tolist()))
    return out


def clip_span(item,valid):
    # Retain the longest continuous measured subset. Do not cross a no-data interval.
    length=item['length'];axis=item['axis'];center=item['xy']
    u=np.linspace(-length/2,length/2,max(4,int(np.ceil(length/.08))+1))
    ok=np.array([valid(p) for p in center+np.outer(u,axis)],bool)
    if ok.all():return item
    spans=np.flatnonzero(np.diff(np.r_[False,ok,False])).reshape(-1,2)
    if not len(spans):raise ValueError('no_ground_span')
    start,end=max(spans,key=lambda s:s[1]-s[0]);a=u[start]+.12;b=u[end-1]-.12
    req(b-a>=2.4,'no_ground_span')
    return dict(item,xy=center+axis*((a+b)/2),length=float(b-a),parent_xy=center,parent_length=length,
                excluded_length=float(length-b+a),clip_reason='insufficient continuous support or occupied')


def emit(site,parts,root):
    sc=Scene(site);cams=geometry(site);rows,records,frames,counts,locks=readvotes(site,parts)
    fused,bad=fuse(rows);folder=root/site;folder.mkdir(parents=True,exist_ok=True)
    passed=[];rejects=[];occupied=[]
    frames={r['key']:r for part in parts for r in map(json.loads,(F/'pred'/(part+'.jsonl')).read_bytes().splitlines()) if r['site']==site}
    req(len(frames)==sum(load(F/'estimates'/p/site/'ledger.json')['stats']['frames'] for p in parts),'repeated views')
    frame_count=len(frames)
    extra=retry_ground(sc,cams,records,frames,parts)
    if extra:
        claimed={(p['name'],p['index']) for f in fused for p in f['supports']}
        rescued,bad=fuse([r for r in rows if (r['name'],r['index']) not in claimed]+extra)
        fused.extend(rescued);rows.extend(extra)
    for item in sorted(fused,key=lambda r:(any(p.get('requires_depth') for p in r['supports']),-len(r['supports']),-r['peak_score'],r['residual_m'])):
        k=item['kind'];supports=item['supports'];base=item['xy']
        try:
            if k=='fence':item=clip_span(item,sc.valid);base=item['xy']
            reprojection=measure(item,cams,sc.ground,frames)
            good=sum(c['inlier'] for c in reprojection)
            req(good>=2 and good>=.67*len(reprojection)-.01,'reprojection_conflict')
            v,f,vr,fr,feet,meta=assemble(item,sc.ground)
            contact=contact_depth(cams,item,feet) if k in ('bench','picnic_table') or any(vote.get('requires_depth') for vote in supports) else None
            footprint=safety(sc,item,feet,v,occupied,contact)
            checked(v,f);checked(vr,fr)
        except ValueError as e:
            rejects.append(dict(candidate=item,reason=str(e),fallback='unchanged input scene'));continue
        material=SPECS[k][1];req(material in sc.m['material_names'],'material unavailable')
        code=f'FX{len(passed)+1:05d}'
        detail=folder/(code+'.npz');proxy=folder/(code+'_rt.npz')
        for p,vs,fs in ((detail,v,f),(proxy,vr,fr)):
            np.savez_compressed(p,v=np.asarray(vs,'<f8'),f=np.asarray(fs,'<i4'))
        evidence=dict(item,source='inferred',role='modeling',fit=meta,units='m',
            description='SAM3 mask consensus; elevated MVS for low objects, vertical inverse projection for shafts. Template and material are inferred.',
            support_grid=sc.ground_sha,foot_depth=contact,reproject=reprojection,mesh_sha=sha(detail),rt_sha=sha(proxy),faces=len(f),rt_faces=len(fr))
        row=dict(id=code,kind=k,material=material,source='inferred',inferred=True,mesh=detail.name,rt_mesh=proxy.name,
            xy=base,ground_xy=base,ground_z=float(sc.ground(base)),feet_xyz=feet,contact_xy=feet[:,:2],
            cameras=[r['name'] for r in supports],evidence=evidence)
        occupied.append(footprint);passed.append(row)
    stats=dict(site=site,frames=frame_count,registered_total=len(cams),masks=len(records),mask_ledger_count=sum(counts.values()),
          filtered_by=counts,depth_retry_votes=len(extra),classes_raw=Counter(KINDS[m['k']] for m in records),proposals=len(rows),rejected_votes=len(bad),
          vote_reasons=Counter(m['reason'] for m in bad),votes_in_fused=sum(len(p['supports']) for p in fused),fused=len(fused),
          rejected_fused=len(rejects),fit_reasons=Counter(r['reason'] for r in rejects),accepted=len(passed),
          kinds=Counter(p['kind'] for p in passed),sources=dict(inferred=len(passed),observed=0),
          residual_m=total([p['evidence']['residual_m'] for p in passed]),vlm_calls=0,locks=locks,
          reference='modeling views only; proposal accounting, not measured recall or independent validation')
    req(stats['votes_in_fused']+len(bad)==len(rows) and len(rejects)+len(passed)==len(fused),'unaccounted votes')
    save(folder/'fallback.json',dict(vote_rejections=bad,depth_retry_pool=extra,failed_fits=rejects,per_detection='../../estimates/<batch>/<site>/ledger.json',policy='retain input scene, no replacement'))
    save(folder/'stats.json',stats)
    save(folder/'patch.json',dict(site=site,extras=passed));verify(folder/'patch.json')
    return stats


def verify(path):
    patch=load(path);seen=set();keys=set()
    for row in patch['extras']:
        req(row['id'] not in seen and row['inferred'] and len(set(row['cameras']))==len(row['cameras'])>=2,'bad evidence')
        seen.add(row['id']);ev=row['evidence']
        for sup in ev['supports']:
            key=(sup['name'],sup['index']);req(key not in keys,'duplicate ownership');keys.add(key)
        for field,tag in [('mesh','mesh_sha'),('rt_mesh','rt_sha')]:
            p=path.parent/row[field];req(p.resolve().parent==path.resolve().parent and sha(p)==ev[tag],'invalid path or digest')
            with np.load(p) as z:checked(z['v'],z['f'])
    return len(seen)

if __name__=='__main__':
    dest=F/sys.argv[1];req(dest.resolve().is_relative_to(F) and sys.argv[2:],'destination/batches')
    all_stats=[]
    for s in sites:
        a=emit(s,sys.argv[2:],dest);print(s,a['accepted'],dict(a['kinds']),dict(a['fit_reasons']),flush=True);all_stats.append(a)
    save(dest/'summary.json',all_stats)
