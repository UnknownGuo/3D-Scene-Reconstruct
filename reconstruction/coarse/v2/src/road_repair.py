"""Only revise pavement where a local plane has enough independent neighbouring support.
Never force a deletion to make the tyre check pass. Retain failed cases with flags."""
from clockwork import *
from common import Grid,Scene,base,groupfile,decode,tile_name
from cars import Catalog,outline,fit,consensus,rot
from chassis import adjust
from contact import frame
from geo import test_ground
from terrain import mesh
from scipy.ndimage import distance_transform_edt
from shapely.geometry import shape
from repair_faces import apply as clean
from collections import Counter
import shapely as sh
import shutil
original=V/'review/assembledA/original'
def static_rows():
    challenge={r['id']:r for r in get(V/'area/revisit/evidence.json')}
    rows=get(original/'vehicles.json');keep=[];excluded=[]
    for q in rows:
        t=challenge.get(q['id'])
        z=q['occupancy']
        q['corroborating']=[]
        if t:
            q['corroborating']=[x['gi']for x in t['observations'] if x['delay']>=40 and any(2 in v or 1 in v for _,v in x['hits'])]
            if q['time_uncertain'] and not t['confirmed'] and q['presence']<2 and z['raised']<2 and q['count']<3 and ((t['n']>=2 and z['clear']>=2) or z['clear']>=max(4,.43*z['n'])):
                excluded.append(dict(id=q['id'],xy=q['xy'],n=t['n'],empty=z['clear'],height_support=z['raised'],reason='unconfirmed_mobile'))
                continue
        if len(q['corroborating'])>=2:q['time_uncertain']=False
        keep.append(q)
    print('weak single-period vehicles excluded',len(excluded),[x['id'] for x in excluded])
    return keep,excluded
def at_plane(q,info,xy):
    return info['z']+(xy-q['xy'])@info['slope']
def rescale(q,info,g,d,lib,cl,observed):
    projected=[]
    for j in q['observations']:
        p=dict(observed[j]);C=np.array(cams[str(p['frame'])]['C'])
        ratio=(info['z']+.82-C[2])/(p['z']+.82-C[2])
        p.update(xy=(np.array(p['xy'])-C[:2])*ratio+C[:2],p=(np.array(p['p'])-C[:2])*ratio+C[:2],
                 z=info['z'],length=p['length']*ratio,width=p['width']*ratio)
        projected.append(p)
    groups=consensus(projected)
    group=max(groups,key=lambda t:(t['n'],-np.linalg.norm(t['xy']-q['xy'])))
    if group['n']<q['count']*.60:return None
    changed=dict(d)
    changed['terrain']=d['terrain'].copy();r,c=g.rc(q['xy']);sl=np.s_[max(r-15,0):min(g.h,r+16),max(c-15,0):min(g.w,c+16)]
    R,K=np.mgrid[sl];changed['terrain'][sl]=at_plane(q,info,g.xy(R,K))
    changed['height']=d['top']-changed['terrain']
    fresh,why=fit(g,changed,cl,projected,cams,group,lib)
    if fresh is None or np.linalg.norm(fresh['xy']-q['xy'])>2.45:return None
    fresh['observations']=[q['observations'][u]for u in group['ids']]
    fresh['support_ids']=sorted(set(observed[j]['frame']for j in fresh['observations']))
    fresh['time_uncertain']=bool(q['time_uncertain'] or len(fresh['support_ids'])<2)
    fresh['uncertain']=True
    return fresh
def run(dest,stage='v1'):
    s=Scene();g,d=base(s);lib=Catalog(s);rows,excluded=static_rows();est=get(wk/'road-fit.json')
    f=dict(np.load(original/'ground.npz'));old_domain=f['domain'].copy()
    zsum=np.zeros(g.shape);wt=np.zeros(g.shape);grade=f['grade']
    cl=dict(np.load(wk/'cloud.npz'));floor=np.load(wk/'road.npz')
    obs=get(V/'area/both-obs.json');nearvert=np.load(wk/'support.npz')['walls']
    footprints=[shape(i['poly'])for i in get(wk/'footprints.json')]
    masses=sh.STRtree(footprints);boxes=[outline(t['xy'],t['yaw'],*t['size'][:2])for t in rows]
    cases=[];expansions=[];selected=[];pinned=np.zeros(g.shape,bool)
    for j,q in enumerate(rows):
        key=q['id'];x=np.asarray(q['xy']);model=est[key];fresh=None
        q['level_refit']=False
        if not model or not model['reliable']:continue
        step=model['delta'];lift=step>.60 and model['grade_match']<.25 and model['hull']<.1 and model['sectors']>=5 and model['share']>.58
        if not q['touch_uncertain'] and not lift:continue
        if abs(step)>.60 and not lift:continue
        if lift:
            r,c=g.rc(q['xy']);rr,cc=np.mgrid[max(0,r-3):r+4,max(0,c-3):c+4]
            surf=cl['maxz'][rr,cc]-at_plane(q,model,g.xy(rr,cc))
            if np.sum((surf>.6)&(surf<3.8))<4:continue
            fresh=rescale(q,model,g,d,lib,cl,obs)
            if fresh is None or fresh['error']>q['error']+.06:continue
            ob=outline(fresh['xy'],fresh['yaw'],*fresh['size'][:2])
            if any(ob.intersection(footprints[ii]).area>.001 for ii in masses.query(ob)):continue
            if any(i!=j and ob.intersects(b) and ob.intersection(b).area>.001 for i,b in enumerate(boxes)):continue
            if not g.value(d['valid'],fresh['xy'],False):continue
        ri,ci=g.rc(x);sl=np.s_[max(0,ri-20):min(g.h,ri+21),max(0,ci-20):min(g.w,ci+21)]
        R,K=np.mgrid[sl];xy=g.xy(R,K);h0=at_plane(q,model,xy)
        t=fresh if fresh is not None else q
        relative=np.abs((xy-t['xy'])@rot(np.deg2rad(t['yaw'])).T)-np.array(t['size'][:2])*.5
        dist=np.linalg.norm(np.maximum(relative,0),axis=2)
        support=np.zeros(h0.shape,bool)
        support[np.asarray(model['rr'])-sl[0].start,np.asarray(model['cc'])-sl[1].start]=True
        near=distance_transform_edt(~support)*g.s
        valid=d['valid'][sl]&d['e'][sl]&~f['building'][sl]&(f['cat'][sl]!=6)
        # Extend only between agreeing returns, within the measured scene, not across open boundaries.
        if lift:
            damp=np.clip((3.4-dist)/1.9,0,1)
            terrain=valid&(near<3.2)&((dist<1.3)|support|((near<1.3)&np.isin(d['label'][sl],[0,2,7])))
        else:
            damp=np.clip((1.28-dist)/.73,0,1)
            terrain=valid&(near<3.2)&(dist<1.28)&(abs(h0-grade[sl])<.75)
        allow=terrain&(damp>.01)
        # Protect other confirmed surfaces and vertical obstacles outside the vehicle.
        allow&=(dist<.65)|(nearvert[sl]<9)
        new=allow&~f['domain'][sl]&(dist<.81)&(near<3.1)
        allow&=old_domain[sl]|new
        if not allow.any():continue
        f['under'][sl][new]=True;f['domain'][sl][new]=True;f['estimated_class'][sl][new]=True
        f['cat'][sl][new]=2
        wgt=damp[allow]
        zsum[sl][allow]+=wgt*(h0[allow]-grade[sl][allow])
        wt[sl][allow]+=wgt
        pivots=(dist<.33)&allow
        pinned[sl][pivots]=True
        cases.append(dict(id=key,old_kind=q['kind'],kind=t['kind'],delta=step,lift=lift,added=new.sum(),revised=allow.sum(),distance=float(np.linalg.norm(t['xy']-x)),support=model['count']))
        if fresh is not None:
            boxes[j]=ob
            q['prior_kind']=q['kind'];q['prior_xy']=q['xy'];q['prior_z']=q['z']
            q.update(fresh,level_refit=True)
        else:
            q.update(slope=model['slope'],z=model['z'])
        selected.append(key)
    print('refits',[(v['id'],v['old_kind'],v['kind'],round(v['delta'],2),round(v['distance'],2),int(v['added']))for v in cases])
    f['grade']=(grade+zsum/np.maximum(wt,1)).astype('f')
    from grade_field import blend
    obs=(floor['n']>=3)&(floor['dev']<.10)&(abs(floor['z']-grade)<.28)
    f['grade']=blend(grade,f['grade'],(wt>.01)&(abs(grade-f['grade'])>.015),f['domain']&(f['cat']!=6),pinned,obs)
    added=f['domain']&~old_domain
    assert not np.any(f['domain']&~d['valid']) and not np.any(old_domain&~f['domain'])
    dest.mkdir(exist_ok=True,parents=True);s.work=dest
    for asset in ['evidence.json','base.npz','train.json','footprints.json','levels.json','levels.npz','elevated.npz','buildings.json','buildings.npz','trees.json','trees.npz']:
        if dest!=wk:shutil.copyfile(wk/asset,dest/asset)
    dump(dest/'road-updates.json',dict(excluded=excluded,refit=cases,cells=added.sum(),inferred=(wt>0).sum(),m2=added.sum()*g.s**2))
    np.savez(dest/'ground.npz',**f);groupfile(s,'terrain',mesh(g,f,s.config['tile_m']));test_ground(s)
    out=[]
    for q in rows:
        baseinfo={k:x for k,x in q.items()if k not in ['v0','nv','f0','nf']}
        t=lib.models[q['kind']];R=frame(q['yaw'],q['slope']);p=np.r_[q['xy'],q['z']]
        vt=(t['v']*q['scale'])@R.T+p;contacts=(t['contacts']*q['scale'])@R.T+p
        baseinfo.update(position=p,rotation=R,contacts=contacts,initial_adjustment=q['adjustment'],
            tile=tile_name(q['xy'],s.config['tile_m']),in_core=bool(g.value(d['core'],q['xy'],False)))
        out.append((baseinfo,vt,t['f'],None))
    groupfile(s,'vehicles',out)
    dump(dest/'car_solutions.json',dict(candidates=rows))
    adjust(s,False);clean(s)
if __name__=='__main__':run(V/'review/roadB')
