"""Re-sample the actual float32 export, not the pre-triangulation grid."""
from ground import HERE,P,EV,MAT,WATER,ROADS,GREEN,PRIOR,FROZEN,require,ptr,cross,load,sha
from rtmodel import readmesh,digest
import ctypes as ct
import numpy as np
import weakref

lib=ct.CDLL(str(HERE/'tiles.so'));lib.create_grid.restype=ct.c_void_p
closest=ct.CDLL(str(P/'objects/clip.so')).closest;closest.restype=None
hit=ct.CDLL(str(P/'objects/physical.so')).hit

def clip(obj,support):
    x=np.ascontiguousarray(obj,'f8');y=np.ascontiguousarray(support,'f8');z=np.empty((len(y),5),float)
    require(x.shape[1:]==y.shape[1:]==(3,3) and len(x)>0 and len(y)>0,'clip inputs')
    closest(ptr(x),len(x),ptr(y),len(y),ptr(z));i=int(z[:,0].argmin())
    require(np.isfinite(z[i,0]) and z[i,0]<1.e5,'missing support')
    return float(z[i,0]),i,z[i,1:4].tolist(),int(z[i,4])

class Sheet:
    def __init__(self,v,f):
        self.v=np.ascontiguousarray(v,'f4');self.f=np.ascontiguousarray(f,'i4')
        require(v.shape[1]==f.shape[1]==3 and f.min()>=0 and f.max()<len(v) and np.isfinite(v).all(),'sheet errors')
        self.bounds=np.r_[self.v[:,:2].min(0),self.v[:,:2].max(0)].astype('f8')
        self.grid=ct.c_void_p(lib.create_grid(len(f),ptr(self.v),ptr(self.f),ptr(self.bounds)))
        require(bool(self.grid),'no index');self.close=weakref.finalize(self,lib.drop_grid,self.grid)
    def under(self,t):
        p=t.reshape(-1,3)[:,:2];b=np.r_[p.min(0)-.0001,p.max(0)+.0001].astype('f8');k=2048
        while True:
            a=np.empty(k,'i4');n=lib.box_query(self.grid,ptr(b),k,ptr(a))
            if n<=k:break
            k=n
        ids=a[:n];tri=self.v[self.f[ids]].astype(float)
        orient=cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);require((orient>=0).all(),'flips')
        return ids[orient>0],tri[orient>0],tri[orient==0]
    def at(self,xy,low=False):
        a=np.ascontiguousarray(xy,'f8');require(a.shape==(len(a),2),'XY shape')
        z=np.empty(len(a));ids=np.empty(len(a),'i4')
        lib.query(self.grid,len(a),ptr(a),int(low),ptr(z),ptr(ids));return z,ids

def actual(site,row):
    v,f=readmesh(FROZEN/site/'stage2/rt'/row['mesh'])
    require(digest(v)==row['xyz_sha256'] and digest(f)==row['tri_sha256'],'stale part '+row['id'])
    return v[f].astype(float)

def canopies(site,sheet,md):
    table={};failed=[]
    for row in md['objects']:
        if row['kind']!='canopy':continue
        t=actual(site,row); _,support,_=sheet.under(t);gap=clip(t,support)[0]
        table[row['entity']]=gap
        if not 2.0<=gap<=3.0:failed.append(row['entity'])
    require(len(table)==sum(x['kind']=='canopy' for x in md['entities'].values()),'canopy roster')
    return table,failed

def stats(values):
    a=np.asarray(values,dtype=float).ravel();require(np.isfinite(a).all(),'non-finite measurement')
    if not a.size:return {'n':0}
    q=np.percentile(a,[0,50,90,99,100]);return dict(n=len(a),mean=float(a.mean()),**dict(zip(('min','median','p90','p99','max'),q.tolist())))

def overlap(t,r):
    if not len(r):return False
    a,b=(np.ascontiguousarray(v,'f8') for v in (t,r))
    yes=hit(ptr(a),len(a),ptr(b),len(b));require(yes>=0,'CGAL contact failure');return bool(yes)

def track_ends(transform,local):
    # Identical to the registered 24% end-footprint definition, in metres.
    lo,hi=local.min(0),local.max(0)
    for a,b in ((0.,.24),(.76,1.)):
        p=np.array([[lo[0]+u*(hi[0]-lo[0]),y,lo[2]] for u,y in [(a,lo[1]),(b,lo[1]),(b,hi[1]),(a,hi[1])]])
        q=p@transform[:3,:3].T+transform[:3,3];yield q[[[0,1,2],[0,2,3]]]

def support(site,sheet,out,md):
    root=P/'objects/runs/final4h';cars=root/'qa'/(site+'_cars.json'); base=root/'qa/actual'/(site+'.json')
    records=load(cars)['cars']; prior=load(base)['vehicles']
    rows={};objects={x['id']:x for x in md['objects'] if x['kind']=='vehicle'}
    require(set(records)==set(prior) and {k for car in records.values() for k in car['ids']}==set(objects),'vehicle roster')
    values=[];nom=[];angle=[];warnings=[];deltas=[];tracks=0
    for uid,car in records.items():
        ref=prior[uid];pts=np.array(car['contacts']); z,ids=sheet.at(pts[:,:2]);p=pts[:,2]-z
        require(p.shape==(4,) and (ids>=0).all() and not car['walls'] and not car['other_cars'],('invalid contacts',uid))
        t=np.asarray(car['transform']);R=t[:,:3,:3]/np.linalg.norm(t[:,:3,:3],axis=1)[:,None,:]
        pitch=np.rad2deg(np.arctan2(-R[:,2,0],np.hypot(R[:,0,0],R[:,1,0])))
        roll=np.rad2deg(np.arctan2(R[:,2,1],R[:,2,2]));tilt=float(max(abs(pitch).max(),abs(roll).max()))
        tracked=car['kind']=='tracked';tracks+=int(tracked);gaps=[];parts=[]
        for i,key in enumerate(car['ids']):
            obj=actual(site,objects[key]); ix,top,wall=sheet.under(obj)
            gap,k,point,facet=clip(obj,top)
            require(gap>=0 and not overlap(obj,top) and not overlap(obj,wall),('solid collision',key,gap))
            parts.append(dict(id=key,whole_m=gap,min_ground_face=int(ix[k]),at=point,part_triangle=facet,
                evidence=EV[out['evidence'][ix[k]]],material=MAT[out['mat'][ix[k]]]))
            if i and tracked:
                with np.load(root/'library/tracked.npz') as model:
                    for section in track_ends(t[i],model['v'+str(i)]):gaps.append(clip(section,sheet.under(section)[1])[0])
            elif i:gaps.append(gap)
        require(len(gaps)==4,('part missing',uid))
        d=np.r_[p-ref['nominal_m'],np.asarray(gaps)-ref['support_gaps_m']]
        allgaps=np.r_[p,gaps];low,high=allgaps.min(),allgaps.max()
        require(np.max(abs(p-car['nominal_gap_m']))<.0001 and np.max(abs(d))<=1.e-7,('changed physical support',uid,d))
        require(tilt<=10 and low>=-.05 and high<=.15,('hard grounding failure',uid))
        if high>.06:warnings.append(uid)
        require(high<=.06 and low>=0,('legacy grounding regression',uid))
        rows[uid]=dict(parts=parts,tracked=tracked,pitch_deg=pitch.tolist(),roll_deg=roll.tolist(),
                      contacts=pts.tolist(),witness_faces=ids.tolist(),nominal_m=p.tolist(),physical_m=gaps,
                      frozen_nominal_m=ref['nominal_m'],frozen_physical_m=ref['support_gaps_m'])
        values+=gaps;nom+=p.tolist();angle.append(tilt);deltas+=abs(d).tolist()
    return dict(vehicles=len(rows),whole_tires=4*(len(rows)-tracks),track_end_zones=4*tracks,supports=len(nom),
          max_gap_delta_m=max(deltas,default=None),physical_m=stats(values),nominal_m=stats(nom),
          max_tilt_deg=max(angle,default=None),warnings=len(warnings),warning_ids=warnings,hard_failures=0,
          old_world_sha256=sha(base),roster_sha256=sha(cars)),rows

from ground import edges,turns,specks,inputs,nd
import sys
sys.path.insert(0,str(P/'terrain'))
from sampler import Terrain

def centres(sheet,shape):
    z=np.empty(shape,float);ix=np.empty(shape,'i4');h,w=shape
    for j in range(0,h,128):
        y,x=np.mgrid[j:min(h,j+128),0:w];xy=sheet.bounds[:2]+.25+np.c_[x.ravel(),y.ravel()]*.5
        height,face=sheet.at(xy);z[j:j+128]=height.reshape(y.shape);ix[j:j+128]=face.reshape(y.shape)
    require((ix>=0).all() and np.isfinite(z).all(),'missed cell centre')
    return z,ix

def curve_report(m,delta,cliff):
    masks=dict(shoreline=(m==WATER),road=(m==ROADS),green=np.isin(m,GREEN),materials=m)
    seg={k:edges(mask) for k,mask in masks.items()};seg['steps']=cliff
    out={}
    for k,e in seg.items():
        d=turns(e,delta.reshape(-1,2),m.shape[1]+1)
        out[k]=dict(segments=len(e),turn_rad=d['turn_after_rad'],corners_ge75=d['corners_ge75_after'])
    return out

def actual_edges(sheet,out,review,count):
    # Recover lattice IDs from actual float32 vertices without using the construction mapping.
    # Each projected semantic edge must be represented on both incident sheet sides.
    m=review['after']; w=m.shape[1]+1; n=(m.shape[0]+1)*w
    ij=np.rint(2*(sheet.v[:,:2].astype(float)-sheet.bounds[:2])).astype('i4');l=ij[:,1]*w+ij[:,0]
    require(np.array_equal((sheet.bounds[:2]+ij*.5+review['delta'].reshape(-1,2)[l]).astype('f4'),sheet.v[:,:2]),'edge/XY lineage')
    seg=edges(m); key=seg[:,0].astype('i8')*n+seg[:,1];order=np.argsort(key);key=key[order];seg=seg[order]
    if not len(key):return 0
    # O(1) per neighbor lookup for unit-spaced edges; non-unit CDT interior edges
    # cannot be part of the half-cell semantic graph.
    tab=np.full((2,n),-1,'i4');tab[(seg[:,1]-seg[:,0]==w).astype(int),seg[:,0]]=np.arange(len(key))
    hits=np.zeros(len(key),int);lo=np.full(len(key),255,'u1');hi=np.zeros(len(key),'u1')
    for b in range(0,count,180000):
        t=slice(b,min(count,b+180000));f=l[sheet.f[t]];mat=out['mat'][t]
        for j in range(3):
            d=abs(f[:,j]-f[:,j-1]);idx=tab[(d==w).astype(int),np.minimum(f[:,j],f[:,j-1])]
            hit=(idx>=0)&((d==w)|(d==1));ii=idx[hit]
            np.add.at(hits,ii,1);np.minimum.at(lo,ii,mat[hit]);np.maximum.at(hi,ii,mat[hit])
    require((hits==2).all() and (lo<hi).all(),'missing constrained seam or material ownership')
    return len(key)

def contact_heights(site,sheet,old,prior):
    path=P/'work/lines'/site;d=load(path/'targets.json');roster=load(path/'rays.json')
    require(sha(path/'targets.json')==roster['targets'],'target binding')
    pts=np.asarray(d['xyz']).reshape(-1,3)[:,:2];label=np.asarray(d['labels']);orig=old(pts)
    z,i=sheet.at(pts);z1,_=prior.at(pts);delta=abs(z-orig);delta1=abs(z1-orig);result={}
    for name in ('wall_foot','wheel'):
        mask=label==roster['kind'].index(name);q=delta[mask];m=delta1[mask]
        require(int(mask.sum())==roster['groups'][name]['total'] and (i[mask]>=0).all(),'missing original targets')
        result[name]=dict(count=len(q),exact=int((q<1.e-8).sum()),vs_frozen_m=stats(q),round1_vs_frozen_m=stats(m))
        require((q<1.e-8).all(),('contact surface moved',name,result[name]))
    return result,dict(original=orig,round1=z1,round2=z,actual_face=i,target_xyz=np.asarray(d['xyz']).reshape(-1,3),label=label)

def metrics(site,sheet,out,review,report):
    path=PRIOR/site;raw,sample,_,_=inputs(site); old=Terrain(site,raw.parent.parent)
    a=load(path/'audit.json');require(sha(path/'Terrain.npz')==a['candidate_sha256'] and a['source_sha256']==old.version,'prior input')
    with np.load(path/'Terrain.npz') as t:prior=Sheet(t['v'],t['f'])
    contacts,detail=contact_heights(site,sheet,old,prior)
    z0=.5*(old.z[...,0].astype(float)+old.z[...,2]);z1,_=centres(prior,z0.shape);prior.close()
    z2,faces=centres(sheet,z0.shape)
    require(np.array_equal(out['mat'][faces],review['after']) and np.array_equal(out['groups'][faces],old.group),'centre ownership')
    verified=actual_edges(sheet,out,review,report['top_faces'])
    with np.load(path/'review.npz') as t:m1,delta1=t['after'],t['delta']
    compare={}; masks=[('frozen',old.mat,np.zeros_like(delta1)),('round1',m1,delta1),('round2',review['after'],review['delta'])]
    for label,m,delta in masks:
        compare[label]=curve_report(m,delta,review['cliff']);compare[label]['tiny_dry_components']=specks(m)[1]
    # Compare all usable dry five-point stencils. Exclusion is based solely on
    # original geometry. Results are changes, not an independent survey error.
    def band(z):
        a=z[1:-1,1:-1];l=z[1:-1,:-2];r=z[1:-1,2:];d=z[:-2,1:-1];u=z[2:,1:-1]
        return a,l,r,d,u
    mid,l,r,d,u=band(z0)
    grade=np.hypot(r-l,u-d);jump=np.maximum(abs(l+r-2*mid),abs(u+d-2*mid))
    cont=continuous(old.mat,jump,review)
    slope=cont&(grade>np.tan(np.radians(8)));hard=cont&~slope&(old.mat[1:-1,1:-1]==ROADS)
    groups={'all_continuous':cont,'hard_flat':hard,'slope':slope,'other_flat':cont&~slope&~hard,
            'break_or_nearby':(~cont)&(old.mat[1:-1,1:-1]!=WATER)}
    rough={k:{} for k in groups}
    for label,z in (('frozen',z0),('round1',z1),('round2',z2)):
        a,l,r,d,u=band(z);curv=np.abs((l+r+d+u)*.25-a)
        bend=np.maximum(abs(np.arctan(2*(r-a))-np.arctan(2*(a-l))),abs(np.arctan(2*(u-a))-np.arctan(2*(a-d))))
        for k,mask in groups.items():
            rough[k][label]=dict(**stats(curv[mask]),bend_ge15=int((bend[mask]>=np.radians(15)).sum()),
                     bend_ge30=int((bend[mask]>=np.radians(30)).sum()),abs_dz_at_same_xy_m=stats(abs(a[mask]-mid[mask])))
    core=load(P/'revision2/takeover_r5/evidence/stage1_receipt.json')['sites'][site]
    require(core['terrain_sha']==old.version and core['core_cells']>0,'wrong core')
    measures=dict(all_centres=z0.size,core_cells=core['core_cells'],missing=0,core_missing=0,prior_triangles=audit_faces(path),
       prior_sha256=sha(path/'Terrain.npz'),contact_targets=contacts,matched_vector_edges=verified,curves=compare,
       roughness=rough['all_continuous'],by_surface=rough,abs_dz_at_same_xy_m=stats(abs(z2-z0)))
    detail.update(frozen_z=z0.astype('f4'),round1_z=z1.astype('f4'),round2_z=z2.astype('f4'),continuous=cont)
    return measures,detail

def audit_faces(path):return load(path/'audit.json')['faces_after']

def hydrology(site,sheet,out,rev,r):
    raw,_,_,_=inputs(site);original=Terrain(site,raw.parent.parent)
    ledger=P/'revision2/water/qa/fix.json';fix=load(ledger);qa=fix['summary'][site]
    require(qa['terrain_sha256']==original.version,'water revision changed')
    wet=rev['after']==WATER;require(np.array_equal(wet,original.mat==WATER),'cross-water relabel')
    count=r['top_faces'];faces=out['mat'][:count]==WATER
    parents=rev['parent_triangle'][:count]//2
    require(np.array_equal(wet.ravel()[parents],faces),'cross-water ownership')
    wc,nb=nd.label(wet);info=[];checked=0;high=[];dam=None
    # Every water vertex and every component, not just centre samples.
    if wet.any():
        wi=np.flatnonzero(faces);ids=wc.ravel()[parents[wi]];values=sheet.v[sheet.f[wi],2]
        levels=original.z[...,0].ravel()[parents[wi]]
        require((values==levels[:,None]).all(),'bridged water levels')
        for bi,sl in enumerate(nd.find_objects(wc),1):
            sel=wc[sl]==bi;zs=original.z[sl][sel];idx=wi[ids==bi];groups=original.group[sl][sel]
            # Group 13 is frozen outer extension, including wet extension. Do not
            # relabel it as a basin. Every face must retain its component's exact group set.
            base_groups=np.unique(groups[groups!=13])
            require(len(idx)>0 and np.ptp(zs)==0 and len(base_groups)==1 and
                    np.array_equal(np.unique(out['groups'][idx]),np.unique(groups)) and
                    np.array_equal(out['groups'][idx],original.group.ravel()[parents[idx]]),'mixed water group')
            tri=sheet.v[sheet.f[idx]].astype(float);area=cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]).sum()/2
            info.append(dict(id=bi,group=int(base_groups[0]),extension_cells=int((groups==13).sum()),water_m=float(zs[0,0]),cells=int(sel.sum()),
                        projected_m2=float(area),frozen_m2=float(sel.sum()*.25),faces=len(idx)))
        # Preserve the old 8-connected dry / 4-connected water, peak-corner >2 m rule.
        # Under positive cell warp this incidence graph is unchanged. Face parents
        # locate the whole new triangle; test every corner, not an average height.
        s8=np.ones((3,3),'u1');dry,ndom=nd.label(~wet,s8);edgeset=set(np.r_[dry[:,0],dry[:,-1],dry[0],dry[-1]])
        peaks=np.full(ndom+1,-np.inf);dc=dry.ravel()[parents]
        for j in range(0,len(dc),200000):
            stop=min(j+200000,len(dc));peak=sheet.v[sheet.f[j:stop],2].max(1)
            np.maximum.at(peaks,dc[j:stop],peak)
        for i,sl in enumerate(nd.find_objects(dry),1):
            if i in edgeset:continue
            sl=tuple(slice(a.start-1,a.stop+1) for a in sl);mask=dry[sl]==i
            w=np.unique(wc[sl][nd.binary_dilation(mask,structure=s8)&~mask]);require(np.isfinite(peaks[i]),'island not mapped')
            if len(w)==1 and w[0]>0 and peaks[i]>info[w[0]-1]['water_m']+2:high.append(i)
        require(not high,('dry island above 2 m requires review',high))
    for c in fix['components'][site] or []:
        if c['keep']:continue
        xy=sheet.bounds[:2]+.25+.5*np.asarray(c['cells'])[:,::-1];z,i=sheet.at(xy)
        require((i>=0).all() and (out['mat'][i]==WATER).all() and np.max(abs(z-c['wl']))<1.e-6,'water pillar reappeared')
        checked+=len(xy)
    damfile=P/'terrain/qa/cross/dam.json';stamp=load(damfile)
    if stamp['site']==site:
        with np.load(damfile.with_suffix('.npz')) as z:
            station=z['station'];knots=np.c_[z['knots_x'],z['knots_y']]
        a,ia=sheet.at(station,True);b,ib=sheet.at(knots,True)
        level=stamp['water_level_m']; dif=a-level; profile=b-level
        require(len(a)==stamp['n'] and (ia>=0).all() and (ib>=0).all() and (dif>0).all() and (profile>0).all(), 'dam overtop')
        require((out['mat'][np.r_[ia,ib]]!=WATER).all() and np.max(abs(a-original(station,'low')))<1e-7 and np.max(abs(b-original(knots,'low')))<1e-7,'changed dam')
        dam=dict(stations=len(a),groups=len(stamp['rows']),submerged=0,under_30cm=int((dif<.30).sum()),
                 minimum_m=float(dif.min()),continuous_minimum_m=float(profile.min()),knots=len(b))
    return dict(basins=nb,levels=info,level_change_m=0. if nb else None,wet_cells=int(wet.sum()),
          high_islands=len(high),previously_filled_checked=checked,dam=dam,legacy_sha256=sha(ledger))

def topology(v,f):
    fn=ct.CDLL(str(HERE/'topology.so')).topology
    v=np.ascontiguousarray(v,'f4');f=np.ascontiguousarray(f,'i4')
    require(f.min()>=0 and f.max()<len(v) and v.shape[1]==f.shape[1]==3,'indices')
    k=fn(len(v),ptr(v),len(f),ptr(f))
    require(k==0,('CGAL sheet',k,{1:'degenerate',2:'incidence',3:'mesh',4:'vertex fan',5:'component',6:'self-intersection',7:'exception'}.get(-k)))
    return dict(single_sheet=True,self_intersections=0,nonmanifold_vertices=0,degenerate_faces=0)

def continuous(mat,jump,review):
    cont=nd.binary_erosion(mat!=WATER)[1:-1,1:-1]&(jump<.20)
    cliff=review['cliff'];is_step=np.zeros(review['delta'].shape[:2],bool);is_step.ravel()[cliff]=True
    adj=is_step[1:,1:]|is_step[:-1,1:]|is_step[1:,:-1]|is_step[:-1,:-1]
    cont&=~nd.binary_dilation(adj)[1:-1,1:-1]
    return cont

def new_folds(before,after,stencils):
    def strong(z):
        x=np.diff(np.arctan(2*np.diff(z,axis=1)),axis=1)[1:-1]
        y=np.diff(np.arctan(2*np.diff(z,axis=0)),axis=0)[:,1:-1]
        return np.maximum(abs(x),abs(y))>=np.radians(30.)
    return np.pad(stencils&strong(after)&~strong(before),1)

def reject_folds(sheet,src,rev):
    h,w=rev['before'].shape
    z=src['v'][src['f'][:2*h*w:2,::2],2].astype('f4').astype(float).mean(1).reshape(h,w)
    jump=np.maximum(abs(np.diff(z,n=2,axis=0)[:,1:-1]),abs(np.diff(z,n=2,axis=1)[1:-1]))
    cont=continuous(rev['before'],jump,rev)
    trial,_=centres(sheet,z.shape)
    return new_folds(z,trial,cont)
