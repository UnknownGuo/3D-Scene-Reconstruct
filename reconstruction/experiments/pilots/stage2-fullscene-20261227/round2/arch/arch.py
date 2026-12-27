
"""Local metric multiview roof & facade analysis. No external classifiers."""
from pathlib import Path
from collections import Counter, defaultdict
from itertools import combinations
import csv, sys, os, math, json
import numpy as np
import cv2
from core import sites, load, save, sha, req
from observations import geometry, depth
from rtmodel import FACETS, digest, readmesh, stats_of_area

cv2.setNumThreads(1)
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parents[1]
B=BASE/'buildings'

def review_table(out):
    records=[]
    for site in sites:
        rows=load(B/'materials_v2'/site/'receipt.json')['rows']
        cases=[r for r in rows if r['status'] in ('annotated_unresolved','reverted_to_proxy') or r.get('category')=='roof_metal']
        if not cases: continue
        cams=geometry(site)
        for r in cases:
            cat=r['category']
            options={'photovoltaic_occlusion':['photovoltaic','tile','roof_metal'],
                     'roof_metal':['skylight','metal_panel','shadow']}.get(cat,['glass','plastic','opaque_panel'])
            vs=[]
            for v in r['evidence']:
                c=cams[v['camera_seq']]
                req(c['role']==v['role']=='modeling' and c['name']==v['camera'],'camera mismatch')
                req(sha(B/v['crop'])==v['crop_sha256'],'crop changed')
                vs.append(dict(v,crop=str(B/v['crop']),outline=str(B/v['outline']),**{k:c[k].tolist() for k in ('K','C','R')}))
            records.append(dict(site=site,id=r['id'],status=r['status'],category=cat,reason=r['reason'],
                 question='仅判三角采光区性质' if cat=='roof_metal' else '仅判可见覆盖物，遮挡下不推断',options=options+['unknown'],views=vs))
    save(out/'pi_review.json',records)
    return records


from types import SimpleNamespace as NS
norm=np.linalg.norm

def unit(x):return x/np.maximum(norm(x,axis=-1,keepdims=True),1e-15)

def buildings(site):
    rt=BASE/'integrated'/site/'rt'
    m=load(rt/'manifest.json');req(m['mode']=='welded','not a welded ledger')
    rows={r['id']:r for r in load(B/'crops'/site/'review.json')['rows']}
    notes=load(B/'observations.json').get(site,{})
    objs=[o for o in m['objects'] if o['kind']=='building']
    req(len(objs)==len(rows) and set(rows)=={o['id'] for o in objs},'roster mismatch')
    bank=np.memmap(rt/'faces.bin',dtype=FACETS,mode='r')
    for o in objs:
        oid=o['id'];r=rows[oid];v,f=readmesh(rt/o['mesh'])
        la=bank[o['face_start']:o['face_start']+o['faces']]
        req(digest(v)==o['xyz_sha256']==r['vertex_sha256'] and digest(f)==o['tri_sha256']==r['triangle_sha256']
            and digest(la)==o['face_labels_sha256']==r['labels_sha256'],oid+' changed face ledger')
        v=v.astype(float);tri=v[f];N=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);area=norm(N,axis=1)/2
        groups=[]; keys=la['group'].astype('i8')*256+la['role'];ix=np.argsort(keys,kind='stable')
        for idx in np.split(ix,np.where(np.diff(keys[ix]))[0]+1):
            key=int(la['group'][idx[0]]);role=m['roles'][la['role'][idx[0]]]
            n=N[idx].sum(0)
            if norm(n)<1e-8:n=N[idx[area[idx].argmax()]]
            groups.append(NS(role=role,key=key,faces=idx,area=float(area[idx].sum()),n=unit(n)))
        yield NS(site=site,id=oid,obj=o,row=r,note=notes.get(oid,{}),v=v,f=f,tri=tri,area=area,groups=groups)


def camera_arrays(cs):
    req(all(c['role']=='modeling' and c['sequence']==i for i,c in enumerate(cs)) and
        len(set(c['name'] for c in cs))==len(cs),'not a modeling bank')
    a=NS(**{k:np.asarray([c[k] for c in cs]) for k in ('R','C','K','shape')})
    a.P=a.K@a.R
    return a

def project(c,xyz):
    req(c['role']=='modeling','unregistered camera')
    u=(np.asarray(xyz)-c['C'])@(c['K']@c['R']).T
    return np.where(u[...,2:]>1,u[...,:2]/np.maximum(u[...,2:],1.),-1.),u[...,2]

def choose(a,xyz,n,limit=5):
    # Probe equal-area samples, not a bounding box. Encourage complementary viewpoints.
    mid=xyz.mean(0);d=a.C-mid;ray=unit(d);cos=ray@n
    v=np.flatnonzero(cos>.25)
    if not len(v):return []
    cam=(xyz-a.C[v,None])@a.P[v].transpose(0,2,1)
    x,y,z=cam.transpose(2,0,1);h,w=a.shape[v].T
    ok=(z>1)&(x>3*z)&(x<(w[:,None]-3)*z)&(y>3*z)&(y<(h[:,None]-3)*z)
    coverage=ok.mean(1)
    score=cos[v]*np.sqrt(a.K[v,0,0]/norm(d[v],axis=-1))*coverage
    score[coverage<.21]=0;out=[];count=np.zeros(len(xyz))
    for _ in range(limit):
        q=score*(1+np.mean(ok*(count<2),axis=1))
        i=q.argmax()
        if q[i]<=0:break
        j=int(v[i]);out.append(j);count+=ok[i]
        score[ray[v]@ray[j]>math.cos(math.radians(8.2))]=0
    return out


Z=np.array([0.,0.,1.]); PITCH=.125
SAMPLE=np.dtype([('bgr','u1',3),('dz','<f4')])

def points(b,g):
    tri=b.tri[g.faces];u=unit(np.cross(Z,g.n));pt=tri.reshape(-1,3)
    if g.role=='wall' and g.area>8 and abs(g.n[2])<.002 and np.ptp(pt@g.n)<.002:
        origin=pt.mean(0);origin+=u*((pt-origin)@u).min()+Z*(pt[:,2]-origin[2]).min()
        flat=(tri-origin)@np.stack([u,Z],axis=1)/PITCH
        w,h=np.ceil(flat.max((0,1))).astype(int)
        mask=np.zeros((h,w),'u1')
        for t in flat:cv2.fillConvexPoly(mask,np.rint((t-.5)*256).astype('i4'),1,shift=8)
        y,x=np.nonzero(mask)
        if len(x)>64:
            xyz=origin+PITCH*((x+.5)[:,None]*u+(y+.5)[:,None]*Z)
            return NS(xyz=xyz,u=u,origin=origin,y=y,x=x,mask=mask)
    # One stratified area sequence per complete group; independent of triangle density.
    n=min(4000,max(40,int(16*g.area)))
    t=np.arange(n)+.5;ids=np.searchsorted(np.cumsum(b.area[g.faces]),t*g.area/n)
    r=np.sqrt(np.mod(t*.754877666,1));s=np.mod(t*.569840291,1)
    xyz=np.einsum('ki,kij->kj',np.c_[1-r,r*(1-s),r*s],tri[ids])
    return NS(xyz=xyz,mask=None)

def photo(c):
    req(c['role']=='modeling' and Path(c['name']).name==c['name'],'unregistered image')
    paths=[p/'images'/c['name'] for p in Path(c['path']).parents[1:3]]
    ps=[p.resolve(strict=True) for p in paths if p.is_file()]
    req(len(ps)==1 and ps[0].name==c['name'],'ambiguous registered photo')
    im=cv2.imread(str(ps[0]),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    req(im is not None and im.shape[:2]==tuple(c['shape']),'registered image shape')
    return ps[0],im

def key(b,g):return f'{b.id}/{g.role}/{g.key}'

def extract(site,out):
    out.mkdir(exist_ok=True,parents=True)
    bs=list(buildings(site));cs=geometry(site) if bs else []
    a=camera_arrays(cs) if cs else None;plan={};jobs=defaultdict(list);xyzs={};total=0;proof={}
    for b in bs:
        for v in b.row['views']:
            j=v['camera_seq'];req(v['role']==cs[j]['role']=='modeling' and v['camera']==cs[j]['name'],'camera mismatch')
            req(sha(B/v['crop'])==v['crop_sha256'],'first-round crop changed')
            proof[j]=v['photo_sha256']
        for g in b.groups:
            if g.role not in ('roof','wall','skylight','arch'):continue
            p=points(b,g).xyz;k=key(b,g);n=len(p)
            # A deterministic spread over the available sample lattice, not just the centre.
            sub=p[np.linspace(0,n-1,min(19,n)).astype(int)]
            chosen=choose(a,sub,g.n,7 if g.area>35 or g.role=='skylight' else 4)
            plan[k]=dict(offset=total,n=n,indices=chosen,hash=digest(p));total+=n*len(chosen)
            if chosen:xyzs[k]=p
            for i,j in enumerate(chosen):jobs[j].append((k,plan[k]['offset']+n*i))
    print('PLAN',site,len(bs),len(plan),len(jobs),total,flush=True)
    index={};dest=out/(site+'.npy')
    if total:
        tab=np.lib.format.open_memmap(dest,mode='w+',dtype=SAMPLE,shape=(total,))
    for m,j in enumerate(sorted(jobs)):
        c=cs[j];path,im=photo(c);D=depth(c);h,w=D.shape;photo_hash=sha(path)
        req(j not in proof or photo_hash==proof[j],'source photo mismatch')
        index[str(j)]=dict(camera=c['name'],role=c['role'],original=str(path),photo_sha256=photo_hash,
                           depth_sha256=c['sha256'],K=c['K'],R=c['R'],C=c['C'],shape=c['shape'])
        for k,offset in jobs[j]:
            p=xyzs[k];uv,z=project(c,p);x,y=np.rint(uv.T).astype('i4');ok=(x>=1)&(x<w-1)&(y>=1)&(y<h-1)&(z>1)
            row=tab[offset:offset+len(p)];row['dz']=np.nan
            if not ok.any():continue
            d=D[y[ok],x[ok]];row['bgr'][ok]=im[y[ok],x[ok]]
            row['dz'][ok]=np.where((d>1)&np.isfinite(d),z[ok]-d,np.nan)
        if (m+1)%100==0:print(site,m+1,'/',len(jobs),flush=True)
    if total:tab.flush();del tab
    save(out/(site+'.json'),dict(site=site,plan=plan,cameras=index,samples=total,
         sample_sha256=sha(dest) if total else None,manifest_sha256=sha(BASE/'integrated'/site/'rt/manifest.json')))
    print('READY',site,len(jobs),flush=True)

def reopen(site,out):
    rec=load(out/(site+'.json'));dest=out/(site+'.npy')
    req(rec['manifest_sha256']==sha(BASE/'integrated'/site/'rt/manifest.json'),'ledger changed')
    if rec['samples']:
        req(sha(dest)==rec['sample_sha256'],'bad observations');tab=np.load(dest,mmap_mode='r')
    cs=geometry(site) if rec['cameras'] else []
    for k,v in rec['cameras'].items():
        c=cs[int(k)];req(c['name']==v['camera'] and c['sha256']==v['depth_sha256'] and c['role']==v['role']=='modeling'
                        and all(np.array_equal(c[m],v[m]) for m in ('C','K','R','shape')),'invalid camera')
    def obs(b,g):
        row=rec['plan'][key(b,g)];i,n,j=row['offset'],row['n'],row['indices'];p=points(b,g)
        req(digest(p.xyz)==row['hash'],'point sequence drift')
        return p,j,tab[i:i+n*len(j)].reshape(len(j),n) if j else np.empty((0,n),SAMPLE)
    return cs,obs


def paint(data):
    h,s,v=cv2.cvtColor(data['bgr'],cv2.COLOR_BGR2HSV).transpose(2,0,1)
    return dict(sheet=(h>=15)&(h<=45)&(s>=62)&(v>=55),
        blue=(h>80)&(h<120)&(s>45)&(v>35),cold=(h>=82)&(h<=125)&(s>35)&(v>35)&(v<185),
        red=((h<11)|(h>172))&(s>65)&(v>60),cobalt=(h>=88)&(h<=125)&(s>95)&(v>75),
        pale=(s<44)&(v>140))

def fluting(p,data):
    from scipy.signal import find_peaks
    report=dict(rib_views=0,profiles=[])
    if p.mask is None or min(p.mask.shape)<10:return report
    for j,row in enumerate(data):
        field=np.zeros(p.mask.shape,'f4');field[p.y,p.x]=row['bgr'].mean(1)*(np.abs(row['dz'])<=.55)
        seen=field>0;horizontal=seen[:,1:]&seen[:,:-1];vertical=seen[1:]&seen[:-1]
        if min(horizontal.mean(),vertical.mean())<.23:continue
        dx=np.diff(field,axis=1);dy=np.diff(field,axis=0)
        xprofile=(np.clip(dx,-25,25)*horizontal).sum(0)/np.maximum(horizontal.sum(0),1)
        yprofile=(np.clip(dy,-25,25)*vertical).sum(1)/np.maximum(vertical.sum(1),1)
        peaks=find_peaks(np.abs(xprofile),height=4,distance=2)[0]
        if len(peaks)<3:continue
        # Repeated aligned edges, stronger along the upright seams than along the height.
        step=float(np.median(np.diff(peaks))*PITCH)
        if xprofile.std()<max(4.,1.45*yprofile.std()) or step>.78:continue
        report['profiles'].append(dict(local_view=j,edge_count=len(peaks),edge_pitch_m=round(step,3),vertical_rms=round(float(xprofile.std()),2)))
    report['rib_views']=len(report['profiles'])
    return report

def votes(cs,g,p,ii,data,prior):
    sel=np.linspace(0,len(p.xyz)-1,min(3500,len(p.xyz)),dtype=int)
    xyz=p.xyz[sel];full=data;data=data[:,sel]
    v=dict(role=g.role,group=g.key,area_m2=round(g.area,6),samples=len(sel),material=None,
           shared_samples=0,reason='insufficient distinct modeling cameras',views=[])
    if not ii:return v
    req(len(set(cs[i]['name'] for i in ii))==len(ii) and all(cs[i]['role']=='modeling' for i in ii),'invalid views')
    tol=.55 if g.role=='wall' else .35
    ok=np.abs(data['dz'])<=tol
    colors=paint(data);rays=unit(np.stack([cs[i]['C']-xyz for i in ii]))
    shared=np.zeros(len(sel),bool);active=np.zeros_like(ok);theta=0
    for i,j in combinations(range(len(ii)),2):
        dot=(rays[i]*rays[j]).sum(1);support=ok[i]&ok[j]&(dot<=math.cos(math.radians(8)))
        shared|=support;active[i]|=support;active[j]|=support
        if support.any():theta=max(theta,math.degrees(math.acos(np.clip(dot[support].min(),-1,1))))
    n=int(shared.sum());rate=n/len(sel);v.update(shared_samples=n,shared_ratio=round(rate,4),max_pair_deg=round(theta,2),tolerance_z_m=tol)
    for j,i in enumerate(ii):
        v['views'].append(dict(seq=i,camera=cs[i]['name'],depth_hits=int(ok[j].sum()),shared=int(active[j].sum()),
            median_bgr=np.median(data['bgr'][j,ok[j]],axis=0).astype(int).tolist() if ok[j].any() else None))
    if n<8 or rate<.18:
        v.update(reason='insufficient shared depth and angular baseline');return v
    ratios={k:round(float((m&active).sum()/active.sum()),4) for k,m in colors.items()}
    v.update(colors=ratios,contrast_bgr=np.round(data['bgr'][active].std(0),2).tolist(),reason='no unambiguous material signature')
    if g.role=='wall' and ratios['cobalt']>.45:v.update(fluting(p,full))
    if g.role in ('roof','arch'):
        if prior=='tile' and rate>=.42:
            v.update(material='tile',reason='reviewed overlapping tiles + common surface')
        elif prior=='roof_metal':
            if ratios['sheet']>=.62 and rate>=.22:
                v.update(material='roof_metal',reason='reviewed coated seams + panel vote')
            elif ratios['blue']>=.37 and ratios['sheet']<.23 and rate>=.30:
                v.update(material='glass',reason='reviewed skylight inside sheet field; glazing proxy')
        elif prior:v.update(reason='unresolved or occluded: '+prior)
    return v


def resolve(b,records):
    # Multi-view signatures only on entire named segments; proxies, not material assays.
    prior=b.note.get('category')
    for g,v in zip(b.groups,records,strict=True):
        c=v.get('colors');nz=g.n[2]
        if not c or v.get('material') or v['shared_ratio']<.32:continue
        contrast=np.mean(v['contrast_bgr']);view_bgr=[w['median_bgr'] for w in v['views'] if w['shared']>=5]
        if len(view_bgr)<2:continue
        median=np.median(view_bgr,axis=0)
        if g.role=='skylight' and prior=='repeated_skylight_rows' and c['pale']>.58:
            v.update(material='glass',reason='existing relief + reviewed rows + pale panel; glazing proxy, filler unverified')
        elif g.role=='roof' and not prior and g.area>=4:
            if .78<nz<.966 and c['red']>.48 and 6<contrast<65 and median[2]-median[0]>25:
                v.update(material='tile',reason='pitched and textured red-clay roof; inferred tile')
            elif nz>.968 and c['cobalt']>.58 and 5<contrast<55 and median[0]-median[2]>40:
                v.update(material='roof_metal',reason='shallow textured cobalt sheet; inferred metal')
        elif g.role=='wall' and g.area>9:
            change=float(norm(np.ptp(view_bgr,axis=0)))
            v['view_change_bgr']=round(change,3)
            if c['cobalt']>.50 and v.get('rib_views',0)>=2 and change<32:
                v.update(material='metal',reason='coherent cobalt + repeated vertical rib profiles; metal proxy')
            elif c['red']>.6 and 10<contrast<50 and median[2]-median[0]>36:
                v.update(material='brick',reason='textured red masonry proxy; painted finish not excluded')
            elif len(view_bgr)>=3 and change>20 and g.area>40 and c['cold']>.80 and c['blue']>.72 and 12<contrast<45 and 90<median[0]<190 and median[0]-median[2]>26:
                v.update(material='glass',reason='coherent blue reflective facade; glass proxy')
    return records


def clean_segments(b,records):
    # Keep atomic group membership, not a largest triangle or a face-centroid decision.
    if not any(r['material'] for r in records):return records
    adj=defaultdict(set);owner={}
    for i,g in enumerate(b.groups):
        if not records[i]['material']:continue
        for x,y,z in b.f[g.faces].tolist():
            for u,v in ((x,y),(y,z),(z,x)):
                e=(min(u,v),max(u,v));j=owner.setdefault(e,i)
                if i!=j and records[i]['material']==records[j]['material'] and g.role==b.groups[j].role:
                    adj[i].add(j);adj[j].add(i)
    seen=set()
    for i,r in enumerate(records):
        if i in seen or not r['material']:continue
        ids=[i];seen.add(i)
        for j in ids:
            for k in sorted(adj[j]-seen):seen.add(k);ids.append(k)
        area=sum(b.groups[j].area for j in ids)
        for j in ids:
            records[j]['connected_m2']=round(area,5)
            if area<2:records[j].update(reason='small disconnected segment: '+r['material'],material=None) if r['material'] else records[j].update(reason='small disconnected segment',material=None)
    return records


def close_roof_domains(b,records):
    # Remove proxy pinholes only in already reviewed, predominantly identified roof fields.
    if b.note.get('category') not in ('roof_metal','tile'):return records
    idx=[i for i,g in enumerate(b.groups) if g.role=='roof'];total=sum(b.groups[i].area for i in idx)
    if not total or sum(b.groups[i].area for i in idx if records[i]['material'])<.8*total:return records
    adj=defaultdict(Counter);owner={}
    for i in idx:
        for x,y,z in b.f[b.groups[i].faces].tolist():
            for a,c in ((x,y),(y,z),(z,x)):
                pair=(min(a,c),max(a,c));j=owner.setdefault(pair,i)
                if i==j:continue
                length=norm(b.v[a]-b.v[c]);adj[i][j]+=length;adj[j][i]+=length
    missing={i for i in idx if records[i]['material'] is None}
    while missing:
        block=[min(missing)];missing.remove(block[0]);boundary=Counter()
        for i in block:
            for j,d in adj[i].items():
                if j in missing:block.append(j);missing.remove(j)
                elif records[j]['material']:boundary[j]+=d
        area=sum(b.groups[i].area for i in block)
        if not boundary or area>=2:continue
        scores=Counter()
        for i,length in boundary.items():scores[records[i]['material']]+=length
        mat=scores.most_common(1)[0][0]
        donors=[i for i in boundary if records[i]['material']==mat]
        if sum(b.groups[i].area for i in donors)<area*.5:continue
        donor=max(donors,key=lambda i:boundary[i]);ref=records[donor]
        for i in block:
            old=records[i]
            records[i]=dict(old,local_votes=old,material=mat,reason='perimeter vote in reviewed field; inferred sub-2m2 transition',
               support_scope='adjacent supported domain (NOT direct local support)',reference_group=ref['group'],
               transition_area_m2=round(area,6),perimeter_m={m:round(d,5) for m,d in scores.items()},views=ref['views'],
               shared_samples=ref['shared_samples'],shared_ratio=ref['shared_ratio'],samples=ref['samples'],max_pair_deg=ref['max_pair_deg'])
    return records

def bind(b,cs,obs):
    records=[]
    for g in b.groups:
        if g.role not in ('roof','wall','arch','skylight'):
            rec=dict(role=g.role,group=g.key,area_m2=round(g.area,6),views=[],material=None,reason='non-envelope role retained')
        else:
            rec=votes(cs,g,*obs(b,g),b.note.get('category'))
        records.append(rec)
    records=close_roof_domains(b,clean_segments(b,resolve(b,records)));pool=defaultdict(list);cameras=defaultdict(Counter)
    for g,r in zip(b.groups,records,strict=True):
        mat=r['material'] or b.obj['material'];pool[mat].extend(g.faces.tolist())
        r.update(applied=mat,status='inferred' if r['material'] else 'fallback',face_count=len(g.faces))
        for w in r['views']:
            if w['shared']:cameras[mat][w['camera']]+=w['shared']
    rec=dict(id=b.id,site=b.site,prior=b.note,crops=b.row['views'],tri_sha256=b.obj['tri_sha256'],xyz_sha256=b.obj['xyz_sha256'],
             face_labels_sha256=b.obj['face_labels_sha256'],segments=records)
    assignments=[]
    for mat,idx in sorted(pool.items()):
        evidence=dict(source='inferred' if mat!=b.obj['material'] else 'fallback',receipt=f'buildings/{b.id}.json',
           tri_sha256=b.obj['tri_sha256'],area_m2=round(float(b.area[idx].sum()),5),cameras=[name for name,_ in cameras[mat].most_common(8)])
        assignments.append(dict(id=b.id,material=mat,faces=sorted(idx),evidence=evidence))
    return assignments,rec


from shapely import Polygon,MultiPoint,union_all,constrained_delaunay_triangles,contains_xy
from shapely.geometry.polygon import orient

def unproject_hit(c,xyz,dz):
    # dz is expected camera-z minus the depth at the matched pixel, not Euclidean range.
    rays=c['C']-xyz
    return xyz+rays*(dz/(rays@(-c['R'][2])))[:,None]

def viewproof(cs,indices,mid):
    names=sorted(set(indices));out=[]
    for i in names:
        c=cs[i];uv,z=project(c,mid);out.append(dict(camera=c['name'],seq=i,role=c['role'],uv=np.round(uv,2).tolist(),range_z_m=round(float(z),4)))
    dirs=unit(np.array([cs[i]['C']-mid for i in names]))
    sep=math.degrees(math.acos(np.clip((dirs@dirs.T).min(),-1,1)))
    return out,round(sep,3)

def roof_relief(b,g,cs,p,ii,data):
    if len(ii)<2 or g.area<70 or g.n[2]<.8 or b.note.get('category')!='roof_metal':return []
    base=b.tri[g.faces];org=base[0,0]
    if np.ptp(base@g.n)>.0003:return []
    # The prior identifies the contrast field; it supplies no position or shape.
    eligible=paint(data)['blue']&(data['dz']>.12)&(data['dz']<1.1)
    blocks=[]
    for j,k in enumerate(ii):
        sel=eligible[j]
        if sel.sum()<12:continue
        hits=unproject_hit(cs[k],p.xyz[sel],data['dz'][j,sel]);elev=(hits-org)@g.n
        blocks.append(np.c_[hits,elev,np.full(len(hits),k)])
    if len(blocks)<2:return []
    q=np.concatenate(blocks);q=q[(q[:,3]>.12)&(q[:,3]<.95)]
    if len(q)<80:return []
    q=q[np.argsort(q[:,4],kind='stable')];xyz=q[:,:3];X=np.c_[xyz[:,:2],np.ones(len(q))];keep=np.ones(len(q),bool)
    for _ in range(4):
        if keep.sum()<60:return []
        plane=np.linalg.lstsq(X[keep],xyz[keep,2],rcond=None)[0]
        err=np.abs(X@plane-xyz[:,2]);keep=err<.18
    if keep.mean()<.6 or norm(plane[:2])>.5:return []
    # Require independent depth support in local cells, not a convex hull of scattered blue pixels.
    step=.16;lo=q[keep,:2].min(0)-1;hw=np.ceil((q[keep,:2].max(0)-lo+1)/step).astype(int)[::-1]
    valid=np.zeros(hw,'u1');offsets=np.rint((q[:,:2]-lo)/step).astype(int)
    for j in ii:
        x,y=offsets[keep&(q[:,4]==j)].T;mask=np.zeros_like(valid);mask[y,x]=1
        valid+=cv2.dilate(mask,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)))
    support=cv2.morphologyEx((valid>=2).astype('u1'),cv2.MORPH_CLOSE,np.ones((5,5),'u1'))
    contours=cv2.findContours(support,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
    parent=union_all([Polygon(t[:,:2]) for t in base]).buffer(-.06);result=[]
    for cont in contours:
        outline=cv2.approxPolyDP(cont,.40/step,True).reshape(-1,2)*step+lo
        if len(outline)<3:continue
        poly=Polygon(outline).buffer(0).intersection(parent).simplify(.08)
        if poly.geom_type!='Polygon' or len(poly.interiors) or poly.area<6:continue
        poly=orient(poly,1);xy=np.array(poly.exterior.coords[:-1]);sel=contains_xy(poly,xyz[:,0],xyz[:,1])&keep
        counts=Counter(q[sel,4].astype(int).tolist());ids=[i for i,n in counts.items() if n>=20]
        if len(ids)<2:continue
        base_z=org[2]-(xy-org[:2])@g.n[:2]/g.n[2];top_z=xy@plane[:2]+plane[2]
        if (top_z-base_z).min()<.05 or (top_z-base_z).max()>1:continue
        vv=np.r_[np.c_[xy,base_z],np.c_[xy,top_z]];n=len(xy);idx={tuple(a):i+n for i,a in enumerate(xy)}
        faces=[[idx[tuple(k)] for k in orient(t,1).exterior.coords[:-1]] for t in constrained_delaunay_triangles(poly).geoms]
        for i in range(n):
            j=(i+1)%n;faces.extend([[i,j,j+n],[i,j+n,i+n]])
        views,sep=viewproof(cs,ids,xyz[sel].mean(0))
        if sep<8:continue
        for r in views:r['depth_inliers']=counts[r['seq']]
        ev=dict(views=views,separation_deg=sep,group=g.key,source='inferred',footprint_m2=round(poly.area,4),
             method='two-view blue contour + robust measured top plane; open contact rim on welded shell; glass engineering proxy',
             relief_m=np.round(np.percentile(top_z-base_z,[0,50,100]),4).tolist(),median_z_fit_m=round(float(np.median(err[sel])),4),
             plane_inlier_fraction=round(float(keep.mean()),4),surface_class='open_attached')
        result.append(NS(kind='skylight',mat='glass',ev=ev,v=vv,f=np.array(faces,'i4')))
    return result


def rectify(cs,g,p,ii,data):
    h,w=p.mask.shape;sz=(len(ii),h,w);offset=np.zeros(sz,'f4');hit=np.zeros(sz,bool);lum=np.zeros(sz,'u1');bgr=np.zeros((*sz,3),'u1')
    for j,k in enumerate(ii):
        ok=np.abs(data['dz'][j])<6
        if not ok.any():continue
        xyz=unproject_hit(cs[k],p.xyz[ok],data['dz'][j,ok])-p.origin
        x=np.floor(xyz@p.u/PITCH).astype(int);y=np.floor(xyz[:,2]/PITCH).astype(int);d=xyz@g.n
        inside=(x>=0)&(y>=0)&(x<w)&(y<h)&(d>=-1.8)&(d<2.6)
        x=x[inside];y=y[inside];offset[j,y,x]=d[inside];hit[j,y,x]=True
        bgr[j,y,x]=data['bgr'][j,ok][inside];lum[j]=cv2.cvtColor(bgr[j],cv2.COLOR_BGR2GRAY)
    return NS(offset=offset,lum=lum,bgr=bgr,hit=hit)


def segments(line):
    cuts=np.where(np.diff(np.r_[False,line.astype(bool),False]))[0]
    return cuts.reshape(-1,2).tolist()

def ledge_spans(a):
    # Offset is measured along the exterior wall normal, after per-pixel parallax correction.
    off=a.offset;num,h,w=off.shape
    if num<2 or w<18 or h<52:return []
    front=(off>.51)&(off<2.28)&a.hit
    if (front.sum((1,2))>22).sum()<2:return []
    dense=np.stack([cv2.dilate(m.astype('u1'),np.ones((3,3),'u1')) for m in front]);common=dense.sum(0)>=2
    raw=cv2.morphologyEx(common.astype('u1'),cv2.MORPH_CLOSE,np.ones((1,6),'u1'))
    raw=cv2.morphologyEx(raw,cv2.MORPH_OPEN,np.ones((1,16),'u1'))
    proposals=[]
    for y in np.flatnonzero(raw.any(1)):
        y=int(y)
        if y<23 or y+18>=h:continue
        for x0,x1 in segments(raw[y]):
            l=max(2,x0);r=min(w-2,x1);width=r-l
            if width<15 or common[y,l:r].mean()<.60:continue
            if common[y-8:y-4,l:r].mean()>.45 or common[y+13:y+17,l:r].mean()>.48:continue
            roi=np.s_[:,y-1:y+2,l:r];near=front[roi];avail=np.flatnonzero(near.any(1).mean(1)>.33)
            if len(avail)<2:continue
            d0=off[roi][near];d=float(np.median(d0));dev=float(np.median(abs(d0-d)))
            if not .57<d<2.25 or dev>.18:continue
            ok=near&(np.abs(off[roi]-d)<.22)
            ids=np.where(ok.any(1).mean(1)>.30)[0].tolist()
            if len(ids)<2:continue
            lower=np.s_[:,y-8:y-3,l:r];upper=np.s_[:,y+13:y+17,l:r]
            back=np.r_[off[lower][a.hit[lower]],off[upper][a.hit[upper]]]
            if len(back)<width or d-np.median(back)<.32:continue
            contrast=float(np.median(a.lum[roi][ok]))-float(np.median(np.r_[a.lum[lower][a.hit[lower]],a.lum[upper][a.hit[upper]]]))
            # Require photometric boundary support, not a uniform facade displaced from the shell.
            if abs(contrast)<12:continue
            rail=None;best=0
            for dy in range(7,11):
                band=np.s_[:,y+dy-1:y+dy+2,l:r];bright=a.lum[band];line=(np.abs(off[band]-d)<.20)&a.hit[band]
                rs=[i for i in ids if line[i].any(0).mean()>=.26]
                if len(rs)<2:continue
                lateral=(line[rs].any(1).sum(0)>=2).mean()
                if lateral<.22:continue
                centre=float(np.median(bright[line]));above=np.s_[:,y+dy+2:y+dy+5,l:r]
                if a.hit[above].sum()<width*.45:continue
                diff=abs(centre-float(np.median(a.lum[above][a.hit[above]])))
                if diff>=13 and lateral*diff>best:
                    rail=dict(rise=dy*PITCH,views=rs,common=round(float(lateral),3),edge_contrast=round(diff,2));best=lateral*diff
            strength=float(ok.sum()/width)+.03*width+(.9 if rail else 0.)
            proposals.append(dict(start=l,end=r,y=y,depth=round(d,4),mad=round(dev,4),back_delta=round(float(d-np.median(back)),4),
                                  views=ids,contrast=round(contrast,2),rail=rail,score=round(strength,3)))
    picked=[]
    def overlap(p,q):return min(p['end'],q['end'])-max(p['start'],q['start'])
    for p in sorted(proposals,key=lambda p:-p['score']):
        if any(abs(p['y']-q['y'])<16 and overlap(p,q)>-1 for q in picked):continue
        picked.append(p)
    # A single isolated horizontal band could be a canopy or a sign.
    return [p for p in picked if any(19<=abs(p['y']-q['y'])<=36 and overlap(p,q)>=.50*(p['end']-p['start'])
                                    and abs(p['depth']-q['depth'])<.35 for q in picked)]


from shapely import box

def wall_mesh(p,g,outline,near,far,post_base=False):
    poly=orient(outline,1);xy=np.array(poly.exterior.coords[:-1]);n=len(xy)
    origin=p.origin+xy[:,:1]*p.u+xy[:,1:]*Z
    v=np.r_[origin+g.n*near,origin+g.n*far];idx={tuple(a):i for i,a in enumerate(xy)}
    f=[]
    for tri in constrained_delaunay_triangles(poly).geoms:
        ids=[idx[tuple(k)] for k in orient(tri,1).exterior.coords[:-1]]
        f.append([i+n for i in ids])
        if near>0:f.append(ids[::-1])
    for i in range(n):
        j=(i+1)%n
        if post_base and xy[i,1]==xy[j,1]==xy[:,1].min():continue
        f.extend([[i,j,j+n],[i,j+n,i+n]])
    return v,np.array(f,'i4')

def platform(p,g,cs,ii,r):
    x0=r['start']*PITCH;x1=r['end']*PITCH;top=(r['y']+.5)*PITCH;d=r['depth'];width=x1-x0
    mid=p.origin+(x0+x1)*.5*p.u+Z*top+g.n*d
    views,sep=viewproof(cs,[ii[k] for k in r['views']],mid)
    if sep<8:return []
    kind='exterior_corridor' if width>=7.5 and d>=.78 else 'balcony'
    ev=dict(group=g.key,source='inferred',method='repeated projecting band; exposed span classification, not a traversal guarantee',
        surface_class='open_attached',span_m=width,projection_m=d,depth_mad_m=r['mad'],back_delta_m=r['back_delta'],
        boundary_contrast=r['contrast'],views=views,separation_deg=sep,standard_slab_thickness_m=.16)
    v,f=wall_mesh(p,g,box(x0,top-.16,x1,top),0,d)
    items=[NS(kind=kind,mat='concrete',v=v,f=f,ev=ev)]
    if r['rail']:
        rail=r['rail'];rise=rail['rise'];views,sep=viewproof(cs,[ii[k] for k in rail['views']],mid+Z*rise)
        if sep<8:return items
        # Repeated standard bays. Measured span and upper edge, not observed picket count.
        bays=max(1,round((width-.13)/1.14));posts=np.linspace(x0+.066,x1-.066,bays+1)
        z=top+rise;shape=union_all([box(posts[0]-.021,z-.047,posts[-1]+.021,z)]+
                     [box(x-.021,top,x+.021,z-.02) for x in posts]).simplify(.00001)
        v,f=wall_mesh(p,g,shape,d-.086,d-.04,True)
        rev=dict(ev,method='upper parallel edge + repeated standard bays, post spacing inferred',surface_class='open_rail',
            views=views,separation_deg=sep,bays=bays,bay_m=round(float(posts[1]-posts[0]),4),rise_m=rise,
            common_ratio=rail['common'],upper_edge_contrast=rail['edge_contrast'])
        items.append(NS(kind='railing',mat='metal',v=v,f=f,ev=rev))
    return items


def glass_panes(g,p,cs,ii,data):
    if p.mask is None or len(ii)<2 or min(p.mask.shape)<15:return []
    h,w=p.mask.shape
    hue,s,val=cv2.cvtColor(data['bgr'],cv2.COLOR_BGR2HSV).transpose(2,0,1)
    obs=(np.abs(data['dz'])<.51)
    c=(hue>=85)&(hue<=118)&(s>41)&(val>57)&(val<189)&obs
    core=np.zeros((h,w),'u1');core[p.y,p.x]=(c.sum(0)>=2)
    if core.sum()<100:return []
    blob=cv2.morphologyEx(core,cv2.MORPH_CLOSE,np.ones((3,4),'u1'))
    blob=cv2.morphologyEx(blob,cv2.MORPH_OPEN,np.ones((5,5),'u1'))
    found=[]
    for x,y,u,v,area in cv2.connectedComponentsWithStats(blob)[2][1:].tolist():
        if min(u,v)<8 or area<165 or area<.66*u*v or min(x,y,w-x-u,h-y-v)<2:continue
        # Tighten to stable rows/columns rather than filling the irregular component bounding box.
        patch=core[y:y+v,x:x+u];rows=np.flatnonzero(patch.mean(1)>.42);cols=np.flatnonzero(patch.mean(0)>.42)
        if not len(rows) or not len(cols):continue
        l=x+int(cols[0]);r=x+int(cols[-1])+1;bottom=y+int(rows[0]);top=y+int(rows[-1])+1
        if min(r-l,top-bottom)<8 or (r-l)*(top-bottom)<160:continue
        inside=core[bottom:top,l:r].mean();ring=core[bottom-2:top+2,l-2:r+2].copy();ring[2:-2,2:-2]=0
        outside=ring.sum()/(ring.size-(r-l)*(top-bottom))
        if inside<.56 or inside-outside<.27 or not p.mask[bottom:top,l:r].all():continue
        idx=(p.x>=l)&(p.x<r)&(p.y>=bottom)&(p.y<top);j=np.where(c[:,idx].mean(1)>.48)[0]
        if len(j)<2:continue
        common=(c[j][:,idx].sum(0)>=2).mean()
        if common<.49:continue
        # Two-view reflective signature (change inside the same depth-supported rectangle).
        medians=[np.median(data['bgr'][k,idx&c[k]],axis=0) for k in j]
        delta=float(norm(np.ptp(medians,axis=0)))
        if delta<8 or np.median(medians,axis=0)[0]<87:continue
        centre=p.origin+PITCH*((l+r)*.5*p.u+(top+bottom)*.5*Z)
        views,sep=viewproof(cs,[ii[k] for k in j],centre)
        if sep<8:continue
        bounds=np.array([l,bottom,r,top])*PITCH
        vv,ff=wall_mesh(p,g,box(*bounds),0,.035)
        ev=dict(source='inferred',group=g.key,views=views,separation_deg=sep,method='rectified cool rectangle; view-dependent reflectance; glazing proxy',
          surface_class='open_attached',common_ratio=round(float(common),4),outer_ratio=round(float(outside),4),
          color_change=round(delta,2),width_m=(r-l)*PITCH,height_m=(top-bottom)*PITCH,standard_relief_m=.035)
        found.append(NS(kind='glass_panel',mat='glass',v=vv,f=ff,ev=ev))
    return found


def tri_box(tri,lo,hi):
    # Closed triangle vs open interior of box: SAT face axes + edge cross-products.
    tri=tri[np.all((tri.max(1)>lo)&(tri.min(1)<hi),axis=1)]
    if not len(tri):return False
    t=tri-(hi+lo)*.5;half=(hi-lo)*.5;e=np.roll(t,-1,axis=1)-t
    n=np.cross(e[:,0],e[:,1]);ax=np.cross(e[:,:,None,:],np.eye(3)[None,None])
    axes=np.concatenate([n[:,None,:],ax.reshape(-1,9,3)],1)
    radius=np.abs(axes)@half;proj=t@axes.transpose(0,2,1)
    return bool(np.any(np.all((proj.max(1)>=-radius)&(proj.min(1)<=radius),axis=1)))

def contact(bs,b,g,p,items,placed):
    x=items[0];v=np.vstack([e.v for e in items]);tri=b.tri[g.faces];org=tri[0,0]
    axes=np.stack([p.u,Z,g.n],1) if g.role=='wall' else np.stack([np.eye(3)[0],np.eye(3)[1],g.n],1)
    basis=(tri-org)@axes;local=(v-org)@axes
    if np.max(np.abs(basis[...,2]))>.00045:return 'support not planar to 0.45 mm'
    near=local[:,2]<.0005
    if not near.any() or local[:,2].min()<-.0005:return 'off wall or penetrating'
    patch=union_all([Polygon(t[:,:2]) for t in basis]).buffer(.00001)
    if g.role=='wall':
        footprint=MultiPoint(local[near,:2]).convex_hull
    else:footprint=Polygon(local[near,:2])
    if footprint.area<.01 or not patch.covers(footprint):return 'unsupported contact perimeter'
    lo=local.min(0);lo[2]=.00055;hi=local.max(0)
    for other in bs:
        if hasattr(other,'obj'):
            a,z=np.array(other.obj['bbox_m'])
            if (v.max(0)<a).any() or (v.min(0)>z).any():continue
        if tri_box((other.tri-org)@axes,lo,hi):return 'solid in occupied envelope'
    for old in placed:
        if np.any(old.v.max(0)<v.min(0)) or np.any(old.v.min(0)>v.max(0)):continue
        if MultiPoint(old.v[:,:2]).convex_hull.intersects(MultiPoint(v[:,:2]).convex_hull):return 'overlap with another fixture'
    if len(items)>1:
        rail=items[1];back=(rail.v-org)@axes
        if abs(rail.v[:,2].min()-x.v[:,2].max())>.0002 or back[:,2].min()<=0 or back[:,2].max()>((x.v-org)@g.n).max():return 'unsupported rail'
    for e in items:
        e.ev['support_max_plane_error_m']=round(float(np.max(np.abs(basis[...,2]))),8)
    return None


def deliver(site,out):
    dest=out/site;dest.mkdir(exist_ok=False,parents=True);(dest/'mesh').mkdir()
    sample=ROOT/'samples';cs,obs=reopen(site,sample);index=load(sample/(site+'.json'));bs=list(buildings(site))
    cameras=index['cameras'];save(dest/'modeling_cameras.json',cameras)
    assignments=[];extras=[];placed=[];rend=[];areas=Counter();mats=Counter();back=Counter();typed=Counter();fbacks=Counter()
    counts=Counter();summary=dict(site=site,buildings=len(bs),welded_manifest_sha256=index['manifest_sha256'],
         sample_sha256=index['sample_sha256'],modeling_cameras=len(cameras),sample_view_pairs=index['samples'],vlm_calls=0)
    for b in bs:
        rows,rec=bind(b,cs,obs);assignments.extend(rows);chosen=[];dropped=[]
        for r in rows:
            mat=r['material'];mats[mat]+=1;areas[mat]+=r['evidence']['area_m2']
        for g,m in zip(b.groups,rec['segments'],strict=True):
            if g.role not in ('wall','roof','skylight','arch'):continue
            k=g.role;counts[k]+=1
            if m['material']:typed[k]+=1
            else:back[m['reason']]+=1
            if g.role=='skylight':
                m['detail']='existing welded skylight, no overlay';continue
            if g.role=='wall' and g.area>8:
                p,ii,data=obs(b,g)
                if p.mask is None or len(ii)<2:
                    m['detail']='insufficient wall size or separated views';continue
                blocks=[]
                if min(p.mask.shape)>=18 and p.mask.shape[0]>=52:
                    for cue in ledge_spans(rectify(cs,g,p,ii,data)):
                        it=platform(p,g,cs,ii,cue)
                        if it:blocks.append(it)
                        else:dropped.append(dict(group=g.key,reason='local parallax below 8 degrees',kind='ledge'))
                if not m['material']:blocks.extend([it] for it in glass_panes(g,p,cs,ii,data))
            elif g.role=='roof' and g.area>=70 and m['material']=='roof_metal':
                p,ii,data=obs(b,g);blocks=[[it] for it in roof_relief(b,g,cs,p,ii,data)]
            else:
                m['detail']='no supported independent relief';continue
            accepted=[]
            for items in blocks:
                refusal=contact(bs,b,g,p,items,placed)
                if refusal:
                    dropped.append(dict(group=g.key,reason=refusal,kind=items[0].kind,views=items[0].ev['views']));continue
                for item in items:
                    name=f'Arch_{b.id}_{item.kind}_{len(chosen):03d}';file=f'mesh/{name}.npz'
                    if item.kind=='railing':item.ev.update(support_id=chosen[-1])
                    np.savez(dest/file,v=item.v.astype('<f8'),f=item.f.astype('<i4'))
                    item.ev.update(mesh_sha256=sha(dest/file),cameras=[v['camera'] for v in item.ev['views']])
                    extras.append(dict(id=name,kind=item.kind,parent=b.id,material=item.mat,mesh=file,evidence=item.ev))
                    placed.append(item);chosen.append(name);accepted.append(name)
                    rend.append(dict(id=name,kind=item.kind,parent=b.id,centre_m=item.v.mean(0),bounds_m=[item.v.min(0),item.v.max(0)],
                         views=[dict(v,**cameras[str(v['seq'])]) for v in item.ev['views']]))
            m['detail']=accepted or ('geometric rejection' if blocks else 'no aligned multi-view relief or bounded window')
        rec.update(extras=chosen,rejected=dropped,geometry='unchanged welded parent')
        for kind in ('skylight','glass_panel','exterior_corridor','balcony','railing'):
            if not any(k['parent']==b.id and k['kind']==kind for k in extras):
                msg='existing welded group' if kind=='skylight' and b.row['skylight_groups'] else 'no independent accepted multiview support'
                rec.setdefault('detail_fallback',{})[kind]=msg;fbacks[kind+' / '+msg]+=1
        save(dest/'buildings'/(b.id+'.json'),rec)
    save(dest/'render_views.json',rend)
    save(dest/'patch.json',dict(site=site,assignments=assignments,extras=extras))
    summary.update(material_buildings=dict(mats),areas_m2={k:round(z,3) for k,z in areas.items()},
        segments=dict(counts),typed_segments=dict(typed),segment_fallbacks=dict(back),
        detail_count=dict(Counter(t['kind'] for t in extras)),detail_fallbacks=dict(fbacks),
        with_material=len({r['id'] for r in assignments if r['evidence']['source']=='inferred'}),
        with_extras=len({r['parent'] for r in extras}),patch_sha256=sha(dest/'patch.json'))
    save(dest/'summary.json',summary);return summary


def run(root,names=sites):
    req(root.resolve().is_relative_to(ROOT),'out of workspace');root.mkdir(exist_ok=False)
    index=[]
    for s in names:
        summary=deliver(s,root);index.append(summary)
        print(s,summary['buildings'],summary['material_buildings'],summary['detail_count'],flush=True)
    save(root/'index.json',index)

if __name__=='__main__':
    run(ROOT/(sys.argv[1] if len(sys.argv)>1 else 'out'))
