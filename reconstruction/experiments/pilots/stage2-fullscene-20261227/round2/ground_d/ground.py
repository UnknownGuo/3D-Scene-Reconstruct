"""Coupled semantic, height and support constraints on a welded source grid."""
import ctypes as ct
import hashlib, json, os, sys
from pathlib import Path
import numpy as np
from scipy import ndimage as nd
from exchange import MAT, EV, read

HERE=Path(__file__).resolve().parent
CELL=.5
ROADS=MAT.index('asphalt')
WATER=MAT.index('water')
GREEN=[MAT.index(m) for m in ('grass','crop')]
DRY=[ROADS, *GREEN, MAT.index('soil_dry'), MAT.index('soil_wet')]

def require(ok, reason):
    if not ok: raise ValueError(reason)

def cdt(xy, keep, segments):
    xy, keep, edges=(np.ascontiguousarray(v,dtype=t) for v,t in ((xy,'f8'),(keep,'u1'),(segments,'i4')))
    require(xy.shape==(len(keep),2) and edges.shape==(len(edges),2) and np.isfinite(xy).all(), 'CDT shape')
    require(edges.min(initial=0)>=0 and edges.max(initial=0)<len(keep) and keep[edges].all(), 'unbound constraints')
    faces=np.empty((2*int(keep.sum()),3),'i4')
    fn=ct.CDLL(str(HERE/'cdt.so')).triangulate
    n=fn(len(keep),ct.c_void_p(xy.ctypes.data),ct.c_void_p(keep.ctypes.data),len(edges),ct.c_void_p(edges.ctypes.data),ct.c_void_p(faces.ctypes.data))
    require(n>0,('CDT, validity or segment restoration failure',n))
    return faces[:n]

def specks(m):
    # 4-connectivity: diagonal corner contacts do not provide a common edge.
    small=np.zeros(m.shape,'i4'); offset=0
    for cls in DRY:
        idx,n=nd.label(m==cls)
        size=np.bincount(idx.ravel(),minlength=n+1)
        code=np.zeros(n+1,'i4'); tiny=np.flatnonzero((size>0)&(size<8)&(np.arange(n+1)>0))
        code[tiny]=offset+np.arange(1,len(tiny)+1);offset+=len(tiny)
        small+=code[idx]
    return small,offset

def despeckle(m,lock):
    ids,n=specks(m); out=m.copy(); absorbed=0
    # Vote by shared edge length. Only grow stable dry components. Neither
    # a shoreline, a dry island, a protected contact nor paving plastic can disappear.
    while True:
        count=int(ids.max()); veto=np.zeros(count+1,bool);veto[ids[lock]]=True;veto[0]=True
        votes=np.zeros((count+1,len(MAT)),np.int32)
        stable=(ids==0)&np.isin(out,DRY)
        for axis in (0,1):
            a,b,c=(v.swapaxes(axis,0) for v in (ids,out,stable))
            for side,peer in ((slice(1,None),slice(None,-1)),(slice(None,-1),slice(1,None))):
                mask=(a[side]>0)&c[peer]
                np.add.at(votes,(a[side][mask],b[peer][mask]),1)
        take=(votes.max(1)>0)&~veto
        if not take.any():break
        cls=votes.argmax(1); patch=take[ids];out[patch]=cls[ids[patch]]
        absorbed+=int(take.sum());ids[patch]=0
    left,nleft=specks(out)
    require(np.array_equal(out==WATER,m==WATER) and np.array_equal(out[lock],m[lock]),'semantic protection')
    return out,dict(before=n,after=nleft,components_changed=absorbed,cells_changed=int((out!=m).sum()),
                    left_touching_protection=len(np.unique(left[lock&(left>0)])),threshold_exclusive_m2=2.)

def edges(m):
    stride=m.shape[1]+1
    y,x=np.nonzero(m[:,1:]!=m[:,:-1]); a=y*stride+x+1
    y,x=np.nonzero(m[1:]!=m[:-1]); b=(y+1)*stride+x
    return np.vstack([np.c_[a,a+stride],np.c_[b,b+1]]).astype('i4')

def distinct(seg,n):
    k=np.unique(seg.min(1).astype('i8')*n+seg.max(1))
    return np.c_[k//n,k%n].astype('i4')

def chain(e,w):
    ids,inv=np.unique(e,return_inverse=True);u,v=inv.reshape(-1,2).T
    a,b=np.r_[u,v],np.r_[v,u];degree=np.bincount(a,minlength=len(ids))
    two=np.flatnonzero(degree==2); start=np.cumsum(degree)[two]-2
    pairs=b[np.argsort(a,kind='stable')[start[:,None]+[0,1]]]
    xy=np.column_stack((ids%w,ids//w)).astype(float)*CELL
    return ids,xy,two,pairs

def turns(e,shift,w):
    ids,p,i,pairs=chain(e,w);new=p+shift[ids]; out=dict(segments=len(e),chain_corners=len(i),
        moved_vertices=int(np.sum(np.any(abs(new-p)>1.e-6,axis=1))))
    for suffix,q in (('before',p),('after',new)):
        u,v=(q[pairs]-q[i,None,:]).transpose(1,0,2)
        angle=np.arctan2(np.abs(u[:,0]*v[:,1]-u[:,1]*v[:,0]),-(u*v).sum(1))
        out['turn_'+suffix+'_rad']=float(angle.sum());out['corners_ge75_'+suffix]=int((angle>=np.deg2rad(75)).sum())
        out['turning_proxy_'+suffix+'_m']=float(np.linalg.norm(u+v,axis=1).sum())
    return out

def cross(a,b):return a[...,0]*b[...,1]-a[...,1]*b[...,0]

def touching(c):
    h,w=c.shape; v=np.zeros((h+1,w+1),bool)
    for y,x in ((0,0),(1,0),(0,1),(1,1)):v[y:y+h,x:x+w]|=c
    return v

def fair(m,cliff,lock,gradient=None,offset=None):
    # Smooth one shared graph, not independently fitted class polygons. High priority
    # paths own a junction first. A riser always follows the same path on both sides.
    w=lock.shape[1]; n=lock.size; hold=lock.copy();hold[[0,-1],:]=True;hold[:,[0,-1]]=True
    kinds={'shoreline':edges(m==WATER),'steps':cliff,'road':edges(m==ROADS),
           'green':edges(np.isin(m,GREEN)),'materials':edges(m)}
    shift=np.zeros((n,2));
    for key in ('shoreline','steps','road','green','materials'):
        e=kinds[key];ids,p,i,links=chain(e,w)
        ok=~hold.ravel()[ids[i]];i=i[ok];links=links[ok];q=p+shift[ids]
        for _ in range(7):
            target=q[links].mean(1)
            d=.5*(q[i]+target)-p[i]
            q[i]=p[i]+d*(.204/np.maximum(.204,np.linalg.norm(d,axis=1)))[:,None]
        shift[ids[i]]=q[i]-p[i];hold.ravel()[ids]=True
    if gradient is not None:
        # An XY change on a slope must travel along its tangent, not displace the
        # surface vertically. Limit displacement and reserve room for smoothing.
        lift=(shift*gradient).sum(1)
        gain=.0245/np.maximum(.0245,np.abs(lift)+abs(offset.ravel()))
        shift*=gain[:,None]
    # Positive local Jacobians plus a fixed rectangular boundary give a global
    # piecewise-linear homeomorphism. Keep centre samples inside their own cells.
    moved=np.any(shift!=0,axis=1).reshape(lock.shape)
    yy,xx=np.nonzero(moved[:-1,:-1]|moved[:-1,1:]|moved[1:,1:]|moved[1:,:-1]); c=yy*w+xx
    for _ in range(24):
        sw=shift[c];se=shift[c+1]+[CELL,0];ne=shift[c+w+1]+CELL;nw=shift[c+w]+[0,CELL]
        bad=(cross(se-sw,ne-sw)<.042)|(cross(ne-sw,nw-sw)<.042)
        for u,v in ((sw,se),(se,ne),(ne,nw),(nw,sw)):bad|=cross(v-u,CELL/2-u)<.007
        if not bad.any():break
        # Backtrack locally, not a blanket reduction of every shore adjustment.
        mask=np.zeros(n,bool)
        for d in (0,1,w,w+1):mask[c[bad]+d]=True
        shift[mask]*=.94
    require(not bad.any(),'lattice inversion')
    require(not shift[lock.ravel()].any(),'locked XY')
    return shift,{k:turns(e,shift,w) for k,e in kinds.items()}

def diffuse(z,lock):
    # Symmetric fluxes preserve a sloping plane. Decay across abrupt one-sided
    # changes; explicit discontinuities and all wet heights are locked by caller.
    a=z.astype(float).copy(); view=np.s_[1:-1,1:-1];mid=z[view].astype(float)
    stencil=((np.s_[1:-1,:-2],np.s_[1:-1,2:]), (np.s_[:-2,1:-1],np.s_[2:,1:-1]))
    coefs=[]
    for l,r in stencil:
        step=np.maximum(abs(z[l]-mid),abs(z[r]-mid))
        kink=abs(z[l]+z[r]-2*mid)
        w=.185/(1+(step/.16)**4+(kink/.19)**4)
        w[lock[view]|lock[l]|lock[r]]=0.
        coefs.append(w)
    for _ in range(4):
        dz=np.zeros_like(mid)
        for (l,r),w in zip(stencil,coefs):dz+=w*(a[l]+a[r]-2*a[view])
        a[view]=np.clip(a[view]+dz,mid-.0246,mid+.0246)
    a[abs(a-z)<.00035]=z[abs(a-z)<.00035]
    return a

def ptr(a):return ct.c_void_p(a.ctypes.data)

def envelope(xy,z0,z1,code,f):
    h,w=code.shape;p=np.ascontiguousarray(np.c_[xy,z0.ravel(),z1.ravel()],'f8')
    require(p.shape==((h+1)*(w+1),4) and f.shape==(len(f),3),'bad overlay shape')
    f=np.ascontiguousarray(f,'i4');code=np.ascontiguousarray(code,'i8');bad=np.zeros((h,w),'u1');peak=ct.c_double(0.)
    require(f.max()<len(p) and f.min()>=0 and np.max(abs(z1-z0))<=.025,'bad overlay inputs')
    owner=np.empty(len(f),'i4');fn=ct.CDLL(str(HERE/'measure.so')).error
    ret=fn(h,w,ptr(p),ptr(code),len(f),ptr(f),ptr(owner),ptr(bad),ct.c_double(.025),ct.byref(peak))
    require(ret==0,('bad template location',ret))
    return owner,bad.astype(bool),peak.value

# Reuse the frozen checker unmodified. In particular, validation runs after the
# actual float32 cast used in RT, including oriented incidences, area and perimeter.
sys.path.insert(0,str(HERE.parents[1]/'terrain'))
from regularize import check_edges

def incident(v):return v[:-1,:-1]|v[:-1,1:]|v[1:,:-1]|v[1:,1:]

def adaptive(xy,z,smoothed,land,ev,groups,fixed):
    h,w=land.shape
    base=(groups.astype('i8')*8+ev)*32+land
    require(np.min(base)>=0,'invalid group')
    # Start coarse. The second difference is zero on affine slopes; it scales
    # with curvature, not with altitude. These are proposals, not error gates.
    d=np.zeros_like(z)
    d[1:-1]=abs(np.diff(smoothed,n=2,axis=0));d[:,1:-1]=np.maximum(d[:,1:-1],abs(np.diff(smoothed,n=2,axis=1)))
    seed=d>.038
    for stride,threshold in ((2,.0035),(4,.0006),(12,-1)):
        sl=np.s_[::stride,::stride];seed[sl]|=nd.maximum_filter(d,size=stride+1)[sl]>threshold
    seed[[0,-1],:]=True;seed[:,[0,-1]]=True
    rim=np.arange(seed.size,dtype='i4').reshape(seed.shape)
    ring=np.r_[rim[0,:],rim[1:,-1],rim[-1,-2::-1],rim[-2:0:-1,0]]; outer=np.c_[ring,np.roll(ring,-1)]
    steps=[]
    for it in range(12):
        code=np.where(fixed,-1,base)
        seg=np.vstack((edges(code),outer))
        keep=(seed&touching(~fixed)).ravel();keep[seg]=True
        mesh=cdt(xy,keep,seg)
        own,bad,res=envelope(xy,z,smoothed,code,mesh)
        valid=code.ravel()[own//2]>=0
        steps.append(dict(active_nodes=int(keep.sum()),constraints=len(seg),max_error_m=res,
                      violating_cells=int(bad.sum()),locked_cells=int(fixed.sum()),cdt_faces=int(valid.sum())))
        if not bad.any():break
        require(np.any(bad&~fixed), 'failed to restore over-budget triangles')
        # Insert all original edges in violating cells. Retain the previous pins to
        # prevent non-local churn. Expand by one cell on persistent conflicts.
        if it>=2:bad=nd.binary_dilation(bad,iterations=min(it-1,3))
        fixed|=bad;seed|=keep.reshape(seed.shape)
    require(not bad.any() and res<=.025,('unbounded vertical change',steps))
    return mesh[valid],own[valid],steps,seg

def crease_guard(corners,m,already):
    # Avoid swapping the original diagonals at a resolved crest. A sparse
    # retriangulation of its flanks can deepen an existing fold within Z budget.
    mid=(corners[...,0].astype(float)+corners[...,2])*.5
    bend=np.maximum(abs(np.diff(mid,n=2,axis=0)[:,1:-1]),abs(np.diff(mid,n=2,axis=1)[1:-1]))
    ridge=np.pad(bend>.08,1)&(m!=WATER)
    return nd.binary_dilation(ridge,structure=np.ones((3,3),bool))&~already

def fold_limit(v,trial,f,flat,m):
    # Retain sharp features but never create or lengthen a >=30 degree
    # dry/dry fold by XY fairing. Riser top/bottom must share attenuation.
    h,w=m.shape;factor=np.ones((h+1)*(w+1));dry=np.ascontiguousarray(m!=WATER,'u1')
    src=v.astype('f4').astype(float);tri=np.ascontiguousarray(f,'i4');ids=np.ascontiguousarray(flat,'i4')
    fn=ct.CDLL(str(HERE/'measure.so')).sharp;d=trial-v;history=[]
    for it in range(18):
        mask=np.zeros(len(factor),'u1');steep=np.zeros(m.shape,'u1')
        moved=v+d*factor[flat,None];moved[:,:2]=moved[:,:2].astype('f4')
        xyz=moved.astype('f4').astype(float)
        k=fn(h,w,ptr(tri),ptr(src),ptr(xyz),ptr(ids),ptr(dry),ptr(steep),ptr(mask))
        history.append(k)
        if not k:return moved,nd.binary_dilation(steep,iterations=1),history
        factor[mask!=0]*=.5 if it<5 else 0.
    raise ValueError(('persistent dry hinge violation',history))

def surface(data,m,groups,ev,bounds,protect):
    v=data['v']; f=data['f'];h,w=m.shape;n=2*m.size;s=(h+1,w+1)
    require(np.isfinite(v).all() and np.array_equal(bounds[:2]+np.array([w,h])*CELL,bounds[2:]),'extent')
    ij=np.rint((v[:,:2]-bounds[:2])/CELL).astype('i4')
    require(np.array_equal(ij*CELL+bounds[:2],v[:,:2]),'source must be a welded half-metre lattice')
    flat=np.ravel_multi_index(ij[:,::-1].T,s).astype('i4'); mult=np.bincount(flat,minlength=np.prod(s)).reshape(s)
    require(np.all(mult>=1),'missing source node')
    lut=np.empty(s,'i4');lut.ravel()[flat]=np.arange(len(v),dtype='i4')
    for field,attr in (('mat',m),('groups',groups),('evidence',ev)):
        for j in (0,1):require(np.array_equal(data[field][j:n:2],attr.ravel()),'attribute mismatch '+field)
    for i in range(0,m.size,150000):
        c=np.arange(i,min(m.size,i+150000)); base=c+c//w
        a=flat[f[2*i:2*(i+len(c))]].reshape(-1,6)
        require(np.array_equal(a,base[:,None]+[0,1,w+2,0,w+2,w+1]),'source cell order')
    walls=f[n:];wf=flat[walls]; lo=wf.min(1);hi=wf.max(1)
    require(np.isin(hi-lo,[1,w+1]).all() and ((wf==lo[:,None])|(wf==hi[:,None])).all(),'not a vertical grade face')
    cliff=distinct(np.c_[lo,hi],lut.size)
    wallnodes=np.zeros(s,bool);wallnodes.ravel()[wf]=True
    guard=touching(protect);split=wallnodes|(mult>1)
    land,speck=despeckle(m,protect)
    z=v[lut,2];cold=guard|split|touching(m==WATER)
    filt=diffuse(z,cold);grad=np.zeros((z.size,2),float)
    for k in (0,1):
        # One-sided estimates avoid borrowing height from the opposite sheet.
        right=np.roll(filt,-1,axis=k);left=np.roll(filt,1,axis=k)
        fwd=~np.roll(split,-1,axis=k);back=~np.roll(split,1,axis=k)
        slope=((right-filt)*fwd+(filt-left)*back)/(.5*np.maximum(1,fwd.astype(int)+back))
        slope[cold]=0;grad[:,1-k]=slope.ravel()
    shift,curves=fair(land,cliff,guard,grad,filt-z)
    moved=v.copy();moved[:,:2]+=shift[flat]
    # Round the XY once. Every upper and lower endpoint uses the same bits.
    moved[:,:2]=moved[:,:2].astype('f4')
    shift=moved[lut.ravel(),:2]-v[lut.ravel(),:2]
    lift=(shift*grad).sum(1).reshape(s)
    filt=z+np.clip(filt-z+lift,-.0246,.0246)
    moved[:,2]+=(filt-z).ravel()[flat]
    moved,steep,folds=fold_limit(v,moved,f,flat,land)
    # Revisit curvature on the true coupled contact-free breakline network.
    # A failed move is not a reason to revert every vertex of the adjacent faces.
    pairs=np.full((lut.size,5,2),-1,dtype='i4');selected=np.zeros(lut.size,bool)
    for k,seg in enumerate([edges(land==WATER),cliff,edges(land==ROADS),edges(np.isin(land,GREEN)),edges(land)]):
        ii,_,middle,lks=chain(seg,w+1);pairs[ii[middle],k,:]=ii[lks]
        if k<=1:selected[ii[middle]]=True
    ids=np.flatnonzero(selected&~guard.ravel()).astype('i4');src=np.ascontiguousarray(v.astype('f4').astype(float));after=np.ascontiguousarray(moved.astype('f4').astype(float));tris=np.ascontiguousarray(f,'i4');dry=np.ascontiguousarray(land!=WATER,'u1')
    zc=ct.CDLL(str(HERE/'curve.so')).curve(h,w,ptr(tris),ptr(src),ptr(after),ptr(flat),ptr(dry),ptr(ids),len(ids),ptr(pairs),ptr(grad));print('tangent',len(ids),zc,flush=True)
    # Freeze completed wet shore and vertical riser coordinates before dry refinement.
    ends=np.zeros(lut.size,bool);ends[cliff.ravel()]=True;ends[edges(land==WATER).ravel()]=True
    selected2=np.any(pairs[:,2:,0]>=0,axis=1)&~guard.ravel()&~ends
    ids2=np.flatnonzero(selected2).astype('i4')
    zc2=ct.CDLL(str(HERE/'curve.so')).curve(h,w,ptr(tris),ptr(src),ptr(after),ptr(flat),ptr(dry),ptr(ids2),len(ids2),ptr(pairs),ptr(grad));print('dry',len(ids2),zc2,flush=True)
    mask=np.zeros(lut.size,'u1');steep2=np.zeros(land.shape,'u1')
    require(ct.CDLL(str(HERE/'measure.so')).sharp(h,w,ptr(tris),ptr(src),ptr(after),ptr(flat),ptr(dry),ptr(steep2),ptr(mask))==0,'unresolved dry hinge')
    moved[:,:2]=after[:,:2];steep|=nd.binary_dilation(steep2,iterations=1)
    shift=moved[lut.ravel(),:2]-v[lut.ravel(),:2];filt=moved[lut,2]
    for k,seg in [('shoreline',edges(land==WATER)),('steps',cliff),('road',edges(land==ROADS)),
                  ('green',edges(np.isin(land,GREEN))),('materials',edges(land))]:curves[k]=turns(seg,shift,w+1)
    actual_change=np.any(moved!=v,axis=1)
    require(not actual_change[guard.ravel()[flat]].any(),'footprint vertex moved')
    require(np.array_equal(moved[walls,2],v[walls,2]),'riser height changed')
    # Keep the true 3-D vertex indices of each disconnected height sheet. A CDT
    # only sees one XY per node, so fill split cells from their original 3-D faces.
    fixed=protect|incident(split)|steep
    creases=crease_guard(v[f[:n:2],2].reshape(h,w,3),m,fixed)
    fixed|=creases
    gridfaces,parents,steps,seg=adaptive(moved[lut.ravel(),:2],z,filt.astype('f4').astype(float),land,ev,groups,fixed)
    unchanged=np.flatnonzero(np.repeat(fixed.ravel(),2)).astype('i4')
    top=np.vstack([f[unchanged],lut.ravel()[gridfaces]])
    src=np.r_[unchanged,parents].astype('i4'); ref=src//2
    changed=actual_change[top].any(1)|(land.ravel()[ref]!=m.ravel()[ref])
    from_cdt=top[len(unchanged):];original=f[parents]
    same=(original.min(1)==from_cdt.min(1))&(original.max(1)==from_cdt.max(1))&(original.sum(1)==from_cdt.sum(1))
    changed[len(unchanged):]|=~same
    # All untouched contact cells stay exact, including labels and original diagonal.
    protected=protect.ravel()[ref]
    require(protected.sum()==2*protect.sum() and not changed[protected].any(),'lost exact contact')
    allf=np.vstack((top,walls));used=np.zeros(len(v),bool);used[allf]=True
    compact=np.cumsum(used,dtype='i4')-1; facets=compact[allf]
    attrs={k:np.r_[data[k][src],data[k][n:]] for k in ('groups','evidence','mat')}
    attrs['mat'][:len(top)]=land.ravel()[ref]
    altered_wall=actual_change[walls].any(1)
    downgraded=np.r_[changed,altered_wall]&(attrs['evidence']==0);attrs['evidence'][downgraded]=1
    xyz=moved[used]
    require(np.array_equal(xyz[facets[-len(walls):]],moved[walls]) if len(walls) else True,'riser map')
    check=check_edges(xyz.astype('f4'),facets,bounds)
    dry=data['groups'][n:]==10
    report=dict(**check,faces_before=len(f),faces_after=len(facets),vertices_before=len(v),vertices_after=len(xyz),
          hinge_limit_history=folds,steep_cells=int(steep.sum()),crest_diagonal_cells=int(creases.sum()),protected_cells=int(protect.sum()),protected_top_faces_exact=int(protected.sum()),
          max_z_smoothing_m=float(np.max(abs(filt-z))),vertical_smooth_vertices=int(np.sum(z!=filt)),
          max_xy_shift_m=float(np.linalg.norm(shift,axis=1).max()),height_only_delta_bound_m=max(steps[-1]['max_error_m'],float(abs(filt-z).max())),
          stray_material_components=speck['components_changed'],material_changed_cells=speck['cells_changed'],specks=speck,
          observed_faces_relabelled_inferred=int(downgraded.sum()),source_labels=list(EV),
          dry_riser_faces_exact=int((dry&~altered_wall).sum()),dry_riser_faces_z_exact=int(dry.sum()),
          risers=dict(all_faces=len(walls),moved_xy=int(altered_wall.sum()),bank_faces=int((data['groups'][n:]==11).sum()),
          lost=0,height_changes=0),cdt=steps,top_faces=len(top),**curves)
    return dict(v=xyz,f=facets,**attrs),report,dict(before=m,after=land,bounds=bounds,delta=shift.reshape(*s,2),
           parent_triangle=np.r_[src,np.arange(n,len(f),dtype='i4')],locked=protect,kept_cells=fixed,
           constraints=seg,cliff=cliff,old_vertex_id=np.flatnonzero(used).astype('i4'))

from regularize import protected_cells, sha
P=Path(os.environ['P']); PRIOR=HERE.parents[1]/'terrain'/'out_v2'
FROZEN=P/'revision2/takeover_r5/release/extracted'

def load(p):return json.loads(p.read_text())

def inputs(site):
    require(site in os.environ['SITES'].split(),'not a registered development site')
    manifest=FROZEN/site/'stage2/rt/manifest.json'; md=load(manifest)
    expected=md['entities']['Terrain']['source_hash']
    require(md['site']==site and md['source_labels']==list(EV) and md['material_names']==MAT,'metadata')
    for root in (P/'terrain/final4h',P/'revision2/terrain'):
        raw=root/'out'/site/'Terrain.npz';sample=root/'sample'/(site+'.npz')
        if raw.is_file() and sha(raw)==expected:
            require(load(raw.with_name('ready.json'))['sha256']==expected,'receipt mismatch')
            return raw,sample,manifest,md
    raise ValueError(('missing frozen terrain',site))

def support_locks(groups,bounds,md,rollback):
    # Only the suspended crown is a non-contact object. Retain the full legacy
    # XY+1 m lock on all other entities. Replace aerial footprint proxy by direct
    # triangle clearance, with automatic full footprint reinstatement on failure.
    physical={k:v for k,v in md['entities'].items() if v['kind']!='canopy' or k in rollback}
    return tuple(protected_cells(groups,bounds[:2],entities) for entities in (md['entities'],physical))

def prepare(site):
    raw,sample,manifest,md=inputs(site);source=md['entities']['Terrain']['source_hash']
    data=read(raw,True)
    with np.load(raw,allow_pickle=False) as a:header=json.loads(str(a['header']))
    with np.load(sample,allow_pickle=False) as a:
        require(str(a['terrain_sha'])==source and a['step']==CELL and header['site']==site,'grid binding')
        m,groups,ev,bounds=a['m'],a['g'],a['e'],a['bounds']
        require(np.array_equal(a['materials'],MAT) and np.array_equal(a['evidence'],EV),'sample encoding')
        require(np.array_equal(a['corners'][...,:3].reshape(-1,3),data['v'][data['f'][:2*m.size:2],2].astype('f4')),'corner binding')
    from geometry import canopies,Sheet,reject_folds
    frozen,lock=support_locks(groups,bounds,md,[])
    targets=P/'work/lines'/site/'targets.json'
    require(sha(targets)==load(targets.parent/'rays.json')['targets'],'ray target hash')
    coords=np.asarray(load(targets)['xyz']).reshape(-1,3)[:,:2]
    x,y=np.floor((coords-bounds[:2])/CELL).astype('i4').T
    for dx,dy in ((0,0),(0,-1),(-1,0),(-1,-1)):
        lock[(y+dy).clip(0,len(lock)-1),(x+dx).clip(0,lock.shape[1]-1)]=True
    dam_file=P/'terrain/qa/cross/dam.json';dam=load(dam_file)
    if dam['site']==site:
        require(sha(Path(dam['source']))==dam['source_sha'],'dam binding')
        with np.load(dam_file.with_suffix('.npz')) as z:
            q=np.vstack([z['station'],np.c_[z['knots_x'],z['knots_y']]])
        x,y=np.floor((q-bounds[:2])*2).astype('i4').T
        cap=np.zeros_like(lock);cap[y.clip(0,len(lock)-1),x.clip(0,lock.shape[1]-1)]=True
        lock|=nd.binary_dilation(cap,iterations=2)
    failures=[];folds=[];history=[]
    for iteration in range(6):
        out,r,review=surface(data,m,groups,ev,bounds,lock)
        surface_check=Sheet(out['v'],out['f'])
        table,problem=canopies(site,surface_check,md)
        bad=reject_folds(surface_check,data,review);surface_check.close()
        if not problem and not bad.any():break
        require(not set(problem).intersection(failures),'canopy clearance failed on rollback')
        failures+=problem;history.append({k:table[k] for k in problem})
        _,restored=support_locks(groups,bounds,md,failures);lock|=restored
        folds.extend(np.argwhere(bad).tolist());lock|=nd.binary_dilation(bad,iterations=2)
    else:raise ValueError(('persistent hard folds or canopy clearance',folds,failures))
    r['restored_stencils_yx']=folds;r['canopy_first_failures_m']=history
    r['canopy']=dict(checked=len(table),clearance_min_m=min(table.values(),default=None),
                     clearance_max_m=max(table.values(),default=None),rollback=failures)
    review['aerial_only']=frozen&~lock
    r.update(site=site,source_sha256=source,sample_sha256=sha(sample),manifest_sha256=sha(manifest),
             input_root=str(raw.relative_to(P)),protected_entities=len(md['entities'])-1,
             initial_guard_cells=int(frozen.sum()),aerial_only_rechecked_cells=int((frozen&~lock).sum()),protected_added=int((lock&~frozen).sum()))
    out['transform']=data['transform']
    meta=header['meta'];meta['frozen_topology']=meta.pop('topology')
    meta['frozen_method']=meta.pop('method','');meta['method']='Five-interface constrained tangent revisit on shared vector graph; feature-guarded height diffusion; adaptive CGAL EPICK CDT with overlay error control'
    meta['stage2_candidate']=dict(source_sha256=source,vertical_budget_m=.025,validation='engineering_candidate')
    meta['topology']={k:r[k] for k in ('internal_open_edges','non_manifold_edges','euler','area_xy_m2')}
    meta['topology'].update(vertices=len(out['v']),faces=len(out['f']),horizontal_faces=r['top_faces'],riser_faces=r['risers']['all_faces'],
                            riser_terrain=r['dry_riser_faces_z_exact'],riser_bank=r['risers']['bank_faces'])
    return out,r,review,header,md