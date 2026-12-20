"""Propose elevated roof platforms independent of the ground classifier. Metric cells and local coordinates."""
from observation import *
import ridge
from scipy.spatial import ConvexHull,QhullError
from dataclasses import dataclass
def measured_floor(a):
    return np.isin(a['src'],[1,3])
def dilation(v,k):return nd.binary_dilation(v,disk(k))
def close_holes(s,dist):
    return nd.binary_closing(s,disk(dist),border_value=0)|s
def quant(x,p):return float(np.percentile(x,p))
def localfit(mask,ring,z,spacing=.5):
    """Spatially balanced, robust estimate from exterior samples. Every fourth cell bin is checked separately."""
    y,x=np.where(ring)
    if len(x)<180:return
    Y,X=np.where(mask);yc,xc=np.mean(Y),np.mean(X)
    # Uniform grid thinning prevents dense surfaces from dominating optimisation.
    keys=np.stack((x//3,y//3),axis=1)
    _,idx=np.unique(keys,axis=0,return_index=True)
    y,x=y[idx],x[idx]
    if len(x)<52:return
    A=np.stack((spacing*(x-xc),spacing*(y-yc),np.ones(len(x))),axis=1)
    test=(x//3+y//3*7)%4==1;fit=~test
    if min(test.sum(),fit.sum())<12:return
    b=z[y,x].astype(float)
    # Robust hypotheses with bounded slope. No known camera coordinates.
    rng=np.random.default_rng(7315);m=np.flatnonzero(fit);subset=rng.choice(m,size=(104,3),replace=True)
    good=np.abs(np.linalg.det(A[subset]))>12
    if not good.any():return
    ids=subset[good]
    pars=np.linalg.solve(A[ids],b[ids,None]).reshape(-1,3)
    pars=pars[np.linalg.norm(pars[:,:2],axis=1)<.20]
    if not len(pars):return
    resid=np.abs(A[m]@pars.T-b[m,None])
    robust=np.mean(np.minimum(resid,.52),axis=0)
    theta=pars[np.argmin(robust)]
    for _ in range(4):
        ok=fit&(abs(A@theta-b)<.60)
        if ok.sum()<max(30,.5*fit.sum()):return
        theta=np.linalg.lstsq(A[ok],b[ok],rcond=None)[0]
    if np.linalg.norm(theta[:2])>.20:return
    e=abs(A@theta-b);v=e[test]
    angle=(np.arctan2(A[ok,1],A[ok,0])+np.pi)%(2*np.pi)
    hits=len(np.unique((angle*12/(2*np.pi)).astype(int)))
    angle.sort();gap=np.diff(np.r_[angle,angle[0]+2*np.pi]).max()
    if hits<5 or gap>np.pi*1.05 or np.median(v)>.38 or np.mean(v<.60)<.60:return
    param=np.r_[theta[:2],theta[2]-(xc+.5)*spacing*theta[0]-(yc+.5)*spacing*theta[1]]
    return param,dict(bins=len(x),fit=int(ok.sum()),test=int(test.sum()),sectors=hits,largest_gap_deg=float(np.degrees(gap)),deviation=stats(v),accepted_fraction=np.mean(v<.60))
def profile(arr,t,spacing=.5):
    y,x=np.ogrid[:arr.shape[0],:arr.shape[1]]
    return (x+.5)*(t[0]*spacing)+(y+.5)*(t[1]*spacing)+t[2]
def rigid(z,g):
    """Check broad local support. Level and inclined planes have small second differences."""
    count=np.zeros_like(z,'u1')
    for ax in [0,1]:
        s=np.s_[1:-1,:] if ax==0 else np.s_[:,1:-1]
        v=np.diff(z,n=2,axis=ax)
        b=nd.minimum_filter1d(g.astype('u1'),3,axis=ax)
        count[s]+=b[s]&(abs(v)<.32)
    return count>0
def walls(xyz,origin,geo,theta):
    """Count vertical bands at or beside an elevated boundary, never use 2D category as wall geometry."""
    h,w=geo.shape;near=dilation(geo,4)&~nd.binary_erosion(geo,disk(4))
    y,x=np.where(near)
    flags=np.zeros(geo.size,dtype=np.uint16)
    for offset in range(0,len(xyz),400000):
        block=xyz[offset:offset+400000]
        ix=np.floor((block[:,0]-origin[0])*2).astype(np.int32)
        iy=np.floor((block[:,1]-origin[1])*2).astype(np.int32)
        ok=(ix>=0)&(iy>=0)&(ix<w)&(iy<h)
        ids=iy[ok]*w+ix[ok]
        close=near.ravel()[ids]
        if not close.any():continue
        z=block[ok][close]
        height=z[:,2]-(z[:,0]-origin[0])*theta[0]-(z[:,1]-origin[1])*theta[1]-theta[2]
        take=(height>.80)&(height<10.40)
        bits=np.floor((height[take]-.80)/.60).astype(np.int32)
        np.bitwise_or.at(flags,ids[close][take],(1<<bits).astype(np.uint16))
    # Permit a wall to straddle grid boundaries.
    flags=flags.reshape(geo.shape)
    box=np.zeros_like(flags)
    for j in range(16):
        box|=(nd.maximum_filter((flags>>j)&1,3)<<j)
    count=np.zeros_like(flags)
    for j in range(16):count+=(box>>j)&1
    evidence=near&(count>=4)&((box&7)>0)&((box&~np.uint16(15))>0)
    by,bx=np.where(evidence)
    unique=len(np.unique((by//4)*(w//4+1)+bx//4))
    return evidence,int(unique)
def components(label,minimum):
    counts=np.bincount(label.ravel())
    return [int(i)for i in np.argsort(-counts,kind='stable') if i and counts[i]>=minimum]
def plan(d,p,a,xy,origin):
    z=p['z'];m=np.maximum(d['vote'],d['aux']/255.)
    allowed=(a['w']==0)&~a['ambig'];surface=p['good']&np.isfinite(z)&allowed
    stable=rigid(z,surface);strong=(d['agree']>=2)&(d['num']>=3)
    possible=surface&(m[:,:,2]<.48)
    observed=measured_floor(a)
    heights=ridge.sheets(z,possible,.72)
    candidates=[];seed=np.zeros_like(surface)
    for i in components(heights,1000):
        mask=heights==i
        r=float(np.max(nd.distance_transform_edt(mask))*.5)
        detail=dict(id=i,n=int(mask.sum()),thickness=r,z=stats(z[mask]),sem=np.mean(m[:,:,0][mask]>.25),
                    measured=np.mean(strong[mask]),rigid=np.mean(stable[mask]),relative=quant((z-p['grade'])[mask],60))
        # Either visibly elevated versus the initial trend, or a clear drop along much of its boundary.
        valid=r>=4 and detail['sem']>=.56 and detail['measured']>=.55 and detail['rigid']>=.57
        if valid and detail['relative']<2.65:
            edge=dilation(mask,3)&~mask&surface
            valid=edge.sum()>100 and (z[edge]<quant(z[mask],20)-2.65).mean()>.18
        detail['seed']=bool(valid);candidates.append(detail)
        if valid:seed|=mask
    outcomes=[];taken=np.zeros_like(surface)
    if not seed.any():return [],dict(candidates=candidates,regions=[])
    # Nearby roof sections are allowed to share the lower reference where the interior is occluded.
    groups,_=nd.label(dilation(seed,5))
    for i in components(groups,1):
        active=seed&(groups==i)
        if not active.any():continue
        dist=nd.distance_transform_edt(~active)*.5
        low=quant(z[active],20)-2.5
        ring=(dist>=1.6)&(dist<=16)&surface&observed&~seed&(z<low)&strong&stable&(m[:,:,2]<.4)&(m[:,:,6]<.35)
        obj=dict(id=i,cells=int(active.sum()),ring=int(ring.sum()),accepted=False)
        outcomes.append(obj)
        fit=localfit(active,ring,z)
        if fit is None:obj.update(reason='incomplete reference');continue
        theta,ref=fit;obj.update(plane=theta,exterior=ref)
        base=profile(z,theta);h=z-base
        raised=possible&(h>=2.8)&(h<115)
        roof=raised&active
        if roof.sum()<active.sum()*.84:obj.update(reason='insufficient relief');continue
        roof=nd.binary_propagation(roof,mask=raised&(dist<=3.5))
        # Additional support at the rim may include parapets and small equipment. Do not span low open areas.
        lowfloor=surface&(abs(h)<1.10)
        roof=keep(roof,60)
        if not roof.any():obj.update(reason='small core');continue
        geom=close_holes(roof,3)&~lowfloor&allowed
        rim=geom&~nd.binary_erosion(geom,disk(2))
        transition=(nd.distance_transform_edt(~lowfloor)<=5)&rim
        wall,bands=walls(xy,origin,geom,theta)
        edge=nd.binary_dilation(wall,disk(3))&rim
        obj.update(height=stats(h[roof]),drop_cells=int(transition.sum()),wall_bins=bands,
                   wall_share=edge.sum()/max(1,rim.sum()),raised_cells=int(roof.sum()),
                   contaminated=int((roof&observed).sum()),sz=int(rim.sum()))
        if bands<9 or edge.sum()<max(24,.03*rim.sum()) or transition.sum()<max(28,.04*rim.sum()):
            obj.update(reason='vertical rim not observed');continue
        if (taken&geom).any():obj.update(reason='ambiguous group');continue
        obj.update(accepted=True);taken|=geom
        yield_record=(dict(roof=roof,seed=active,area=geom,rim=rim,wall=wall,ring=ring,low=lowfloor),theta)
        obj['_geometry']=yield_record
    found=[(rec.pop('_geometry'),rec['id']) for rec in outcomes if rec['accepted']]
    return found,dict(candidates=candidates,regions=outcomes)
def inspect(root):
    out=root/'assembly'
    d,p,a=[arrays(out/(n+'.npz'))for n in ['grid','plane','land']]
    points=np.load(root/'geometry/points.npy',mmap_mode='r')
    origin=np.array(load(root/'geometry/extent.json')['bounds'])[[0,2]]
    return plan(d,p,a,points,origin)
if __name__=='__main__':
    root=path_for(*sys.argv[1:3]);groups,control=inspect(root)
    for v in control['candidates']:print(v['n'],round(v['thickness'],2),*(round(v[k],2)for k in ['sem','measured','rigid','relative']),v['seed'])
    for v in control['regions']:print(json.dumps(v,default=conv))
