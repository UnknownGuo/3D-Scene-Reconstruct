"""Single-sheet terrain complex with shared, oriented breakline side walls."""
from solve import *
VERSION=os.environ.get('TERRAIN_VERSION','terrain-v3')
OUTPUT_ROOT=O/os.environ.get('BUILD_FOLDER','release3')
assert OUTPUT_ROOT.parent==O and OUTPUT_ROOT.name not in ('out','sample','qa','candidate','versions')
OUT=OUTPUT_ROOT/'out';QA=OUTPUT_ROOT/'qa'
for folder in (OUT,QA):folder.mkdir(exist_ok=True,parents=True)
def fan(h):
    x=np.pad(h,1,mode='edge')
    return np.stack([x[:-1,:-1], x[:-1,1:], x[1:,1:], x[1:,:-1]],axis=-1)
def corners(z,w,e,g):
    H,W=z.shape
    lo=np.empty((H+1,W+1),'f');hi=np.empty_like(lo)
    bits=np.zeros(lo.shape+(4,),bool)
    # A sustained steep bank is not a family of vertical cliffs. Require a discrete jump
    # much larger than the approach slopes at an actual pair of neighbouring elevations.
    dx=np.diff(z,axis=1);dy=np.diff(z,axis=0)
    tx=np.pad(abs(dx),((0,0),(1,1)),mode='edge')
    ty=np.pad(abs(dy),((1,1),(0,0)),mode='edge')
    sx=(abs(dx)>.13+1.8*np.minimum(tx[:,2:],tx[:,:-2]))&(abs(dx)>.085+.85*np.maximum(tx[:,2:],tx[:,:-2]))
    sy=(abs(dy)>.13+1.8*np.minimum(ty[2:],ty[:-2]))&(abs(dy)>.085+.85*np.maximum(ty[2:],ty[:-2]))
    ramp=np.zeros(lo.shape,bool)
    ramp[:-1,1:W]|=sx;ramp[1:,1:W]|=sx
    ramp[1:H,:-1]|=sy;ramp[1:H,1:]|=sy
    for off in range(0,H+1,192):
        j=slice(off,min(off+192,H+1))
        def window(t):
            x=np.pad(t[max(0,j.start-1):j.stop],((int(j.start==0),int(j.stop==H+1)),(1,1)),mode='edge')
            return np.stack([x[:-1,:-1], x[:-1,1:], x[1:,1:], x[1:,:-1]],axis=-1)
        h=window(z);wet=window(w)>0
        ev=window(e);auto=window(g)==3
        # A corner can have only one level or two connected sectors, never an alternating bow tie.
        avg=np.average(h,axis=-1,weights=np.take(np.array([5.,2.,1.,1.],'f'),ev))
        floor=h.min(-1);top=h.max(-1);delta=top-floor
        higher=h>((floor+top)*.5)[...,None]
        count=higher.sum(-1);alternating=(count==2)&(higher[...,0]==higher[...,2])
        spread=np.where(higher,top[...,None]-h,h-floor[...,None]).max(-1)
        smooth=np.where(ev==2,1,0).sum(-1)==4
        step=(delta>=np.where(smooth,.45,.19))&(spread<delta*.35)&~alternating&~auto.any(-1)
        step&=((count==2)|(delta>.38))&ramp[j]
        mixed=wet.any(-1)&~wet.all(-1)
        saddle=mixed&(wet.sum(-1)==2)&(wet[...,0]==wet[...,2])
        water=np.where(wet,h,-np.inf).max(-1)
        dry=np.sum(h*(~wet),axis=-1)/np.maximum(1,(~wet).sum(-1))
        split=np.where(mixed,~saddle,step)&~wet.all(-1)
        upper=np.where(mixed[...,None],~wet,higher)
        # Adjacent observed land/water surfaces meet vertically, water remains planar including saddle points.
        low=np.where(wet.any(-1),water,np.sum(h*(~upper),axis=-1)/np.maximum(1,(~upper).sum(-1)))
        high=np.where(mixed,np.maximum(water+.015,dry),np.sum(h*upper,axis=-1)/np.maximum(1,upper.sum(-1)))
        # A confirmed clear cell bounds all four corners. At the transition, keep the
        # opposite land surface as its own sector. A saddle has only one shared vertex.
        bound=window(g)==7
        if bound.any():
            q=bound.any(-1)&~wet.any(-1)&~auto.any(-1)
            bottom=np.where(bound,h,np.inf).min(-1)
            bank=np.sum(h*(~bound),axis=-1)/np.maximum(1,(~bound).sum(-1))
            abrupt=(bank>bottom+.12)&(~bound).any(-1)&~((bound.sum(-1)==2)&(bound[...,0]==bound[...,2]))
            split=np.where(q,abrupt,split)
            low=np.where(q,bottom,low);high=np.where(q,bank,high)
            avg=np.where(q,np.minimum(bottom,avg),avg)
            upper=np.where(q[...,None],~bound,upper)
        lo[j]=np.where(split|wet.any(-1),low,avg)
        hi[j]=np.where(split,high,lo[j]);bits[j]=upper&split[...,None]
    assert np.isfinite(lo).all() and np.isfinite(hi).all()
    return lo,hi,bits
def topology(z,w,e,m,g,origin,precomputed=None):
    H,W=z.shape;lo,hi,bits=corners(z,w,e,g) if precomputed is None else precomputed
    split=(hi>lo)
    assert np.all(hi>=lo)
    j,i=np.nonzero(split)
    grid=np.arange(lo.size,dtype='i').reshape(lo.shape)
    alt=grid.copy();alt[j,i]=np.arange(len(i),dtype='i')+lo.size
    v=np.empty((lo.size+len(i),3),float)
    v[:lo.size,0].reshape(lo.shape)[:]=origin[0]+np.arange(W+1)*.5
    v[:lo.size,1].reshape(lo.shape)[:]=origin[1]+np.arange(H+1)[:,None]*.5
    v[:lo.size,2]=lo.ravel()
    v[lo.size:,:2]=v[grid[j,i],:2];v[lo.size:,2]=hi[j,i]
    C=np.empty(z.shape+(4,),dtype='i')
    for k,(r,c) in enumerate([(0,0),(0,1),(1,1),(1,0)]):
        sl=np.s_[r:H+r,c:W+c]
        C[:,:,k]=np.where(bits[sl][...,(k+2)%4],alt[sl],grid[sl])
    assert np.max(C)==len(v)-1
    X=v[C,2].astype('f')
    # Store side walls in consistently opposed order to their respective upward edges.
    sides=[];sig=[];em=[];mt=[]
    def bridge(a,b,c,d,u,t):
        ids=np.nonzero((a!=c)|(b!=d));x,y,p,q=[z0[ids] for z0 in (a,b,c,d)]
        assert np.all((v[x,2]-v[p,2])*(v[y,2]-v[q,2])>=0)
        dry=(w[u][ids]==0)&(w[t][ids]==0)
        ev=np.maximum(1,np.maximum(e[u][ids],e[t][ids])).astype('u1')
        gr=np.where(dry,10,11).astype('i')
        mat=np.where(dry,MAT.index('concrete'),MAT.index('stone')).astype('u1')
        for mask,tri in [(x!=p,np.c_[y,x,p]),(y!=q,np.c_[y,p,q])]:
            sides.append(tri[mask]);sig.append(gr[mask]);em.append(ev[mask]);mt.append(mat[mask])
    a,b=np.s_[:,:-1],np.s_[:,1:];bridge(C[a][...,1],C[a][...,2],C[b][...,0],C[b][...,3],a,b)
    a,b=np.s_[:-1,:],np.s_[1:,:];bridge(C[a][...,2],C[a][...,3],C[b][...,1],C[b][...,0],a,b)
    n=z.size
    f=np.empty((n*2+sum(map(len,sides)),3),'i');f[:n*2:2]=C.reshape(n,4)[:,[0,1,2]];f[1:n*2:2]=C.reshape(n,4)[:,[0,2,3]];f[2*n:]=np.vstack(sides)
    # Changed shape beyond the nominal height band is a reconstruction even at a measured center.
    hmid=.5*(X[...,0]+X[...,2])
    e=e.copy();e[(e==0)&(abs(hmid-z)>.1)]=1
    assert (X[w>0]==z[w>0,None]).all()
    mat=np.concatenate([np.repeat(m.ravel(),2),*mt])
    ev=np.concatenate([np.repeat(e.ravel(),2),*em])
    grp=np.concatenate([np.repeat(g.ravel(),2),*sig])
    return v,f,mat,ev,grp,X,e

def verify(v,f,bounds,ntop):
    # Signed edge incidences, no tolerance welding: every interior edge has one pair of opposite directed uses.
    a=f[:,0];b=f[:,1];c=f[:,2];assert not np.any((a==b)|(b==c)|(a==c))
    n=len(v);keys=np.empty((len(f),3),np.uint64)
    for j,(p,q)in enumerate(((a,b),(b,c),(c,a))):
        keys[:,j]=((np.minimum(p,q).astype(np.uint64)*n+np.maximum(p,q).astype(np.uint64))*2)+(p<q)
    u=keys.ravel();u.sort()
    dup=int(np.count_nonzero(u[1:]==u[:-1]));assert dup==0,dup
    same=((u[1:]>>1)==(u[:-1]>>1))
    bd=(u[~np.r_[same,False]&~np.r_[False,same]]>>1)
    p=v[bd//n];q=v[bd%n]
    x,y,X,Y=bounds
    outer=np.zeros(len(p),bool)
    for axis,val in [(0,x),(0,X),(1,y),(1,Y)]:
        outer|=(np.abs(p[:,axis]-val)<1e-7)&(np.abs(q[:,axis]-val)<1e-7)
    assert outer.all(),(int((~outer).sum()),np.c_[p[~outer],q[~outer]][:4])
    # The surface is connected by construction. Disk Euler characteristic and origin-area agreement are independent checks.
    E=len(u)-np.count_nonzero(same);chi=n-E+len(f)
    assert chi==1,(chi,n,E,len(f))
    assert (np.unique(np.bincount(np.r_[bd//n,bd%n].astype('i'))[np.unique(np.r_[bd//n,bd%n])])==2).all()
    assert abs(np.sum(np.linalg.norm(p[:,:2]-q[:,:2],axis=1))-2*((X-x)+(Y-y)))<1e-6
    assert ntop*.125==(X-x)*(Y-y)
    return dict(vertices=n,faces=len(f),horizontal_faces=ntop,riser_faces=len(f)-ntop,total_edges=E,external_open_edges=len(bd),internal_open_edges=0,duplicate_direction=dup,non_manifold_edges=0,euler=chi,xy_area=ntop*.125)
def build(site):
    import time,resource
    from exchange import put
    t=time.monotonic();a=scene(site);z,wet,ev,m,g,md=estimate(a)
    print(site,'start',z.shape,'estimate',round(time.monotonic()-t,2),flush=True)
    v,f,mat,e,gp,X,e2=topology(z,wet,ev,m,g,a.xy)
    print(site,'topology',v.shape,f.shape,'peak',resource.getrusage(0).ru_maxrss//1024,flush=True)
    checks=verify(v,f,md['bounds'],z.size*2)
    stats=lambda keys,a0:{k:int(vv) for k,vv in zip(keys,np.bincount(a0,minlength=len(keys)))if vv}
    checks.update(materials=stats(MAT,mat),evidence=stats(EV,e),riser_terrain=int((gp==10).sum()),riser_bank=int((gp==11).sum()))
    names={0:'surface',1:'interpolated_or_perimeter',2:'below_structure',3:'vehicle_patch',4:'artificial_paving_candidate',5:'bridge_approach',6:'free_space_shoulder_placeholder',7:'free_space_ceiling_placeholder',10:'grade_step',11:'bank_riser'}
    for q in md['basins']:names[q['group']+100]='water_'+str(q['group'])
    meta=dict(source=a.sources,group_names=names,method=VERSION+' fixed half-metre domain, guarded heights, separated water levels, vertex-shared breakline walls',bounds=md['bounds'],cell_size=.5,observed_definition='stable source measured height under reconstructed local facet, not each interpolated corner',material_confidence='inferred; soil wetness and crop are cover proxies only',bare_soil_height='unknown for green cover',topology=checks)
    # Publish an atomically complete triplet. The product flag is installed only after the sidecar and mesh agree.
    tmp=O/'work'/site;tmp.mkdir(exist_ok=True)
    path=put(O/'work',site,'Terrain','terrain',v,f,np.asarray(MAT)[mat],np.asarray(EV)[e],gp,meta=meta)
    h=sha(path)
    np.savez(tmp/'sample.npz',bounds=md['bounds'],corners=X,step=.5,m=m,e=e2,g=g,materials=MAT,evidence=EV,terrain_sha=h)
    dump(QA/(site+'.json'),dict(**md,checks=checks,sha256=h))
    np.savez_compressed(QA/(site+'.npz'),z=z,group=g,water=wet,evidence=e2,mat=m)
    out=OUT/site;out.mkdir(exist_ok=True)
    # Keep only the exchange file and readiness marker in the public output directory.
    d=OUTPUT_ROOT/'sample';d.mkdir(exist_ok=True)
    r=out/'ready.json'
    if r.exists():r.unlink()
    path.replace(out/'Terrain.npz');(tmp/'sample.npz').replace(d/(site+'.npz'))
    dump(r,dict(site=site,sha256=h,kind='terrain',objects=1,count=1,topology=checks,version=VERSION))
    print(site,'ready',checks,'seconds',round(time.monotonic()-t,2),'peak_MiB',resource.getrusage(0).ru_maxrss//1024,flush=True)
if __name__=='__main__':
    import sys
    for site in sys.argv[1:]:build(site)
