"""Frame-independent 2.5D estimator. All labels are estimates, never material measurements."""
from sources import *
X3=np.ones((3,3),bool)
def nearest(x,valid):
    assert valid.any()
    d,ii=nd.distance_transform_edt(~valid,return_indices=True)
    return x[tuple(ii)],d
def detect(a):
    # A candidate water semantic component can be a brightly coloured paved court.
    # Only relabel a broad area with dense bright cyan/green surface returns and a low robust plane residual.
    blue=(a.hints==6)|np.isfinite(a.level)
    labels,n=nd.label(blue,X3)
    tags=np.zeros(a.shape,bool);report=[]
    count=np.bincount(labels.ravel())
    for i in np.flatnonzero(count[1:]>=96)+1:
        yy,xx=np.where(labels==i)
        rgb=a.rgb[yy,xx].astype('f');r,g,b=rgb.T
        dense=rgb.max(1)>0
        color=dense&(g>105)&(g>r+12)&(b>r+10)
        ok=dense&np.isfinite(a.z[yy,xx])
        if ok.mean()<.72 or color.mean()<.5:continue
        # A narrow strip beside machinery or an isolated roof is insufficient to infer a court.
        if len(yy)*.25<100 or min(np.ptp(xx),np.ptp(yy))*.5<8.:continue
        q=np.column_stack([xx[ok]*.5,yy[ok]*.5,np.ones(ok.sum())]);z=a.z[yy[ok],xx[ok]]
        keep=np.ones(len(z),bool)
        for _ in range(4):
            c=np.linalg.lstsq(q[keep],z[keep],rcond=None)[0]
            res=abs(q@c-z);keep=res<=np.quantile(res,.8)+.02
        if np.quantile(res,.85)>.22 or np.linalg.norm(c[:2])>.12:continue
        tags[yy,xx]=True
        report.append(dict(pixels=len(yy),old_water=int(np.isfinite(a.level[yy,xx]).sum()),bounds_xy=(a.xy+np.array([[xx.min(),yy.min()],[xx.max()+1,yy.max()+1]])*.5),median_rgb=np.median(rgb,axis=0),bright=float(color.mean()),dense=float(dense.mean()),p85_plane=float(np.quantile(res,.85)),slope=float(np.linalg.norm(c[:2]))))
    return tags,report
def isolate_water(a,plastic):
    wet=np.isfinite(a.level)&~plastic
    # Do not propagate a level across a low berm. A mixed native body is defined by connected 4-neighbours.
    levels=np.zeros(a.shape,'f')
    labels,n=nd.label(wet)
    rows=[];ids=np.zeros(a.shape,'i')
    for i,sl in enumerate(nd.find_objects(labels),1):
        yy,xx=np.nonzero(labels[sl]==i);yy+=sl[0].start;xx+=sl[1].start
        h=a.level[yy,xx];mode,ct=np.unique(h,return_counts=True)
        # Discrete native levels which touch cardinally are isolated at the less confident interface.
        z=mode[np.argmax(ct)] if ct.max()>=len(h)*.65 else np.median(h)
        levels[yy,xx]=z;ids[yy,xx]=i
        rows.append(dict(group=i,raw=len(yy),level=float(z),prior_p10_p90=np.percentile(h,[10,90]),observed_level=False))
    # Protect a point-contact between genuinely different levels as a dry rim.
    if n:
        for dy,dx in ((1,1),(1,-1)):
            u=(slice(1,None),slice(1,None) if dx>0 else slice(None,-1));v=(slice(None,-1),slice(None,-1)if dx>0 else slice(1,None))
            mixed=(ids[u]>0)&(ids[v]>0)&(levels[u]!=levels[v])
            ids[u][mixed]=0
    return levels,ids,rows
def carplane(a,z,valid,wet):
    # Frozen XYZ wheel priors identify a support region. Their Z never enters the estimation.
    # Simultaneous blending avoids dependence on order in adjacent parking spaces.
    patch=np.zeros(a.shape,bool);checks=[];sw=np.zeros(a.shape,'f');acc=sw.copy()
    H,W=a.shape
    for name,v in sorted(a.wheels.items()):
        X=np.asarray(v['xyz'])[:,:2];ctr=X.mean(0)
        ax=X[2:4].mean(0)-X[:2].mean(0);ax/=max(np.linalg.norm(ax),1.e-9)
        U=np.array([ax,[-ax[1],ax[0]]]);hw=np.max(abs((X-ctr)@U.T),0)
        roi=a.local(X);lo=np.maximum(0,np.floor(roi.min(0)-9).astype(int));hi=np.minimum([W,H],np.ceil(roi.max(0)+10).astype(int))
        j,i=np.mgrid[lo[1]:hi[1],lo[0]:hi[0]];y,x=j.ravel(),i.ravel()
        pos=np.c_[x,y]*.5+.25+a.xy-ctr
        d=np.maximum(abs(pos@U.T)-hw,0.);r=np.hypot(*d.T)
        mask=(r<3.5)&~wet[y,x]&~a.obj[y,x]
        raw=a.z[y,x];obs=a.observed[y,x]&valid[y,x]
        ok=mask&np.isfinite(raw)
        center=ok&(r<=.6)
        if not center.any() and not ok.any():continue
        h=np.where(ok,raw,z[y,x]).astype(float);m=np.c_[pos,np.ones(len(x))]
        z0=np.median(h[center]) if center.any() else np.median(h[ok])
        # Near-base underbody support defines a robust intercept in poor one-sided configurations.
        # Confirmed surrounding hard surfaces are given more weight. Suppress isolated roof/crown spikes.
        base=ok*np.where(obs,2.4,1.)/(1.+r**2)
        base[center]*=1.5
        base[(~obs)&a.unstable[y,x]]*=.5
        p=np.array([0.,0.,z0]);rhs=h-z0
        for dlim in (.48,.30,.22,.15,.12,.10):
            dist=np.abs(h-m@p)
            wt=base/(1+(dist/dlim)**2)
            mass=max(1e-7,wt.sum())
            Q=m.T*wt
            u=np.linalg.solve(Q@m+mass*np.diag([.15,.15,.08]),Q@rhs)
            p[:2]=u[:2]*min(1.,.16/max(1.e-9,np.linalg.norm(u[:2])))
            p[2]=z0+np.clip(np.sum(wt*(rhs-pos@p[:2]))/mass,-.21,.21)
        q=m@p;weight=np.clip((1.72-r)/.90,0,1)**2
        inside=(r<.92)&mask;patch[y[inside],x[inside]]=True
        # Keep direct ground anchors outside the support patch. Do not use them as a benchmark inside it.
        work=mask&(weight>0)&(~obs|((r<.6)&(abs(h-q)<.23)))
        sw[y[work],x[work]]+=weight[work]
        acc[y[work],x[work]]+=q[work]*weight[work]
        checks.append(dict(id=name,obs=int((ok&obs).sum()),n=int(ok.sum()),prior=float(z0),height=float(p[2]),affected=int(work.sum()),grade=p[:2]))
    keep=sw>0;scale=np.minimum(1.,sw[keep])
    z[keep]=acc[keep]*scale/sw[keep]+(1-scale)*z[keep]
    return patch,checks
def below_deck(a,z,levels,water,md):
    # An inferred below-deck channel follows the deck axis. Only the closest connected bank is used.
    # The second basin remains separated by at least a dry collar. No level averaging across it.
    branch=np.zeros(a.shape,'u1')
    if a.deck is None:return branch
    vv=np.unique(a.deck.reshape(-1,3),axis=0);mid=vv[:,:2].mean(0)
    u=np.linalg.svd(vv[:,:2]-mid,full_matrices=False)[2][0]
    n=np.array([-u[1],u[0]])
    A=np.column_stack([u,n]);F=(vv[:,:2]-mid)@A
    ym=np.median(F[:,1]);left,right=F[:,0].min(),F[:,0].max()
    q=np.linalg.lstsq(np.c_[vv[:,:2]-mid,np.ones(len(vv))],vv[:,2],rcond=None)[0]
    j,i=np.indices(a.shape);xx=.5*i+.25+a.xy[0]-mid[0];yy=.5*j+.25+a.xy[1]-mid[1]
    s=xx*u[0]+yy*u[1];t=xx*n[0]+yy*n[1]-ym
    depth=np.minimum(s-left,right-s);inside=(depth>1.45)&(abs(t)<1.62)
    candidates=(water>0)&(depth>1.4)&(abs(t)<12.)
    beds=np.unique(water[candidates])
    assert len(beds)>0
    options=[]
    for b in beds:
        sel=candidates&(water==b)
        side=np.sign(np.median(t[sel]))
        opt=dict(id=int(b),side=float(side),area=int(sel.sum()),dist=float(np.median(abs(t[sel]))),level=float(levels[sel][0]))
        options.append(opt)
    # Prefer an open route to one existing body with no observed ground on the path.
    paths=[]
    for opt in options:
        b=opt['id'];side=opt['side']
        band=(depth>1.65)&(t*side>=-1.62)&(t*side<11.)&(~a.observed|(water==b))&~a.obj
        band&=~nd.binary_dilation((water>0)&(water!=b),X3,iterations=2)
        reach=nd.binary_propagation(band&(water==b),mask=band)
        hit=int((inside&reach).sum());paths.append((hit,opt['area'],-b,reach))
    best=max(paths,key=lambda a:a[:3]);b=-best[2];reach=best[3];val=float(levels[water==b][0])
    side=next(x['side']for x in options if x['id']==b)
    near=nd.distance_transform_edt(water!=b)*.5
    extension=reach&((inside)|((depth>3.)&(depth<6.5)&(t*side>=0)&(near<10.)))
    extension=nd.binary_propagation(extension&inside,mask=extension)
    extension&=(water==0)
    # If the corridor cannot meet the selected bank, keep the separate water hypothesis explicitly provisional.
    levels[extension]=val;water[extension]=b
    underside=q[0]*xx+q[1]*yy+q[2]-.18
    region=(abs(t)<1.65)&(depth>-.75)&(water==0)
    end=region&(depth<1.45)
    z[region]=np.minimum(z[region],underside[region]-np.clip((depth[region]-.75)*.8,0,.66))
    z[end]=underside[end]-.02-np.clip((depth[end]-.75)*.8,0,.66)
    branch[region]=1;branch[extension]=2
    md['bridge']=dict(axis=u,origin=mid,plane=q,assumed_thickness=.18,bank_options=options,chosen=b,inferred_water=int(extension.sum()),inferred_bank=int(region.sum()),span=[left,right],support='under-deck water and banks inferred, no observation of underside or bathymetry')
    return branch
def estimate(a):
    plastic,notes=detect(a);md=dict(artificial_paving=notes)
    levels,water,rows=isolate_water(a,plastic)
    wet=water>0;raw=a.z.copy()
    y=np.isfinite(raw)&~wet&~a.obj
    # Robustly remove isolated high samples and contaminated vehicle and crown support.
    up,_=nearest(raw,y)
    m=nd.median_filter(up,3);sc=nd.median_filter(abs(up-m),5)
    outlier=y&(abs(raw-m)>np.maximum(.32,5*sc))&((abs(raw-m)>.80)|a.unstable|~a.observed)
    ok=y&~outlier&~a.unstable
    z,d=nearest(raw,ok)
    for scale in (1.,3.,8.):
        blurred=nd.gaussian_filter(z,scale)
        q=(~ok)&(d>=scale)
        z[q]=blurred[q]
    # Under surveyed objects and across retained outer padding, drift is reduced by fixed-edge smoothing.
    for _ in range(12):
        z=np.where(ok,raw,nd.convolve(z,np.array([[0,.25,0],[.25,0,.25],[0,.25,0]]),mode='nearest'))
    track=a.observed&ok
    # Use existing robustly aggregated lower-return ceilings where supported, no extrapolated cap outside its cell.
    cap=np.isfinite(a.cap)&~track&~a.obj&~wet&(abs(z-a.cap)<.85)
    z[cap]=np.minimum(z[cap],a.cap[cap])
    car,md['wheel_zones']=carplane(a,z,ok,wet)
    bp=below_deck(a,z,levels,water,md);wet=water>0
    z[wet]=levels[wet]
    assert np.isfinite(z).all()
    # All mapped water is level-set inference or placeholder, never a direct height observation.
    ev=np.full(a.shape,2,'u1')
    ev[(a.src==2)|(a.src==3)|((~ok)&(d<9)&a.valid)]=1
    ev[track]=0;ev[car&track]=1
    ev[a.unstable & ~ok]=2;ev[wet]=np.where(a.src[wet]==2,1,2)
    ev[bp>0]=2
    # Cover modelled through the patch, distinguish geometry evidence from material.
    cb=a.cls;valid=(cb>0)&(cb!=6)&~wet
    fill,_=nearest(cb,valid)
    cat=np.where(valid,cb,fill)
    mat=np.full(a.shape,MAT.index('soil_dry'),'u1')
    mat[cat==2]=MAT.index('asphalt');mat[cat==4]=MAT.index('grass')
    mat[(cat==5)&nd.binary_dilation(wet,iterations=4)]=MAT.index('soil_wet')
    mat[plastic]=MAT.index('plastic');mat[wet]=MAT.index('water')
    # Broad, green open fields are a crop proxy only, geometrically part of the surface.
    grow=nd.uniform_filter(((cat==4)&~a.obj&~wet).astype('f'),size=35)>.90
    mat[(cat==4)&grow&~wet&~plastic]=MAT.index('crop')
    group=np.zeros(a.shape,'i');group[~ok]=1;group[a.obj]=2;group[car]=3;group[plastic]=4;group[bp==1]=5
    group[wet]=100+water[wet]
    if a.ray_cap is not None:
        # A certified clear column is an upper limit on a missing surface, not a new
        # measured height. Follow its local envelope only through unsupported neighbours.
        bound=a.ray_cap
        active=(z>bound)&~wet&(ev!=0)&~a.obj&~car
        safety=nd.binary_dilation(car|wet|a.obj,X3,iterations=2)
        envelope=np.where(active,bound-.005,np.inf)
        for _ in range(6):envelope=np.minimum(envelope,nd.minimum_filter(envelope,3)+.4)
        cut=(z>envelope)&(ev!=0)&(~safety|active)
        correction=z[cut]-envelope[cut]
        z[cut]=envelope[cut];ev[cut]=2;group[cut]=6;group[active]=7
        md['clear_columns']=dict(finite=np.isfinite(bound).sum(),active=active.sum(),near_safety=(active&safety).sum(),
            cells=cut.sum(),max_lowering_m=correction.max(initial=0.),interpretation='free-space upper bound, unknown bottom; retained as placeholder')
    md.update(basins=rows,rejected_outliers=int(outlier.sum()),raw_valid=int(ok.sum()),bounds=[*a.xy,*(a.xy+np.array(a.shape[::-1])*.5)],
              ceiling_cells=int(cap.sum()),observed_cells=int((ev==0).sum()),bare_soil_height='unknown under grass and crop cover',surface_classifier='source landcover with proxies for dense green fields, cyan paving and bank soils')
    return z,water,ev,mat,group,md
