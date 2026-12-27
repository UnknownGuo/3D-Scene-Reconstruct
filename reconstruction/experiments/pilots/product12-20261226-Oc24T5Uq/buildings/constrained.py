"""Shared-coordinate planar refit plus observed terrace recesses and rectilinear raised roof houses."""
from domains import *
from scipy.linalg import null_space
from scipy.ndimage import label
from profile import improved
def planar_units(q):
    v,f,G=q['v'],q['f'],q['groups']
    z=normal(v,f);nz=z[:,2]/np.linalg.norm(z,axis=1)
    for k,g in q['meta']['group_names'].items():
        if not g.startswith('roof'):continue
        idx=np.flatnonzero(G==int(k));ff=f[idx]
        vv=np.unique(ff);xyz=v[vv]
        H=np.c_[xyz[:,:2],np.ones(len(xyz))]
        beta=np.linalg.lstsq(H,xyz[:,2],rcond=None)[0]
        yield dict(tag=int(k),area=.5*z[idx,2].sum(),v=vv,f=ff,nz=float(nz[idx].mean()),p=beta,dev=np.max(abs(H@beta-xyz[:,2])))
def refit(c):
    q=c['q'];v,f,G=q['v'],q['f'],q['groups'];X=c['X'];H=c['h'];parents=G[c['face']];eligible=c['masks']['roof']
    origin=np.mean(v[:,:2],axis=0);A=np.c_[X[:,:2]-origin,np.ones(len(X))];V=np.c_[v[:,:2]-origin,np.ones(len(v))]
    blocks=[];group=defaultdict(list);locks=set()
    for u in planar_units(q):
        k=u['tag'];j=len(blocks)
        m=eligible&(parents==k)&(abs(X[:,2]-H)<2.5)
        idx=np.flatnonzero(m)
        if u['dev']>.0008 or u['nz']<.60 or u['area']<1.8 or len(idx)<16 or sh.convex_hull(sh.multipoints(X[idx,:2])).area<.15*u['area']:
            locks.update(u['v']);continue
        # Each participating segment is a plane. Work with elevation differences to
        # preserve all measured intersections, including T-junctions, to roundoff.
        p=A[idx];y=X[idx,2]-H[idx]
        for l in u['v']:group[l].append(j)
        blocks.append((u,p,y))
    N=3*len(blocks);need(N and N<=180,'no coherent planar units or unsupported tessellation')
    conditions=[]
    for i,ls in group.items():
        front=ls[0]
        for j in ls[1:]+([-1]if i in locks else []):
            r=np.zeros(N);r[3*front:3*front+3]=V[i]
            if j>=0:r[3*j:3*j+3]=-V[i]
            conditions.append(r)
    basis=null_space(np.array(conditions),rcond=2.e-5)if conditions else np.eye(N)
    need(basis.shape[1],'fully constrained')
    beta=np.zeros(N)
    for step in range(9):
        Q=np.zeros((N,N));rhs=np.zeros(N)
        for i,(u,Xi,yi)in enumerate(blocks):
            sl=slice(3*i,3*i+3)
            w=1./np.maximum(1.,abs(Xi@beta[sl]-yi)/.10)
            # Uncertain extremities stay near the old plane. This is a prior, not another sample.
            anchors=V[u['v']]
            Q[sl,sl]=Xi.T@(w[:,None]*Xi)+anchors.T@anchors*min(1.,.035*len(Xi)/len(anchors))
            rhs[sl]=Xi.T@(w*yi)
        beta=basis@np.linalg.lstsq(basis.T@Q@basis,basis.T@rhs,rcond=None)[0]
    delta=np.zeros(len(v))
    for i,ls in group.items():
        estimates=[V[i]@beta[3*j:3*j+3]for j in ls]
        need(np.ptp(estimates)<.0001,'intersection divergence')
        if i in locks:need(abs(estimates[0])<.0001,'locked intersection')
        else:delta[i]=np.mean(estimates)
    # Preserve positive separations at vertical intervals and nonzero upper lids.
    ix=np.lexsort((v[:,2],v[:,1],v[:,0]));a,b=ix[:-1],ix[1:]
    dz=v[b,2]-v[a,2];speed=delta[a]-delta[b]
    m=((v[a,:2]==v[b,:2]).all(1))&(dz>0.)&(speed>0.)
    alpha=min(1.,float(np.min(.86*dz[m]/speed[m])))if m.any()else 1.
    need(alpha>.02 and max(abs(delta*alpha))>.008,'negligible/unsupported joint adjustment')
    y=v.copy();y[:,2]+=alpha*delta
    spec=dict(kind='common_vertex_planes',unknowns=N,unconstrained_dof=basis.shape[1],safety_scale=alpha,origin=origin,
        max_displacement=np.max(abs(delta*alpha)),fits=[dict(group=u['tag'],n=len(y0),original_plane=u['p'],
        correction=beta[3*i:3*i+3]*alpha,area=u['area']) for i,(u,Xi,y0)in enumerate(blocks)])
    return improved(q,y,f,spec,c['t'])
def section(geom):
    poly=sh.orient_polygons(geom)
    rings=[]
    for part in sh.get_parts(poly):
        if part.geom_type!='Polygon' or part.area<.0001:continue
        rings.extend([np.array(edge.coords[:-1])for edge in (part.exterior,*part.interiors)])
    need(rings,'empty prism')
    return mf.CrossSection(rings)
def relief(c):
    q=c['q'];v,f,G=q['v'],q['f'],q['groups'];X=c['X'];H=c['h'];parent=G[c['face']]
    masks=c['masks'];mods=[];plates=solid(v,f);steps=[]
    for u in planar_units(q):
        k=u['tag']
        if u['dev']>.0005 or u['nz']<.999995 or u['area']<35 or np.ptp(v[u['v'],2])>.02:continue
        idx=np.flatnonzero(masks['roof_with_cues']&(parent==k)&(abs(X[:,2]-H)<4.0)&(abs(c['N'][:,2])>.84))
        if len(idx)<45:continue
        P=sh.union_all(sh.polygons(v[u['f'],:2]))
        if not P.is_valid or P.geom_type!='Polygon':continue
        center=X[idx];d=sh.distance(sh.points(center[:,:2]),P.boundary)
        z0=float(np.median(v[u['v'],2]))
        inner=d>1.;diff=center[:,2]-z0
        if inner.sum()<25:continue
        bins=np.rint(diff[inner]/.10).astype('i');t0=np.argmax(np.bincount(bins-bins.min()))+bins.min()
        bright=abs(diff-.10*t0)<.17
        dz=float(np.median(diff[inner&bright]))
        high=(abs(diff)<.22)&(d<1.25)
        depth=dz
        if dz<-.42 and high.sum()>=14 and (bright&inner).sum()>.37*inner.sum():
            # A lower interior and an independently supported high rim are both necessary.
            a=center[high,:2];hull=sh.convex_hull(sh.multipoints(a))
            if hull.area>.26*P.area:
                b=float(np.clip(np.quantile(d[high],.72),.18,.95))
                if np.sum(bright&(d<b))<.6*high.sum():
                    field=P.buffer(-b,join_style='mitre',mitre_limit=2.)
                    if not field.is_empty and field.area>.30*P.area:
                        negative=mf.Manifold.extrude(section(field),-dz+.05).translate((0,0,z0+dz))
                        mods.append(negative)
                        steps.append(dict(kind='parapet',group=k,top=z0,lower=z0+dz,offset_m=b,upper_n=int(high.sum()),lower_n=int((bright&inner).sum()),rim_hull_m2=hull.area,inset=sh.to_geojson(field)))
        if not -.32<dz<.32:continue
        base_inside=(diff>.70)&(diff<3.9)&(d>.40)
        if base_inside.sum()<28:continue
        Y=center[base_inside];tr=cKDTree(Y);graph=tr.sparse_distance_matrix(tr,.65,output_type='coo_matrix')
        n,g=connected_components(graph,directed=False)
        for j in range(n):
            A=Y[g==j]
            if len(A)<28:continue
            cap=float(np.median(A[:,2]))
            if np.quantile(abs(A[:,2]-cap),.90)>.18:continue
            rect=sh.minimum_rotated_rectangle(sh.multipoints(A[:,:2]))
            if rect.area<3. or rect.area>.32*P.area or not P.contains(rect):continue
            lengths=np.linalg.norm(np.diff(np.asarray(rect.exterior.coords),axis=0),axis=1)
            if lengths.min()<1.15 or lengths.max()>5.*lengths.min():continue
            hull=sh.convex_hull(sh.multipoints(A[:,:2]))
            actual=sh.contains_xy(rect,*center[:,:2].T)
            if hull.area<.72*rect.area or np.sum(actual&(abs(center[:,2]-cap)<.22))<.80*np.sum(actual):continue
            # No extension beyond measured horizontal support bounds.
            prism=mf.Manifold.extrude(section(rect),cap-z0+.04).translate((0,0,z0-.04))
            plates=plates+prism
            steps.append(dict(kind='roof_house',group=k,top=cap,base=z0,n=len(A),extent=sh.to_geojson(rect),support_m2=hull.area))
    need(steps,'no coherent raised or recessed secondary structure')
    if mods:plates=plates-mf.Manifold.batch_boolean(mods,mf.OpType.Add)
    clean=plates.simplify(.00012)
    need(clean.status()==mf.Error.NoError,'step topology')
    y,g=mesh(clean)
    spec=dict(kind='measured_structures',interventions=steps,merge_tolerance_m=.00012)
    return improved(q,y,g,spec,c['t'])
