"""Seam-preserving roof patch builder. All joins are exact at the serialized coordinates."""
from foundation import *
from geomcheck import verify
import trimesh as tm
import bays,rim
from scipy.spatial import cKDTree
def compact(v,f):
    idx,m=np.unique(f.ravel(),return_inverse=True)
    return v[idx],m.reshape(f.shape).astype('i')
def weld(t):
    vv,ix=np.unique(np.ascontiguousarray(t,dtype='<f4').reshape(-1,3),axis=0,return_inverse=True)
    return vv,ix.reshape(-1,3).astype('i')
class Shell:
    def __init__(self):self.tris=[];self.codes=[]
    def put(self,t,tag):
        t=np.asarray(t,float).reshape(-1,3,3)
        self.tris.append(t)
        self.codes.append(np.broadcast_to(tag,(len(t),)))
    def panel(self,a,b,c,d,tag):
        self.put([[a,b,c],[a,c,d]],tag)
    def face(self,q,zfn,tag,reverse=False):
        for s in sh.get_parts(q):
            if s.area<1.e-9:continue
            tri=sh.get_parts(sh.constrained_delaunay_triangles(s))
            t=sh.get_coordinates(sh.orient_polygons(tri,exterior_cw=reverse)).reshape(-1,4,2)[:,:3,:]
            z=zfn(t.reshape(-1,2)).reshape(-1,3,1)
            self.put(np.concatenate([t,z],2),tag)
    def make(self):
        if not self.tris:return None
        t=np.concatenate(self.tris)
        v,f=weld(t)
        return v,f,np.concatenate(self.codes).astype('i')
def skirt(ring,base):
    a,b=ring,np.roll(ring,-1,axis=0)
    c,d=b.copy(),a.copy();c[:,2]=base;d[:,2]=base
    return np.vstack([np.stack([b,a,d],axis=1),np.stack([b,d,c],axis=1)])
def edges(F):
    e=np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]])
    _,idx,n=np.unique(np.sort(e,axis=1),axis=0,return_counts=True,return_index=True)
    need(max(n)<=2,'nonmanifold boundary')
    return e[idx[n==1]]
def wall_loop(v,f):
    m=edges(f);idx=np.unique(m)
    nxt={int(x):int(y) for y,x in m}
    need(len(nxt)==len(m)==len(idx)>0,'ambiguous eave')
    ring=[int(idx[0])]
    for _ in range(len(nxt)-1):ring.append(nxt[ring[-1]])
    need(nxt[ring[-1]]==ring[0] and len(set(ring))==len(nxt),'disconnected wall loop')
    return np.array(ring)
def remove_lid(v,f,oldtop):
    delta,match=cKDTree(v).query(oldtop)
    need(np.all(delta==0),'no exact display to EM eave mapping')
    lookup={(int(a),int(b)):j for j,t in enumerate(f)for a,b in zip(t,np.roll(t,-1))}
    stop={(int(a),int(b))for a,b in zip(match,np.roll(match,-1))}
    seen=set();queue=[lookup[e] for e in stop]
    while queue:
        j=queue.pop()
        if j in seen:continue
        seen.add(j)
        for a,b in zip(f[j],np.roll(f[j],-1)):
            if (int(a),int(b)) not in stop:queue.append(lookup[int(b),int(a)])
    keep=~np.isin(np.arange(len(f)),list(seen))
    need(upward(v[f[~keep]].astype(float)).all(),'unexpected non-roof removal')
    need(set(edges(f[keep]).ravel())==set(match),'lid exposes a different boundary')
    return f[keep]
def slide_intermediate(v,f,ring,base,lower):
    # In a former flat extrusion the middle construction rings are arbitrary. Adjust
    # only those whose every incident triangle is vertical. Ground and caps are frozen.
    old=v.copy();rest=np.ones(len(v),bool);rest[ring]=False
    tri=v[f].astype(float)
    normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    # A perimeter vertex on the lower terrain boundary is immutable even when the seam
    # was rounded to float coordinates. Protect every vertex touching the bottom faces.
    side=normal[:,2]/np.maximum(np.linalg.norm(normal,axis=1),1e-16)
    keep=np.unique(f[side<-.05])
    if not len(keep):raise ValueError('no supported wall foot')
    # All joins and lower shell vertices are immutable through their actual highest z.
    threshold=max(float(v[keep,2].max()),lower)+.012
    keep=np.union1d(keep,np.flatnonzero(v[:,2]<=threshold))
    movable=rest&(v[:,2]>threshold)
    need(threshold+.025<base,'observed floor reaches proposed eave')
    if movable.any():
        hi=float(v[movable,2].max())
        if hi>=base-.005:
            v[movable,2]=threshold+(v[movable,2]-threshold)*(base-threshold-.02)/(hi-threshold)
    need(np.array_equal(v[keep],old[keep])and np.array_equal(v[:,:2],old[:,:2]),'footprint movement')
    return v
def restore_vertical_slit(v,f,dv,df):
    # Some original cores omitted a single narrow display side triangle during lid
    # extraction. Copy it only when all three coordinates and edges coincide exactly.
    f0=edges(f)
    X,Y,Z=dv[df].astype(float).transpose(1,0,2)
    N=np.cross(Y-X,Z-X)
    indices=np.flatnonzero((np.linalg.norm(N,axis=1)<.002)&(np.abs(N[:,2])<.0001)&(np.ptp(dv[df,2],axis=1)>.10))
    if len(indices):
        dist,ind=cKDTree(v).query(dv[df[indices]])
        border=set(map(tuple,f0))
        add=[t for t in ind[(dist==0).all(1)] if all((j,i)in border for i,j in zip(t,np.roll(t,-1)))]
        if len(add)==1:
            g=np.vstack([f,add]).astype('i')
            wall_loop(v,g)
            return g
    return f
def inclined_seam(c,P,R,sampled=None):
    # Find the affine shoulder with greatest clearance between the entire protected
    # footing and the smallest adjacent eave. It is internal to the vertical wall.
    from scipy.optimize import linprog
    from structure import predict
    a=np.load(src(c['coarse'])/'buildings.npz').get('ring_'+c['target'])
    if a is None:
        # There is no ground join on certain frozen retained buildings. Derive
        # constraints only from existing downward-facing facets, not a nominal wall.
        g=src(c['coarse']);plan=load(g/'plan.json');arr=np.load(g/'plan.npz')
        meta=plan['objects'][c['target']+'.wall'];group=meta['group']
        v0=world(arr[group+'_v'],meta['M']).astype('f');f0=arr[group+'_f']
        t=v0[f0].astype(float);n=tm.triangles.normals(t)[0]
        a=v0[np.unique(f0[n[:,2]<-.05])]
        need(len(a)>2,'no reliable floor anchor')
    ctr=P.centroid.coords[0];lim=float(a[:,2].max())+.012
    if sampled is None:
        top=sh.get_coordinates(sh.segmentize(P,.025))
        top_height=predict(R,top)
    else:
        top,top_height=sampled
    def design(x):return np.c_[x[:,:2]-ctr,np.ones(len(x))]
    plan=load(src(c['coarse'])/'plan.json');arr=np.load(src(c['coarse'])/'plan.npz')
    anchors=[a]
    for suffix in ['.wall','.core']:
        meta=plan['objects'][c['target']+suffix];v=world(arr[meta['group']+'_v'],meta['M']).astype('f')
        anchors.append(v[v[:,2]<=lim])
    b=np.vstack(anchors)
    mat=np.vstack([-design(b),design(top)])
    result=linprog([0,0,0,-1],A_ub=np.c_[mat,np.ones(len(mat))],b_ub=np.r_[-b[:,2],top_height-.08],
                   bounds=[(-1,1),(-1,1),(None,None),(None,1.)],method='highs')
    if result.success and result.x[3]>.065:
        return lambda xy:design(np.asarray(xy,dtype='f').astype(float))@result.x[:3]
    # A single global slope can still be impossible. Keep the original plan vertices,
    # allow each edge its own linear shoulder and bound adjacent changes by distance.
    g=src(c['coarse']);d=plan['objects'][c['target']+'.core'];group=d['group']
    vv=world(arr[group+'_v'],d['M']).astype('f');ff=arr[group+'_f']
    try:indices=wall_loop(vv,ff)
    except ValueError:
        display=plan['objects'][c['target']+'.wall'];other=display['group']
        ff=restore_vertical_slit(vv,ff,world(arr[other+'_v'],display['M']).astype('f'),arr[other+'_f'])
        indices=wall_loop(vv,ff)
    ring=vv[indices,:2].astype(float)
    line=sh.LinearRing(ring);n=len(ring)
    need(sh.Polygon(line).hausdorff_distance(P)<.001,'edge shoulder needs parallel perimeter')
    length=np.linalg.norm(np.diff(np.vstack([ring,ring[0]]),axis=0),axis=1)
    t=np.r_[0.,np.cumsum(length)]
    def interp(xy):
        L=sh.line_locate_point(line,sh.points(np.asarray(xy,dtype='f')[:,:2]))
        j=np.clip(np.searchsorted(t,L,side='right')-1,0,n-1)
        f=(L-t[j])/length[j]
        m=np.zeros((len(L),n));r=np.arange(len(L))
        m[r,j]=1.-f;m[r,(j+1)%n]=f
        return m
    A=np.vstack([-interp(b),interp(top)])
    B=np.roll(np.eye(n),1,axis=1)-np.eye(n)
    c0=linprog(np.r_[np.zeros(n),-1],A_ub=np.vstack([np.c_[A,np.ones(len(A))],np.c_[B,np.zeros(n)],np.c_[-B,np.zeros(n)]]),
       b_ub=np.r_[-b[:,2],top_height-.08,.9*length,.9*length],bounds=[(None,None)]*n+[(None,1.)],method='highs')
    need(c0.success and c0.x[-1]>.065,'insufficient local clearance')
    return lambda xy:interp(xy)@c0.x[:n]
def shift_shoulder(v,f,ring,base,lower):
    # Preserve all XY and lower vertices. Only internal wall subdivisions may slide.
    z=base(v[:,:2]);old=v.copy()
    normal=tm.triangles.normals(v[f].astype(float))[0]
    protected=np.unique(f[normal[:,2]<-.05])
    keep=np.union1d(protected,np.flatnonzero(v[:,2]<=lower+.012))
    keep=np.setdiff1d(keep,ring)
    gap=(z-v[:,2])[keep].min()
    need(gap>.045,'sloped shoulder obstructed')
    moving=np.setdiff1d(np.arange(len(v)),np.union1d(keep,ring))
    if len(moving):
        low=float(v[moving,2].min())
        hi=float(v[moving,2].max())
        v[moving,2]=z[moving]-.022-.90*(gap-.025)*(hi-v[moving,2])/max(.01,hi-low)
    v[ring,2]=z[ring]
    need(np.array_equal(v[keep],old[keep]) and np.array_equal(v[:,:2],old[:,:2]),'protected vertex moved')
    return v
def wall_parts(case,base):
    G=src(case['coarse']);plan=load(G/'plan.json');arr=np.load(G/'plan.npz');parts={};W=None
    for suffix in ['.core','.wall']:
        k=case['target']+suffix
        meta=plan['objects'][k];g=meta['group']
        v=world(arr[g+'_v'],meta['M']).astype('f'); f=arr[g+'_f']
        if suffix=='.core' and case.get('movable_intermediate'):
            try:wall_loop(v,f)
            except ValueError:
                display=plan['objects'][case['target']+'.wall'];other=display['group']
                f=restore_vertical_slit(v,f,world(arr[other+'_v'],display['M']).astype('f'),arr[other+'_f'])
        if suffix=='.wall' and not len(edges(f)):
            # Remove only the lid bounded by the exact original EM eave. A display skirt may
            # itself contain upward tilted faces. They are never globally dropped.
            f=remove_lid(v,f,oldtop)
        v,f=compact(v,f)
        ring=wall_loop(v,f)
        if suffix=='.core':oldtop=v[ring].copy()
        rest=np.setdiff1d(np.arange(len(v)),ring)
        if callable(base):
            foot=np.load(G/'buildings.npz').get('ring_'+case['target'])
            v=shift_shoulder(v,f,ring,base,case['base'] if suffix=='.core' or foot is None else max(case['base'],float(foot[:,2].max())))
        elif v[rest,2].max()>=base-1.e-4 and case.get('movable_intermediate',False):
            joins=np.load(G/'buildings.npz')
            foot=joins.get('ring_'+case['target'],None)
            z0=case['base'] if suffix=='.core' or foot is None else max(case['base'],float(foot[:,2].max()))
            v=slide_intermediate(v,f,ring,base,z0)
        if not callable(base):
            v[ring,2]=base
            need(v[rest,2].max()<base-1.e-4,'wall loop too low')
        p=sh.Polygon(v[ring,:2]);need(p.is_valid and p.exterior.is_ccw,'bad wall perimeter')
        if W is None:W=p
        else:need(W.equals(p),'core and preview footprint mismatch')
        parts[suffix]=(v,f)
    return parts,W
def snap_roof(P,W):
    # Restore small collinear perimeter subdivisions so the overhang, walls and edge band share vertices.
    Q=sh.orient_polygons(sh.snap(P,W.exterior,.00025))
    need(Q.is_valid and W.difference(Q).area<1.e-6 and Q.hausdorff_distance(P)<.001,'overhang geometry mismatch')
    return Q
def edge_band(shell,P,W,height,zbase,tag=900):
    ring=np.array(P.exterior.coords[:-1])
    t=np.c_[ring,height(ring)]
    need(t[:,2].min()>zbase,'overhang crosses wall')
    shell.put(skirt(t,zbase),tag)
    if not P.equals(W):
        shell.face(P.difference(W),lambda xy:np.full(len(xy),zbase),tag+1,True)
def safe_axis(a,b,strict,extra,eps=.015):
    out=list(np.unique([a,*[x for x in strict if a<x<b],b]))
    for x in extra:
        if a<x<b and min(abs(y-x) for y in out)>eps:out.append(x)
    return np.array(sorted(out))
def repeated(R,P,W,zbase):
    main=Shell();alt=Shell()
    T=R['T'];parts=R['parts'];optional=R['optional'];ns=len(parts)
    x0,x1,y0,y1=rim.limits(R,'inside')
    xp=[j for q in parts+optional for j in q['x']]
    yp=[j for q in parts+optional for j in q['y']]
    u=safe_axis(x0,x1,xp,R['along'][0])
    v=safe_axis(y0,y1,yp,[*R['cross'][0],*[j for q in parts+optional for j in q['dz'][0]]])
    xx,yy=np.meshgrid(u,v)
    xy=np.c_[xx.ravel(),yy.ravel()];points=bays.back(T,xy)
    base=np.c_[points,bays.addtrend(R,*xy.T)]
    idx=np.arange(len(xy)).reshape(xx.shape)
    # Positive winding. Keep all curve knots for a shared, matched seam at each break.
    quads=np.stack([idx[:-1,:-1],idx[:-1,1:],idx[1:,1:],idx[1:,:-1]],2).reshape(-1,4)
    uv=xy[quads].mean(1)
    which=np.searchsorted(R['troughs'],uv[:,1])+10
    raised=np.zeros(len(quads),bool)
    for i,q in enumerate(parts+optional):
        mask=bays.mask(uv[:,0],[q['x']]) & bays.mask(uv[:,1],[q['y']])
        need(mask.any() and not raised[mask].any(),'part overlaps')
        tag=100+i if i<ns else 500+i-ns
        if i<ns:raised[mask]=True
        shell=main if i<ns else alt
        f=quads[mask]
        vv=base.copy();vv[:,2]+=np.interp(xy[:,1],*q['dz'])
        shell.put(vv[f[:,[0,1,2]]],tag);shell.put(vv[f[:,[0,2,3]]],tag)
        e=edges(np.vstack([f[:,[0,1,2]],f[:,[0,2,3]]]))
        for a,b in e:shell.panel(vv[b],vv[a],base[a],base[b],tag)
    f=quads[~raised]
    main.put(base[f[:,[0,1,2]]],which[~raised]);main.put(base[f[:,[0,2,3]]],which[~raised])
    inside=np.r_[idx[0,:-1],idx[:-1,-1],idx[-1,:0:-1],idx[:0:-1,0]]
    inner=base[inside]
    q=sh.Polygon(inner[:,:2]);need(P.contains(q),'inner parapet not contained')
    # Map the interior loop to the measured inner shoulder. Keep outer XY and all
    # lower vertices immutable. There is no duplicate lid behind the inclined return.
    a,b,c,d=rim.limits(R,'shoulder')
    st=xy[inside].copy()
    st[:,0]=np.interp(st[:,0],[x0,x1],[a,b])
    st[:,1]=np.interp(st[:,1],[y0,y1],[c,d])
    uv=bays.back(T,st);crest=np.c_[uv,rim.crest_z(R,uv)]
    band=sh.Polygon(uv)
    need(P.contains(band)and band.contains(q),'rim containment')
    need(np.all(crest[:,2]>inner[:,2]),'inverted lip')
    for i in range(len(inner)):
        a=i-1;b=i
        main.panel(crest[a],crest[b],inner[b],inner[a],910)
    from plane_mesh import join_perimeter
    main.face(sh.segmentize(P,1.35).difference(band),lambda x:rim.crest_z(R,x),911)
    join_perimeter(main,P,W,zbase)
    return main.make(),alt.make()
def solid(wall,roof):
    v,f=wall[:2];u,g=roof[:2]
    t=np.concatenate([v[f],u[g]]);vv,ff=weld(t);r=verify(vv,ff)
    need(r['open_edges']==0,('top/wall crack',r['open_edges']))
    m=tm.Trimesh(vv,ff,process=False)
    need(m.is_volume and m.body_count==1 and m.euler_number==2,'closed volume required')
    return dict(**r,closed=True,euler=m.euler_number,volume_m3=m.volume)
def assemble(R,case):
    P=sh.from_geojson(case['roof'])
    if R['kind']=='parallel':
        zbase=float(min(R['along'][1])+min(R['cross'][1])-.075)
        builder=repeated
    elif R['kind'] in {'deck','shed','hip','gable'}:
        from structure import predict,structure_lines
        from plane_mesh import build
        zbase=float(np.min(predict(R,sh.get_coordinates(P)))-.125)
        if R.get('levels'):
            # A low eave can occur where a shoulder break hits the exterior,
            # between the registered footprint corners. Include each such node.
            graph=sh.node(sh.MultiLineString([P.exterior,*structure_lines(R)]))
            nodes=sh.get_coordinates(graph.intersection(P))
            low=float(predict(R,nodes).min())
            if low-zbase<=.035:zbase=low-.125
        builder=build
    else:raise ValueError(R['kind'])
    try:walls,W=wall_parts(case,zbase)
    except ValueError as e:
        if str(e)!='observed floor reaches proposed eave' or not case.get('movable_intermediate') or R['kind']=='parallel':raise
        zbase=inclined_seam(case,P,R)
        walls,W=wall_parts(case,zbase)
    P=snap_roof(P,W)
    roof,opt=builder(R,P,W,zbase)
    qa={k:solid(w,roof) for k,w in walls.items()}
    if callable(zbase):
        import checks
        for s,(v,f) in walls.items():
            U=np.vstack([v[f],roof[0][roof[1]]]).astype(float)
            need(not len(checks.intersect(U,U,True)[0]),'sloped shoulder overlap')
            qa[s]['inclined_seam']=True
    return roof,opt,walls,qa
if __name__=='__main__':
    c,j,A=runtime();R=load('bays.json')
    roof,opt,walls,qa=assemble(R,c)
    print(qa)
    U=A['U'];xy=U[:,:2]
    z=roofs_at(roof[0][roof[1]],xy)
    print(stats(z-U[:,2]))
    h=bays.predict(R,sh.from_geojson(c['roof']),xy)
    print('approx error',abs(z-h).max(),np.percentile(abs(z-h),[90,95,99]))
