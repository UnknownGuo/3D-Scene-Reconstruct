"""Separate editable observations-guided boundary hypotheses. Never a replacement for the fixed-footprint EM geometry."""
from foundation import *
from meshcraft import Shell,edges,solid
from plane_mesh import subdivide,join_perimeter
from perimeter import counts
from rhythm import local,back
from scipy.ndimage import label
import structure,checks

def veg_check(primary,xy,z):
    import views
    scores=[]
    for r in primary:
        cam,im=views.read(r)
        uv,d=views.project(cam,np.c_[xy,z])
        x,y=np.rint(uv).astype(int).T
        h,w=im.shape[:2]
        ok=(x>=0)&(x<w)&(y>=0)&(y<h)&(d>0)
        if ok.mean()<.66:continue
        b,g,r=im[y[ok],x[ok]].astype(float).T
        # Reject possible tree crowns when the proposed level is both weak and repeatedly leaf-coloured.
        scores.append(float(np.mean((2*g-r-b)/(r+g+b+1)>.08)))
    return scores
def relief(c,R,P,X,rows=None):
    # Find broad, unusually flat tops in dense vertical departures from the adjoining slopes.
    # The floor split is frozen; these proposals are never part of held-out height accuracy.
    e=X[:,2]-structure.predict(R,X)
    well=(e>.34)&(e<1.65)&sh.contains_xy(P.buffer(-.06),*X[:,:2].T)
    X=X[well]
    if len(X)<20:return []
    uv=local(R['T'],X);ids=np.floor(uv/.15).astype(int);ids-=ids.min(0)
    mask=np.zeros(ids.max(0)+1,'u1');mask[tuple(ids.T)]=1
    clus,n=label(mask,np.ones((3,3)));members=clus[tuple(ids.T)];boxes=[]
    for t in range(1,n+1):
        g=members==t
        if g.sum()<24:continue
        z=X[g,2];h=np.quantile(z,.93)
        high=abs(z-h)<.069;arr=uv[g][high]
        if len(arr)<20 or high.mean()<.55:continue
        lo,hi=np.quantile(arr,[.02,.98],axis=0)
        if min(hi-lo)<.385 or max(hi-lo)>3:continue
        top=float(np.median(z[high]));rect=sh.box(*(lo-.035),*(hi+.035))
        p=sh.Polygon(back(R['T'],sh.get_coordinates(rect)))
        if not P.buffer(-.04).contains(p) or p.area<.18:continue
        gap=top-structure.predict(R,sh.get_coordinates(p))
        if gap.min()<.16:continue
        xx,yy=np.meshgrid(*[np.linspace(a,b,6) for a,b in zip(lo,hi)])
        xy=back(R['T'],np.c_[xx.ravel(),yy.ravel()]);Z=np.full(len(xy),top)
        primary=[r for r in (load('frames.json')['frames'] if rows is None else rows) if r['role']=='primary']
        vote=counts(np.c_[xy,Z],primary,.22)
        nviews=(vote['yes']>=2).mean()
        if nviews<.5:continue
        greens=veg_check(primary,xy,Z)
        green_med=float(np.median(greens)) if greens else None
        q=dict(foot=sh.to_geojson(p),elevation=top,n=int(high.sum()),agree2=nviews,excess_green=green_med,source='inferred',
             evidence='planar patch above neighbouring slopes, at least two primary views. No equipment class assigned.')
        if nviews<.75 and green_med is not None and green_med>.4:
            R.setdefault('blocked_relief',[]).append(dict(**q,reason='weak consistency and high green fraction across primary views'))
            continue
        boxes.append(q)
    return boxes
def faces(cuts,shape):
    lines=[shape.exterior,*list(shape.interiors),*cuts]
    group=sh.node(sh.MultiLineString(lines))
    out=[q for q in sh.get_parts(sh.polygonize(sh.get_parts(group)))if shape.contains(q.representative_point())]
    need(abs(sum(q.area for q in out)-shape.area)<.00005,'partition loss')
    return out

def top(P,W,R,base,features):
    s=Shell();cuts=structure.structure_lines(R)
    def height(xy):return structure.predict(R,xy)
    # Surface extension includes real thickness at the eave. Allow natural gable creases in both skins.
    shapes=[sh.from_geojson(b['foot'])for b in features]
    for q in faces(cuts+[p.exterior for p in shapes],P):
        p=q.representative_point()
        tag=10+int(structure.planes(R,np.array(p.coords)).argmin())
        i=next((j for j,b in enumerate(shapes) if b.contains(p)),None)
        if i is not None:
            tag=100+i
            z=features[i]['elevation']
            subdivide(s,lambda x:np.full(len(x),z),q,tag)
            a=np.array(sh.orient_polygons(q).exterior.coords)
            for j in range(len(a)-1):
                if sh.distance(sh.Point((a[j]+a[j+1])/2),shapes[i].exterior)>.00005:continue
                u,v=a[j:j+2];h,g=height(a[j:j+2])
                s.panel(np.r_[v,z],np.r_[u,z],np.r_[u,h],np.r_[v,g],tag)
        else:subdivide(s,height,q,tag)
    v,f,_=s.make();perim=edges(f)
    need(sh.contains(P.buffer(.00008),sh.points(v[perim[:,0],:2])).all(),'outer seam')
    # Evaluate the same analytic height at the double-precision seam before float32 welding.

    for q in faces(cuts,P):
        a=np.array(sh.orient_polygons(q).exterior.coords)
        for i in range(len(a)-1):
            if sh.distance(sh.Point((a[i]+a[i+1])/2),P.exterior)>.00001:continue
            u,v=a[i:i+2];h,g=height(a[i:i+2])
            s.panel(np.r_[v,g],np.r_[u,h],np.r_[u,h-.105],np.r_[v,g-.105],903)
    if not P.equals(W):
        area=P.difference(W)
        for ann in sh.get_parts(area):
            for q in faces(cuts,ann):s.face(q,lambda x:height(x)-.105,904,True)
    join_perimeter(s,W,W,base)
    return s.make()

def terrain(W):
    A=np.load('delivered_ground.npz');t=A['tri'].astype(float);bb=np.array(W.bounds).reshape(2,2)
    i=(t[:,:,:2].max(1)>=bb[0]-.01).all(1)&(t[:,:,:2].min(1)<=bb[1]+.01).all(1)
    t=t[i];src=A['source'][i]
    q=sh.polygons(t[:,:,:2]);which=sh.intersects(q,W.buffer(.0001))
    return t[which],src[which]
def compact_support(V,inv,W,eps):
    # Overlaying ground triangles and a long measured boundary produces several
    # numerical representations of the same knot. Resolve those in the plane
    # before sampling a single height, preserving every wall anchor.
    from scipy.spatial import cKDTree
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    tree=cKDTree(V);pairs=tree.query_pairs(eps,output_type='ndarray')
    if not len(pairs):return V,inv,0.
    count,group=connected_components(coo_matrix((np.ones(len(pairs)),pairs.T),shape=(len(V),len(V))),directed=False)
    cand=np.arange(len(V))
    _,first=np.unique(group,return_index=True)
    chosen=cand[first]
    refs=np.asarray(W.exterior.coords[:-1],float)
    dist,idx=tree.query(refs)
    need(max(dist)<1.e-7 and len(np.unique(group[idx]))==len(idx),'unsupported change to original wall boundary')
    chosen[group[idx]]=idx
    delta=np.linalg.norm(V-V[chosen[group]],axis=1)
    need(max(delta)<=eps*2.1,'spatial cluster spans distinct ground knots')
    return V[chosen],group[inv],float(max(delta))
def remesh_flips(v,f):
    # Rounding a skinny diagonal can move it outside its cell. Keep all external
    # vertices fixed and find a new planar triangulation of the one-ring cavity.
    def down(t):
        a=v[t].astype(float)
        return np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0])[:,2]<0
    bad=~down(f)
    if not bad.any():return f,0
    count=int(bad.sum())
    need(count<=max(6,len(f)//500),'widespread inverted floor')
    for _ in range(count):
        if down(f).all():break
        n=np.flatnonzero(~down(f))[0]
        # Try the smallest local replacement first, retaining every anchor on
        # the boundary. No movement of any knot or floor sample is allowed.
        candidate=np.flatnonzero(np.isin(f,f[n]).sum(1)>=2)
        possible=[np.array([n,j])for j in candidate if j!=n]+[candidate,np.flatnonzero(np.isin(f,f[n]).any(1))]
        repaired=False
        for ids in possible:
            if len(ids)<2:continue
            e=edges(f[ids]);nxt={int(i):int(j)for i,j in e}
            if len(nxt)!=len(e):continue
            seq=[int(e[0,0])]
            while nxt[seq[-1]]not in seq:seq.append(nxt[seq[-1]])
            if len(seq)!=len(e)or nxt[seq[-1]]!=seq[0]or len(np.unique(f[ids]))!=len(seq):continue
            q=sh.Polygon(v[seq,:2])
            if not q.is_valid or q.exterior.is_ccw:continue
            x=sh.get_coordinates(sh.orient_polygons(sh.get_parts(sh.constrained_delaunay_triangles(q)),exterior_cw=True)).reshape(-1,4,2)
            lookup={tuple(v[i,:2]):i for i in seq}
            h=np.array([[lookup[tuple(p)]for p in row[:3]]for row in x],dtype='i')
            if len(h)!=len(ids)or not down(h).all()or set(map(tuple,edges(h)))!=set(map(tuple,e)):continue
            f=f.copy();f[ids]=h;repaired=True;break
        need(repaired,'non-simple local floor patch')
    need(down(f).all(),'inverted floor survived')
    return f,count
def cap_ground(v,f,G):
    # On a clipped triangle the vertical difference between two planar faces is
    # affine. Its maximum occurs at an intersection polygon vertex. Correct only
    # those candidate floor vertices whose corresponding triangles would penetrate.
    if not len(G):return v,dict(corrected_vertices=0,max_correction_m=0.)
    T=v[f].astype(float);A=sh.polygons(T[:,:,:2]);B=sh.polygons(G[:,:,:2])
    u,w=sh.STRtree(B).query(A,predicate='intersects')
    xy,k=sh.get_coordinates(sh.intersection(A[u],B[w]),return_index=True)
    i=u[k];j=w[k]
    def z(t):
        a,b,c=t.transpose(1,0,2);n=np.cross(b-a,c-a)
        return a[:,2]-np.sum((xy-a[:,:2])*n[:,:2],axis=1)/n[:,2]
    difference=z(G[j])-z(T[i])
    need(np.all(np.isfinite(difference)),'ground heights unresolved')
    up=np.zeros(len(v));active=difference>=0.
    np.maximum.at(up,f[i[active]].ravel(),np.repeat(difference[active]+.0004,3))
    need(up.max()<.025,'terrain conflicts too large to attribute to local triangulation')
    out=v.copy();out[:,2]+=up
    return out,dict(corrected_vertices=int(active.any()and np.count_nonzero(up)),max_correction_m=float(up.max()))
def underside(W,cap,z0,merge_nearby=0.):
    G,src=terrain(W);points=sh.polygons(G[:,:,:2]);tree=sh.STRtree(points)
    lines=[p.exterior for p in points]
    patches=faces(lines,W) if lines else [W]
    floor=[]
    for q in patches:
        if q.area<1.e-11:continue
        t=sh.get_parts(sh.constrained_delaunay_triangles(q));tri=sh.get_coordinates(sh.orient_polygons(t,exterior_cw=True)).reshape(-1,4,2)[:,:3]
        floor.extend(tri)
    xy=np.array(floor).reshape(-1,2);V,inv=np.unique(xy,axis=0,return_inverse=True)
    displacement=0.
    if merge_nearby:V,inv,displacement=compact_support(V,inv,W,merge_nearby)
    z=np.full(len(V),-np.inf)
    if len(G):
        i,j=tree.query(sh.points(V),predicate='dwithin',distance=.00003)
        a,b,d=G[j].transpose(1,0,2);n=np.cross(b-a,d-a)
        need(min(abs(n[:,2]),default=1)>1.e-12,'invalid ground triangle')
        zz=a[:,2]-np.sum((V[i]-a[:,:2])*n[:,:2],axis=1)/n[:,2]
        np.maximum.at(z,i,zz)
    # Isolated unsupported patches use the old nominal base between adjacent supported edges.
    # Keep all ground faces. Offset the coincident preview floor by 0.4 mm for raster stability.
    z=np.where(np.isfinite(z),z+.0004,z0)
    need(z.max()+.05<cap,'under eave height')
    s=Shell()
    V3=np.c_[V,z].astype('f')
    tri=V3[inv.ravel()].reshape(-1,3,3)
    area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
    if any(area<=2.e-11):
        bad=tri[area<=2.e-11]
        need(np.all([len(np.unique(t,axis=0))<3 for t in bad]),'non-collapsed floor face')
        tri=tri[area>2.e-11]
    s.put(tri,1);vv,ff,_=s.make()
    if merge_nearby:
        ff,flips=remesh_flips(vv,ff)
        vv,clearance=cap_ground(vv,ff,G)
        z=vv[:,2].astype(float)
        need(z.max()+.05<cap,'local floor too high')
        s=Shell();s.put(vv[ff],1)
    E=edges(ff);nxt={j:i for i,j in E}
    need(len(nxt)==len(E),'floor not simple')
    ring=np.array(W.exterior.coords[:-1]);lookup={tuple(v[:2]):i for i,v in enumerate(vv)}
    loc=[lookup[tuple(p.astype('f'))]for p in ring]
    high=np.c_[ring,np.full(len(ring),cap)]
    mid=vv.copy();mid[:,2]=(cap+z.max())*.5
    for a,b in E:s.panel(vv[b],vv[a],mid[a],mid[b],2)
    seen=set()
    for i,b in enumerate(loc):
        a=loc[i-1]
        while a!=b:
            need(a not in seen,'floor visits');seen.add(a)
            j=nxt[a];s.put([mid[a],mid[j],high[i-1]],2);a=j
        s.put([high[i],high[i-1],mid[b]],2)
    need(len(seen)==len(E),'unsupported floor boundary')
    area=sh.area(sh.intersection(points,W)) if len(G) else np.zeros(0)
    report=dict(ground_support_m2={k:float(sum(area[src==i]))for k,i in [('observed',1),('inferred',2),('placeholder',4)]},missing_m2=W.area-area.sum(),
       min_z=z.min(),max_z=z.max(),old_nominal=z0,clearance_m=.0004)
    if merge_nearby:
        a=vv[ff].astype(float)
        projected=-np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0])[:,2]/2
        need(np.all(projected>0) and abs(projected.sum()-W.area)<.001*W.length,'projected floor changed')
        report.update(**clearance,retriangulated=flips,merge_distance_m=merge_nearby,max_corrected_m=displacement,projected_area_change_m2=projected.sum()-W.area)
    return s.make(),report

def propose(c,R,B,G,rows=None):
    P=sh.from_geojson(B['roof']);W=sh.from_geojson(B['wall'])
    q=faces(structure.structure_lines(R),P)
    h=float(structure.predict(R,sh.get_coordinates(q)).min()-.235)
    features=relief(c,R,P,G['raw'],rows);roof=top(P,W,R,h,features);wall,al=underside(W,h,c['base'])
    try:q=solid(wall,roof)
    except ValueError as exc:
        if str(exc)!='degenerate triangle':raise
        # Float32 floor coordinates can coincide on a terrain edge at two
        # adjacent z values. Rebuild that floor only, and re-run every guard.
        wall,al=underside(W,h,c['base'],merge_nearby=.0001)
        q=solid(wall,roof)
        al.update(reason='retry collapsed floor edge after serialization')
    T=np.vstack([v[f] for v,f,_ in [wall,roof]]).astype(float);g,src=terrain(W)
    ia,ib,a,b=checks.intersect(T,T,True)
    ix,jx,x,y=checks.intersect(T,g)if len(g) else ([],[],[],[])
    print(c['target'],'v/f',len(T),'boxes',len(features),'self',len(ia),'ground',len(ix),'support',al,flush=True)
    if len(ia):print('self',ia[:8],ib[:8],a[:1])
    if len(ix):print('ground',ix[:3],jx[:3],x[:1])
    need(len(ia)==0 and len(ix)==0,'candidate intersections')
    B.update(blocked_relief=R.get("blocked_relief",[]),roof_boxes=features,foundation=al,geometry=q,self_pairs=len(ia),ground_pairs=len(ix))
    return roof,wall,B
if __name__=='__main__':
    c,j,A=runtime();R=load('shape.json');B=load('outline.json');G=np.load('perimeter.npz')
    roof,wall,B=propose(c,R,B,G)
    save('proposal.json',B);np.savez_compressed('proposal.npz',roof_v=roof[0],roof_f=roof[1],roof_tag=roof[2],wall_v=wall[0],wall_f=wall[1],wall_tag=wall[2])
