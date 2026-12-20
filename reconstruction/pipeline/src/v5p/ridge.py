"""Discover low roof sheets by local 3D adjacency. No site names, landmarks or labels."""
from basis import *
from objects import data, raster, multis, ringmask, grow, close
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from roof import frame_at
from shapely.ops import split as split_polygon
import trimesh

def sheets(z,valid,limit=.68):
    # neighbour edges only; holes and height steps break a sheet
    yi,xi=np.where(valid)
    idx=np.full(valid.shape,-1,'i');idx[yi,xi]=np.arange(len(yi))
    pairs=[];depth=z[valid]
    for dy,dx in [(0,1),(1,0)]:
        a=idx[:idx.shape[0]-dy,:idx.shape[1]-dx];b=idx[dy:,dx:]
        use=(a>=0)&(b>=0)
        left,right=a[use],b[use]
        ok=np.abs(depth[left]-depth[right])<=limit
        pairs.append(np.c_[left[ok],right[ok]])
    i,j=np.vstack(pairs).T
    graph=coo_matrix((np.ones(len(i),'u1'),(i,j)),shape=[len(yi)]*2).tocsr()
    k,ids=connected_components(graph,directed=False)
    labels=np.zeros_like(idx); labels[valid]=ids+1
    return labels

def groups(s,g,p,a,m,exclude):
    rgb=g['rgb'].astype(float);green=(rgb[:,:,1]>rgb[:,:,0]*1.02)&(rgb[:,:,1]>rgb[:,:,2]*1.12)
    z=a['z'];solid=(a['w']==0)&~a['ambig']&p['good']
    ok=solid&(a['r']>2.55)&(a['r']<14)&(m[:,:,0]>=.46)&~(green|(m[:,:,2]>.45))&~grow(exclude,2)
    # Retain physically connected interiors, then restore a thin eave.
    # Local smoothness, then geodesic recovery. Avoid bridging height bands via MVS wall points.
    smooth=ok.copy()
    inlier=np.zeros_like(z, dtype='i')
    for dy,dx in [(1,0),(0,1),(-1,0),(0,-1)]:
        side=np.roll(z,(dy,dx),axis=(0,1))
        inlier+=np.roll(ok,(dy,dx),axis=(0,1))&(abs(z-side)<.52)
    smooth&=(inlier>=4)
    ids=sheets(z,ndi.binary_opening(smooth,disk(1)))
    for _ in range(3):
        take=np.zeros_like(ids)
        cost=np.full_like(z,np.inf)
        for dy,dx in [(1,0),(0,1),(-1,0),(0,-1)]:
            side=np.roll(z,(dy,dx),axis=(0,1));id2=np.roll(ids,(dy,dx),axis=(0,1))
            if dy:id2[0 if dy==1 else -1]=0
            else:id2[:,0 if dx==1 else -1]=0
            diff=abs(side-z);sel=(id2>0)&(ids==0)&(diff<.68)&(diff<cost)&ok
            take[sel]=id2[sel];cost[sel]=diff[sel]
        ids+=take
    for j in np.flatnonzero(np.bincount(ids.ravel())[1:]>=55)+1:
        mask=ids==j;xy=cellxy(mask,np.zeros(2))
        hull=sh.MultiPoint(xy).convex_hull
        rect=hull.minimum_rotated_rectangle.buffer(.255,join_style='mitre')
        ratio=len(xy)*.25/rect.area
        if 2*rect.area/max(rect.length,1)<1.22:continue
        yield mask,xy,rect,ratio


def prism(p,base,ridge):
    n=np.asarray(ridge['normal'])
    pt=np.asarray(p.centroid.coords[0]);p0=pt+(ridge['offset']-pt@n)*n
    tangent=np.array([n[1],-n[0]])
    parts=split_polygon(sh.orient_polygons(p),sh.LineString([p0-500*tangent,p0+500*tangent]))
    assert len(parts.geoms)==2
    vertices=[]; ids={};faces=[];boundary={}
    def add(x):
        xy=tuple(np.round(x,5))
        if xy not in ids:
            z=ridge['peak']-ridge['slope']*abs(np.dot(n,xy)-ridge['offset'])-base
            assert z>=1.5
            ids[xy]=len(vertices)
            vertices.extend([[*xy,z],[*xy,0.]])
        return ids[xy]
    for v in parts.geoms:
        assert v.area>.45
        V,T=trimesh.creation.triangulate_polygon(sh.orient_polygons(v),engine='earcut')
        ix=np.array([add(q) for q in V])
        for tri in ix[T]:
            a,b,c=tri
            faces.extend([[a,b,c],[c+1,b+1,a+1]])
            for i,j in [(a,b),(b,c),(c,a)]:
                edge=tuple(sorted([i,j]))
                if edge in boundary:del boundary[edge]
                else:boundary[edge]=(i,j)
    for i,j in boundary.values():
        faces.extend([[j,i,i+1],[j,i+1,j+1]])
    mesh=trimesh.Trimesh(vertices=vertices,faces=faces,process=False)
    assert mesh.is_watertight and mesh.is_winding_consistent and mesh.volume>0
    assert mesh.area_faces.min()>.00003
    return mesh

def fit_ridge(poly,xy,z,base):
    # Regress an absolute-value profile along the two OBB axes.
    # Reject one-sided, shallow, too-long or poorly constrained solutions.
    if len(z)<96 or len(poly.interiors) or np.ptp(z)<.9:return
    B=frame_at(poly)
    ref=np.median(abs(z-np.median(z)))
    if ref<.22:return
    valid=[]
    for ang in np.radians([0.,-4.,4.,-8.,8.]):
        cs,sn=np.cos(ang),np.sin(ang)
        for normal in (B@np.array([[cs,-sn],[sn,cs]])).T:
            x=xy@normal;lo,hi=np.percentile(x,[2,98])
            if hi-lo<3.1 or hi-lo>20:continue
            for off in np.linspace(.34,.66,13):
                c=lo+off*(hi-lo)
                X=-abs(x-c)
                med=X.mean();bar=z.mean()
                slope=(z-bar)@(X-med)/max(1.e-6,(X-med)@(X-med));h=np.median(z-X*slope)
                if not .16<slope<.89:continue
                dif=abs(X*slope+h-z);ok=dif<.43
                if ok.mean()<.64 or min(np.sum(ok&(x<c)),np.sum(ok&(x>c)))<len(x)*.20:continue
                a=X[ok];b=z[ok];slope=(b-b.mean())@(a-a.mean())/max(1.e-6,(a-a.mean())@(a-a.mean()))
                h=np.median(b-a*slope)
                if not .17<slope<.92:continue
                error=abs(X*slope+h-z);mae=np.median(error);rate=float((error<.46).mean())
                if mae>.29 or mae>ref*.62 or rate<.72:continue
                eaves=h-slope*abs(np.array(poly.exterior.coords)@normal-c)
                if eaves.min()<base+1.65 or h-eaves.min()<.75:continue
                valid.append((mae+.45*(1.-rate)+abs(off-.5)*.14+abs(ang)*.12,
                              dict(normal=normal,offset=c,slope=slope,peak=h,flat_median_m=ref,median_m=mae,within46=rate,n=len(x))))
    if valid:
        q=min(valid,key=lambda pair:pair[0])[1]
        try:prism(poly,base,q)
        except (AssertionError,ValueError):return
        return q

def build(s):
    g,p,a=inputs(s);m=data(s)[2];out=target(s)
    H,W=a['src'].shape;z=a['z']
    initial=load(baseline(s)/'buildings.json');outlines={q['id']:sh.from_geojson(q['polygon']) for q in initial}
    kept=[];taken=sh.Polygon();bounds=sh.box(0.,0.,W*.5,H*.5)
    records=[];nextnum=len(initial)+1
    coords=np.stack([t*.5+.25 for t in np.indices((H,W))[::-1]],axis=2)
    clear=(a['src']==1)&(a['r']<.75)
    low=coords[clear]
    def intrusion(poly):
        return np.count_nonzero(sh.contains_xy(poly,*low.T))
    # Plane and roof metrics are calculated at cell centres. Raster dilation is kept separately.

    for q in initial:
        poly=outlines[q['id']];inside=sh.contains_xy(poly,coords[:,:,0],coords[:,:,1])
        valid=inside&p['good']&(m[:,:,0]>.45)&(a['r']>2.6)
        if q['top']-q['bottom']>=14 or (q['status']!='candidate' and q['flat']>=.8 and valid.sum()>=45 and np.ptp(np.percentile(z[valid],[10,90]))<1.45):
            kept.append(q);taken=taken.union(poly)
    mask=raster(taken,(H,W))
    proposals=sorted(groups(s,g,p,a,m,mask),key=lambda v:-np.median(z[v[0]]))
    for w,xy,box,ratio in proposals:
        if w.sum()<72 or ratio<.34:continue
        pts=z[w];sem=m[:,:,0][w].mean();zz=np.percentile(pts,78);confidence=(g['agree'][w]>=2)|(g['num'][w]>=2)
        if sem<.55 or confidence.mean()<.6:continue
        # Remove lone corner outliers before constructing a regular footprint.
        pp=ringmask(close(w,1),.42)
        if not pp:continue
        shell=max(pp,key=lambda p:p.area)
        def cost(poly):
            occupied=int(sh.contains_xy(poly,xy[:,0],xy[:,1]).sum())
            void=max(0.,poly.area*4-occupied)
            return (occupied-.42*void-8*intrusion(poly)-len(poly.exterior.coords)*1.3)
        candidates=[shell]
        if ratio>.65:candidates.append(box)
        # A hedge or lane beside a rectangular house must not be filled in as a wall.
        for raw in list(candidates):
            if intrusion(raw)>1:
                inner=raw.buffer(-.19,join_style='mitre')
                if inner.geom_type=='Polygon' and not inner.is_empty:candidates.append(inner)
        poly=max(candidates,key=cost)
        poly=poly.intersection(bounds).difference(taken.buffer(.025,join_style='mitre'))
        poly=max(multis(poly),key=lambda p:p.area,default=None)
        if poly is None or poly.area<17:continue
        poly=sh.set_precision(poly,.01).simplify(.13)
        if poly.geom_type!='Polygon' or not poly.is_valid or poly.area<17 or 2*poly.area/max(poly.length,1)<1.24:continue
        mm=raster(poly,(H,W))
        if (mm&(a['w']>0)).any():continue
        inside=(mm&(a['src']==1)&(a['r']<.75)).sum()/max(1,mm.sum())
        if inside>.12:continue
        sel=sh.contains_xy(poly,xy[:,0],xy[:,1])
        area_hit=sel.sum()/(4*poly.area)
        if area_hit<.51 or sel.sum()<55:continue
        if intrusion(poly)>max(5,poly.area*.08):
            # subtract connected, actually low ground patches at the affected edges only
            q=low[sh.contains_xy(poly,*low.T)]
            dents=sh.union_all(sh.box(q[:,0]-.27,q[:,1]-.27,q[:,0]+.27,q[:,1]+.27)).buffer(.22,join_style='mitre')
            clean=max(multis(poly.difference(dents).simplify(.29)),key=lambda p:p.area,default=None)
            if clean is not None and clean.area>=.83*poly.area and clean.area>=17 and clean.is_valid:
                poly=clean;mm=raster(poly,(H,W));sel=sh.contains_xy(poly,xy[:,0],xy[:,1])
                if sel.sum()<55:continue
        if intrusion(poly)>max(6,poly.area*.12):continue
        ring=grow(mm,5)&~mm&(a['src']==1)
        shore=a['dtm'][ring] if ring.sum()>=8 else a['dtm'][mm]
        basez=float(np.percentile(shore,17))-.1
        if not 2.5<zz-basez<14:continue
        ridge=fit_ridge(poly,xy[sel],pts[sel],basez)
        flat=(abs(pts-zz)<1.75).mean()
        if flat<.62 and not ridge:continue
        clipped=mm[[0,-1]].any() or mm[:,[0,-1]].any()
        status='review'
        if sem<.63 or area_hit<.57 or (poly.area<26 and ratio<.60):status='candidate'
        elif not clipped and ring.sum()>20 and area_hit>.74 and sem>.8 and (ridge or flat>=.9) and inside<.05:status='main'
        oldref=sorted([(poly.intersection(v).area/poly.area,k) for k,v in outlines.items() if poly.intersects(v)],reverse=True)
        refs=[k for f,k in oldref if f>.09]
        # Versioned identifiers are never silently reused for a changed footprint.
        key='B%03d'%nextnum;nextnum+=1
        q=dict(id=key,cls='building',polygon=sh.to_geojson(poly),center=list(poly.centroid.coords[0]),top=ridge['peak'] if ridge else zz,bottom=basez,
               extras=[],area=poly.area,score=sem,flat=flat,n=int(sel.sum()),status=status,clipped=bool(clipped),review='roof extent or support' if status!='main' else '',
               under_ground_fraction=inside,prior_intersections=refs,roof_form='ridge' if ridge else 'level',ridge=ridge)
        kept.append(q);taken=taken.union(poly)
        records.append(dict(id=key,overlap=refs,ratio=ratio,area_hit=area_hit,plane=ridge))
    accepted=[q for q in kept if q['status']!='candidate']
    previous=[q for q in initial if q['status']!='candidate']
    def panels(qs):
        color=g['rgb'].copy()
        for q in qs:
            poly=sh.from_geojson(q['polygon'])
            line=np.rint(np.array(poly.exterior.coords)*2).astype('i')
            cv2.polylines(color,[line],True,(65,240,240) if q.get('ridge') else (255,85,64),1)
        return color
    img(out/'roof_check.png',np.concatenate([panels(previous),panels(accepted)],0))
    old=sh.union_all([sh.from_geojson(q['polygon']) for q in previous])
    new=sh.union_all([sh.from_geojson(q['polygon']) for q in accepted])
    prev=raster(old,(H,W));now=raster(new,(H,W))
    high=p['good']&(m[:,:,0]>.55)&(a['r']>2.8)
    checklow=(a['src']==1)&(a['r']<.75)
    def counts(A):
        return dict(high_inside=int((A&high).sum()),ground_inside=int((A&checklow).sum()),high_total=int(high.sum()),footprint=int(A.sum()))
    summary=dict(old=counts(prev),new=counts(now),kept=len(kept)-len(records),ridges=sum(bool(q.get('ridge')) for q in accepted))
    print(s,len(accepted),summary,flush=True)
    save(out/'roof_check.json',dict(**summary,changes=records));save(out/'buildings.raw.json',kept)
    np.save(out/'built.raw.npy',raster(taken,(H,W)))

if __name__=='__main__':
    for s in get_sites():build(s)
