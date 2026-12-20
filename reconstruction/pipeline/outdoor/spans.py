"""Recover broad connected structures as physically observable roof sections, without per-flight switches."""
from plateaus import *
from builders import objects,mesh_v5p
import shapely as sh
from shapely.geometry import Polygon
from scipy.spatial import cKDTree
def centres(mask):
    return (np.column_stack(np.where(mask)[::-1])+.5)*.5
def cells(poly,shape):
    out=np.zeros(shape,bool)
    if poly.is_empty:return out
    xmin,ymin,xmax,ymax=poly.bounds
    Y=slice(max(0,int(ymin*2)),min(shape[0],int(ymax*2)+1))
    X=slice(max(0,int(xmin*2)),min(shape[1],int(xmax*2)+1))
    y,x=np.ogrid[Y,X]
    out[Y,X]=sh.contains_xy(poly,x*.5+.25,y*.5+.25)
    return out
def dominant(mask):
    # A trimmed bounding box in the direction supported by the rectangular core.
    er=nd.binary_opening(mask,disk(3))
    if er.sum()<mask.sum()*.57:er=mask
    pts=centres(er)
    if len(pts)<30:return
    rect=cv2.minAreaRect(pts.astype('f'))
    edge=cv2.boxPoints(rect)[1]-cv2.boxPoints(rect)[0]
    angle=np.arctan2(edge[1],edge[0])
    # The angular search is local to the point distribution, never an atlas bearing.
    candidates=[]
    for t in np.radians(np.linspace(-4,4,25))+angle:
        c,s=np.cos(t),np.sin(t);R=np.array([[c,-s],[s,c]])
        xy=pts@R
        (x,y),(X,Y)=np.percentile(xy,[.35,99.65],axis=0)
        a=(X-x)*(Y-y)
        candidates.append((a,R,x-.37,y-.37,X+.37,Y+.37))
    _,R,x,y,X,Y=min(candidates,key=lambda v:v[0])
    return Polygon(np.array([[x,y],[X,y],[X,Y],[x,Y]])@R.T)
def largest(poly):
    return max(objects.multis(poly),key=lambda v:v.area,default=None)
def choose_shape(match,mask,danger,proposed,domain):
    # Preserve penetrations from observed ground even if roof elevation data are sparse.
    fill=close_holes(match,3)
    holes=nd.binary_fill_holes(fill)&~fill
    fill|=holes&~keep(holes,96)&~danger
    proposals=[]
    box=dominant(match)
    if box is not None:proposals.append(('box',box))
    for v in objects.ringmask(fill,.68):
        if v.area>=min(30.,.15*match.sum()):proposals.append(('boundary',v))
    best=None
    for name,p in proposals:
        p=largest(p.intersection(domain).difference(proposed.buffer(.02,join_style='mitre')))
        if not p or p.area<48 or not p.is_valid:continue
        p=sh.set_precision(p,.01).simplify(.06,preserve_topology=True)
        if p.geom_type!='Polygon' or not p.is_valid:continue
        inside=cells(p,mask.shape)
        intrusion=danger&inside
        if intrusion.sum()>max(24,.025*inside.sum()):continue
        if intrusion.any() and name=='box' and len(p.exterior.coords)==5 and not p.interiors:
            # Trim just the implicated sides of a rectangular solution, retaining straight walls.
            xy=centres(intrusion)
            edge=np.diff(np.array(p.exterior.coords),axis=0)[0]
            u=edge/np.linalg.norm(edge);R=np.c_[u,[-u[1],u[0]]]
            box=np.array(p.exterior.coords)@R
            base=box.min(0);top=box.max(0)
            for pt in xy@R:
                if not (np.all(pt>base) and np.all(pt<top)):continue
                side=np.argmin(np.r_[pt-base,top-pt])
                if side<2:base[side]=pt[side]+.05
                else:top[side-2]=pt[side-2]-.05
            if (top-base).min()<3:continue
            v=Polygon(np.array(sh.box(*base,*top).exterior.coords)@R.T)
            p=sh.set_precision(v,.01)
            inside=cells(p,mask.shape)
            intrusion=inside&danger
        if intrusion.any():
            xy=centres(intrusion)
            cut=sh.union_all(sh.box(xy[:,0]-.30,xy[:,1]-.30,xy[:,0]+.30,xy[:,1]+.30))
            p=largest(p.difference(cut.buffer(.055,join_style='mitre')))
            if p is None or p.area<48:continue
            p=sh.set_precision(p,.01).simplify(.025)
            inside=cells(p,mask.shape)
        if not p.is_valid or p.geom_type!='Polygon' or not inside.any() or (inside&danger).any():continue
        ratio=(mask&inside).sum()/inside.sum()
        coverage=(inside&match).sum()/max(1,match.sum())
        if ratio<.73 or coverage<.70 or p.intersection(proposed).area>1.e-6:continue
        if 2*p.area/p.length<2.45:continue
        cost=1.6*coverage+ratio-.002*min(36,len(p.exterior.coords))+.045*(name=='box')
        if best is None or cost>best[0]:best=(cost,p,inside,dict(shape=name,occupied=ratio,core_coverage=coverage))
    return best
def volume(poly,zbase,p):
    v=ridge.prism(poly,zbase,p) if p else mesh_v5p.level_mesh(poly,1.)
    return v.is_watertight and v.is_winding_consistent and v.volume>0 and v.area_faces.min()>1.e-6
def generate(region,normal,uid,z,m,wet,prior,obs):
    roi=region['roof'];areas=region['area'];shape=z.shape
    heights=profile(z,normal);scale=z-heights
    measured=obs&(scale<1.4)&np.isfinite(z)
    low=measured.copy()
    danger=low|wet
    # A second, stricter pass separates adjacent sections that have a real vertical break.
    parts=ridge.sheets(z,roi,.38);rows=[]
    for j in components(parts,224):
        use=parts==j
        if nd.distance_transform_edt(use).max()<5.:continue
        if np.mean(m[...,0][use]>.25)<.43:continue
        rows.append((j,use.sum()))
    ranking=sorted(rows,key=lambda t:(-t[1],t[0]))
    if not ranking:return [],dict(reason='no stable segments')
    old=sh.union_all([sh.from_geojson(t['polygon']) for t in prior if t['status']!='candidate'])
    prev=cells(old,shape)
    valid=roi&(m[...,0]>=.25)&(m[...,2]<.45)
    initial=(prev&valid).sum()/max(1,valid.sum())
    log0=dict(original_cover=initial,support=int(valid.sum()),segments=len(ranking),parts=[],accepted=False)
    # If the original assembly already contains a complete, well-grounded structure, preserve it.
    if initial>.90 and (obs&valid).sum()<.02*valid.sum():log0.update(reason='effective original');return [],log0
    domain=sh.box(0.,0.,shape[1]*.5,shape[0]*.5)
    selected=sh.Polygon();res=[]
    for j,N in ranking:
        strong=parts==j
        proposal=choose_shape(strong,areas,danger,selected,domain)
        if proposal is None:continue
        _,poly,built,report=proposal
        keepcells=strong&built
        if keepcells.sum()<168:continue
        pts=centres(keepcells);zz=z[keepcells]
        floor=heights[built];bottom=float(np.percentile(floor,8))-.09
        top=quant(zz,68)
        if top-bottom<2.60 or top-bottom>115:continue
        axis=ridge.fit_ridge(poly,pts,zz,bottom)
        try:ok=volume(poly,bottom,axis)
        except (ValueError,AssertionError):ok=False
        if not ok:continue
        inside1=measured&built
        if inside1.sum()>max(4,.0025*built.sum()):continue
        h85=quant(abs(zz-np.median(zz)),85)
        clipped=bool(built[[0,-1]].any() or built[:,[0,-1]].any())
        ring=dilation(built,5)&~built&measured
        level=axis['peak'] if axis else top
        # Adjacent roof segments may form the same building. Delineation is a hypothesis.
        new=dict(cls='building',center=list(poly.centroid.coords[0]),polygon=sh.to_geojson(poly),top=float(level),bottom=bottom,area=float(poly.area),n=int(keepcells.sum()),
                status='review',clipped=clipped,score=float(m[...,0][keepcells].mean()),under_ground_fraction=float(inside1.sum()/built.sum()),
                flat=float((abs(zz-top)<1.75).mean()),extras=[],roof_form='ridge' if axis else 'level',ridge=axis,
                review='roof section supported, structural separation and attributes unverified',
                existence_rule='connected raised section, external floor, vertical wall bands, repeated images',support_group=int(uid))
        res.append(new)
        report.update(sheet=int(j),count=int(N),ground_ring=int(ring.sum()),observed_inside=int(inside1.sum()),top=float(level),spread85=h85,area=float(poly.area),footprint=sh.to_geojson(poly))
        log0['parts'].append(report)
        selected=selected.union(poly)
    if not res:log0.update(reason='insufficient accepted sections');return [],log0
    footprint=cells(selected,z.shape)
    after=float((footprint&valid).sum()/max(1,valid.sum()))
    log0.update(new_cover=after,low_pixels=int((footprint&low).sum()),inside=int((footprint&measured).sum()))
    if (footprint&danger).any() or (objects.raster(selected,z.shape)&wet).any():
        log0.update(reason='ground or water conflict');return [],log0
    if after<.82 or (after<initial-.01) or (after-initial<.065 and (obs&valid).sum()<.04*valid.sum()):
        log0.update(reason='insufficient improvement');return [],log0
    log0.update(accepted=True)
    return res,log0
def assess(root):
    out=root/'assembly'
    d,p,a=[arrays(out/(n+'.npz'))for n in ['grid','plane','land']]
    old=load(out/'buildings.json');points=np.load(root/'geometry/points.npy',mmap_mode='r')
    origin=np.array(load(root/'geometry/extent.json')['bounds'])[[0,2]]
    records,data=plan(d,p,a,points,origin)
    m=np.maximum(d['vote'],d['aux']/255.)
    approved=[];records_out=[]
    for (item,normal),uid in records:
        b,log0=generate(item,normal,uid,p['z'],m,(a['w']>0)|a['ambig'],old,measured_floor(a))
        log0.update(region=uid)
        if b:approved.append((b,item,normal))
        records_out.append(log0)
    data['partition']=records_out
    return approved,data
if __name__=='__main__':
    root=path_for(*sys.argv[1:3]);choice,data=assess(root)
    for q in data['partition']:
        for t in q.get('parts',[]):
            t.pop('footprint')
            print(t)
        print({k:v for k,v in q.items()if k!='parts'})
    print(len(choice))
