"""Stitch measured roof planes as editable polygonal cells, with exact paired
risers on discontinuities and eave seams even at mid-wall intersections."""
from foundation import *
from collections import defaultdict
from meshcraft import Shell,solid,edges
from plane_mesh import join_perimeter
from rhythm import local,back
import patchwork
from join_policy import self_count,tri
from hypothesis import underside
from scipy.spatial import cKDTree

def partition(Q,field):
    P=sh.Polygon(local(field.T,sh.get_coordinates(Q)))
    pm=sh.intersection(field.polys,P)
    need(sh.coverage_is_valid(pm)and abs(sh.area(pm).sum()-Q.area)<1e-5,'invalid pitch cells')
    # Empty training supports produce a GEOMETRYCOLLECTION EMPTY in GEOS.
    # Retain the label index and all non-empty areas, including small wings.
    live=np.flatnonzero(~sh.is_empty(pm))
    pm[live]=sh.coverage_simplify(pm[live],.018,simplify_boundary=False)
    # Different intersections at one theoretical roof knot can differ by
    # a few ULP. Use the native coordinate precision prior to topology creation.
    def snap(xy):
        return local(field.T,back(field.T,xy).astype('f').astype(float))
    pm=sh.transform(pm,snap)
    pm=sh.make_valid(pm,method="structure",keep_collapsed=False)
    need(sh.coverage_is_valid(pm),'noding change after precision conversion')
    need(abs(sh.area(pm).sum()-Q.area)<max(.002,Q.area*1.e-5),'float32 area drift')
    out=[]
    for label,g in enumerate(pm):
        for poly in sh.get_parts(g):
            if poly.is_empty or poly.area<1.e-12:continue
            poly=sh.remove_repeated_points(poly)
            need(poly.geom_type=='Polygon' and poly.is_valid,'unusable cell')
            out.append((label,sh.orient_polygons(poly)))
    return out
def _stitched(Q,field,wallshape=None,repair=False,shoulder=None):
    # Numerical double intersections within 2 mm meet at a single seam.
    # Both end-point decisions and the riser ordering must use the same tolerance.
    seam_eps=.002
    patches=partition(Q,field)
    xy=[];keys={}
    def vertex(a):
        key=tuple(a)
        if key not in keys:keys[key]=len(keys);xy.append(np.array(a))
        return keys[key]
    cells=[];links=defaultdict(list);z={}
    for label,q in patches:
        rings=[]
        for ring in [q.exterior,*list(q.interiors)]:
            ix=[vertex(a)for a in sh.get_coordinates(ring)[:-1]]
            ix=[n for i,n in enumerate(ix)if ix[i-1]!=n]
            if len(ix)<3:continue
            rings.append(ix)
            for a,b in zip(ix,ix[1:]+ix[:1]):links[tuple(sorted([a,b]))].append((a,b,label))
        cells.append((label,rings))
    def elev(label,k):return float(np.r_[xy[k],1.]@field.planes[label])
    # If two observed planes cross inside a shared edge, split both sides at
    # that exact intersection before triangulating the vertical portions.
    # Only a four-way junction can have two overlapping vertical risers.
    # At ordinary triple points, preserve distinct elevations down to float
    # precision. Otherwise a 2 mm tie can twist a slender transition triangle.
    incident=defaultdict(set)
    for (a,b),users in links.items():
        for i,j,l in users:incident[i].add(l);incident[j].add(l)
    def tolerance(k):return seam_eps if (repair or len(incident[k])>=4) else .00008
    inserted={};segments=[]
    for (a,b),users in links.items():
        need(len(users)in (1,2),'junction degree')
        if len(users)==2:
            u,v=[r[2] for r in users]
            da=elev(u,a)-elev(v,a);db=elev(u,b)-elev(v,b)
            if da*db<0 and abs(da)>tolerance(a) and abs(db)>tolerance(b):
                t=da/(da-db);p=vertex((1-t)*xy[a]+t*xy[b])
                inserted[a,b]=inserted[b,a]=p
    new=defaultdict(list);records=[];tops=defaultdict(dict)
    for label,rings in cells:
        paths=[]
        for ids in rings:
            ix=[]
            for a,b in zip(ids,ids[1:]+ids[:1]):
                ix.append(a)
                if (a,b)in inserted:ix.append(inserted[a,b])
            for a,b in zip(ix,ix[1:]+ix[:1]):
                new[tuple(sorted([a,b]))].append((a,b,label))
                tops[a][label]=elev(label,a)
            paths.append(ix)
        records.append((label,paths))
    xy=np.array(xy);worldxy=back(field.T,xy).astype('f').astype(float)
    need(len(np.unique(worldxy,axis=0))==len(xy),'float32 eave vertex collision')
    base=min(min(m.values())for m in tops.values())-.18
    boundary=set(i for e,u in new.items()if len(u)==1 for i in e)
    if shoulder is not None:base=shoulder
    heights={}
    for k,entries in tops.items():
        h=[];chosen={}
        for label,y in sorted(entries.items(),key=lambda v:v[1]):
            if not h or abs(y-h[-1])>tolerance(k):h.append(float(np.float32(y)))
            chosen[label]=h[-1]
        if k in boundary:
            elevation=base(worldxy[k:k+1])[0] if callable(base) else base
            chosen[-1]=float(np.float32(elevation+.08))
            need(chosen[-1]<h[0]-.025,'insufficient shoulder')
            h.insert(0,chosen[-1])
        heights[k]=h
        for label,y in chosen.items():z[k,label]=y
    S=Shell()
    def coord(i,j):return np.r_[worldxy[i],z[i,j]]
    for label,rings in records:
        g=sh.Polygon(xy[rings[0]],[xy[a]for a in rings[1:]])
        poly=sh.orient_polygons(sh.get_parts(sh.constrained_delaunay_triangles(g)))
        flat=[keys[tuple(w)]for w in sh.get_coordinates(poly)]
        ix=np.reshape(flat,(-1,4))[:,:3].ravel()
        t=np.column_stack([worldxy[ix],[z[i,label]for i in ix]]).reshape(-1,3,3)
        need(upward(t).all(),'degenerate or reversed pitch after serialization')
        S.put(t,10+label)
    # A vertical panel may meet many neighbouring levels at an end point.
    # Subdivide its two borders at every shared level to avoid open T seams.
    for e,users in new.items():
        a,b,l=users[0];r=users[1][2]if len(users)==2 else -1
        need(len(users)<3 and (len(users)==1 or users[1][:2]==(b,a)),'non-oriented intersection')
        if z[a,l]==z[a,r] and z[b,l]==z[b,r]:continue
        if z[a,l]+z[b,l]<z[a,r]+z[b,r]:a,b,l,r=b,a,r,l
        need(z[a,l]>=z[a,r]and z[b,l]>=z[b,r],'crossing edge')
        A=[np.r_[worldxy[a],q]for q in heights[a]if z[a,r]<=q<=z[a,l]]
        B=[np.r_[worldxy[b],q]for q in heights[b]if z[b,r]<=q<=z[b,l]]
        for hi,lo in zip(A[1:],A[:-1]):S.put([B[-1],hi,lo],900)
        for lo,hi in zip(B[:-1],B[1:]):S.put([A[0],lo,hi],900)
    join_perimeter(S,Q,Q if wallshape is None else wallshape,base)
    return S.make(),base,dict(vertices=len(xy),cells=len(records),inserted=len(inserted)//2,
        planes=field.planes,T=field.T,partition=[dict(segment=10+l,rings=[worldxy[v]for v in ids])for l,ids in records])
def model(Q,field,wallshape=None,shoulder=None):
    try:roof,base,info=_stitched(Q,field,wallshape,False,shoulder)
    except ValueError as exc:
        if str(exc)!='nonmanifold boundary':raise
        roof,base,info=_stitched(Q,field,wallshape,True,shoulder)
        info['join_repair']='duplicate vertical edge; consolidate meetings within 2 mm on the same support'
    return roof,base,info
def solid_unit(c,Q,field,W=None):
    W=Q if W is None else W
    roof,base,info=model(Q,field,W)
    need(base>c['base']+1.4,'wall clearance')
    wall,source=underside(W,base,c['base'],merge_nearby=.0001)
    report=solid(wall,roof)
    need(not self_count(np.vstack([tri(wall),tri(roof)])),'crossed surfaces')
    return roof,wall,info,report,source
