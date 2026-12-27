"""Conform a polygon partition to the registered eave, with a clean air-side roof and underside."""
from foundation import *
from meshcraft import Shell,edges
from structure import planes,predict,structure_lines
def subdivide(s,surf,q,tag):
    # Use one editable interior handle per triangle, without changing the measured plane.
    for poly in sh.get_parts(q):
        need(poly.is_valid and poly.area>0,'empty patch')
        t=sh.get_parts(sh.constrained_delaunay_triangles(poly))
        tri=sh.get_coordinates(sh.orient_polygons(t)).reshape(-1,4,2)[:,:3]
        c=tri.mean(1);xy=np.vstack([tri.reshape(-1,2),c]);xyz=np.c_[xy,surf(xy)]
        v=xyz[:len(tri)*3].reshape(-1,3,3);w=xyz[-len(tri):]
        triangles=[np.stack([v[:,i-1],v[:,i],w],axis=1) for i in range(3)]
        def orient(a):
            a=a.astype('f').astype(float)
            return np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0])[:,2]
        ok=np.min([orient(t)for t in triangles],axis=0)>2.1e-11
        # A submillimetre boundary may not admit a new float32 interior point.
        if (~ok).any():s.put(v[~ok],tag)
        for tri in triangles:s.put(tri[ok],tag)
def join_perimeter(s,P,W,zbase):
    # The top ring can have more break points than the immutable lower ring.
    V,F,_=s.make()
    E=edges(F)
    nxt={i:j for i,j in E};need(len(E)==len(nxt)>0,'upper loop')
    ring=np.array(P.exterior.coords[:-1])
    # A vertical fascia has upper and lower vertices at the same XY. Only the
    # unpaired boundary is available for sewing, regardless of vertex sort order.
    lookup={tuple(V[i,:2]):i for i in nxt}
    need(len(lookup)==len(nxt),'stacked vertices on open roof loop')
    anchors=[lookup[tuple(p.astype('f'))]for p in ring]
    def height(x):
        return zbase(x) if callable(zbase) else np.full(len(x),zbase)
    base=np.c_[ring,height(ring)]
    margin=V[:,2]-height(V[:,:2])
    # The shoulder exists only on the perimeter. Its continuation within the solid
    # is not a surface. Test every boundary vertex including all roof breaks.
    need(np.all(margin>.03) if not callable(zbase) else np.all(margin[np.unique(E)]>.03),'eave height')
    visited=[]
    # Breaks in roof slope cannot be bridged by one long diagonal. A second perimeter
    # at constant height isolates every vertical segment before changing vertex count.
    M=V.copy();M[:,2]=height(V[:,:2])+.025
    for a,b in E:s.panel(V[b],V[a],M[a],M[b],900)
    for i,y in enumerate(anchors):
        x=anchors[i-1];start=x
        # Fan from the preceding wall vertex to the finely segmented top edge.
        while x!=y:
            b=nxt[x]
            need(x not in visited,'multiply visited eave')
            visited.append(x)
            s.put([M[b],M[x],base[i-1]],900)
            x=b
        s.put([base[i-1],base[i],M[y]],900)
    need(len(visited)==len(nxt),'unmatched outside boundary')
    if not P.equals(W):
        s.face(P.difference(W),height,901,True)
def build(R,P,W,zbase):
    s=Shell();cuts=structure_lines(R)
    graph=sh.node(sh.MultiLineString([P.exterior,*cuts]))
    cells=[p for p in sh.get_parts(sh.polygonize(sh.get_parts(graph)))if P.contains(p.representative_point())]
    need(np.isclose(sum(p.area for p in cells),P.area),'partition coverage')
    for i,q in enumerate(cells):
        xy=np.array(q.representative_point().coords)
        side=planes(R,xy).argmin()
        tag=10+side
        if R.get('levels'):
            from rhythm import local
            u=local(R['T'],xy)[0,0]
            tag=10+2*sum(u>v['at'] for r in R['levels']for v in r['steps'])+side
        subdivide(s,lambda x:predict(R,x),q,tag)
    join_perimeter(s,P,W,zbase)
    return s.make(),None
