"""Surface-conforming triangular glazed roof panels. A visible frame grid
does not establish electrical use. Preserve that ambiguity in the model."""
from physical4 import *
from bases4 import base
from heat4 import decline
from shapely.geometry.polygon import orient
from scipy.signal import find_peaks

import math
def scan(r):
    q=r.q
    if load(q/'pvmaps.json'):return []
    h=[]
    for file in ['roof','discover','second']:
        for j,o in enumerate(load(q/(file+'.json'))['objects']):
            if o['kind'] not in ('skylight','pv_array')or o['confidence']<70 or len(o['box'])!=4:continue
            b=sh.box(*r.denorm(o['box']))
            if b.area>7:h.append((b,o,file))
    if not h:return []
    im=cv2.imread(str(q/'survey.png'));b,g,red=im.astype('f').transpose(2,0,1)
    fg=((b-red>20)&(b-g>5)&(g>22)&r.mask).astype('u1')
    n=int(round(.27/r.s))|1
    fg=cv2.morphologyEx(fg,cv2.MORPH_CLOSE,np.ones((n,n),'u1'))
    regions=[]
    for co in cv2.findContours(fg,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        area=cv2.contourArea(co)*r.s*r.s
        if area<4:continue
        hull=cv2.convexHull(co)
        # Restrict this path to genuinely polygonal roof lights.
        eps=.008*cv2.arcLength(hull,True)
        poly=cv2.approxPolyDP(hull,eps,True).reshape(-1,2)
        while len(poly)>3 and eps<.034*cv2.arcLength(hull,True):
            eps*=1.41;poly=cv2.approxPolyDP(hull,eps,True).reshape(-1,2)
        if len(poly)!=3:continue
        support=sh.Polygon(poly*r.s)
        if not .78<area/support.area<1.16:continue
        matches=[dict(o,from_file=n)for bb,o,n in h if support.intersection(bb).area>.35*support.area]
        if not matches:continue
        mask=np.zeros(fg.shape,'u1');cv2.fillConvexPoly(mask,poly.astype('i'),1)
        sel=(mask!=0)&r.mask;good=np.isfinite(r.dz)&(r.d['counts']>=2)&sel
        if not good.any()or good.sum()<.46*sel.sum()or np.mean(abs(r.dz[good])<.30)<.72:continue
        if (fg[sel]>0).mean()<.78:continue
        lines=seams(im,mask,r)
        if len(lines)<3:continue
        ids=dict(np.load(q/'ortho.npz'))['sources'][:,sel];ids=np.unique(ids[ids>=0])
        regions.append(dict(phase='angular_grid',polygon=poly*r.s,frame_ids=ids,lines=lines,proposals=matches,area=support.area,primary_support=float(good.sum()/sel.sum()),
            function='unknown',alternatives=['skylight','photovoltaic glazing','other framed surface'],material_measured=False))
    return regions
def seams(photo,mask,r):
    gray=cv2.cvtColor(photo,cv2.COLOR_BGR2GRAY);rad=max(2,round(.14/r.s))|1
    valid=cv2.erode(mask,np.ones((rad,rad),'u1'))>0
    edge=cv2.Canny(gray,43,100);edge[~valid]=0
    raw=cv2.HoughLinesP(edge,1,np.pi/360,threshold=max(11,round(1.17/r.s)),minLineLength=int(.93/r.s),maxLineGap=int(.29/r.s))
    if raw is None:return []
    pts=raw.reshape(-1,2,2)*r.s
    vec=pts[:,1]-pts[:,0];L=length(vec)
    a=np.arctan2(vec[:,1],vec[:,0]);phi=np.linspace(0,np.pi*.5,181)
    loss=np.cos(4*(a[:,None]-phi))
    peak=phi[(np.exp(50*(loss-1))*L[:,None]).sum(0).argmax()]
    co=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0][0]
    poly=sh.Polygon(cv2.approxPolyDP(co,2,True).reshape(-1,2)*r.s).convex_hull.buffer(-.065)
    center=pts.mean(1);lines=[]
    for angle in (peak,peak+np.pi*.5):
        u=np.array([np.cos(angle),np.sin(angle)]);v=left(u)
        good=(np.abs(np.sin(a-angle))<.113)
        chosen=[]
        for j in np.argsort(-L):
            if not good[j]:continue
            off=v@center[j]
            if any(abs(x-off)<.29 for x in chosen):continue
            A=center[j].copy()
            close=good & (abs(center@v-off)<.128)
            A=A+v*(np.median(center[close]@v)-off)
            segment=poly.intersection(sh.LineString([A-u*70,A+u*70]))
            if segment.geom_type!='LineString'or segment.length<.66:continue
            if min(1.,L[close].sum()/segment.length)<.41:continue
            chosen.append(v@A);lines.append(np.array(segment.coords)[[0,-1]])
    return lines
def skin(g,r,geometry):
    # Clip every top-facing host triangle against the polygon, preserving the actual relief.
    host=g.host;T=host['v'][host['f']];T=T[upward(T)]
    p=sh.Polygon(r.world(geometry['polygon'])).buffer(-.019,join_style=2)
    boxes=sh.polygons(T[:,:,:2]);index=np.where(sh.intersects(boxes,p))[0];facets=[]
    for i,cut in zip(index,sh.intersection(boxes[index],p)):
        if cut.area<1.e-8 or cut.geom_type!='Polygon':continue
        tri=T[i];n=np.cross(tri[1]-tri[0],tri[2]-tri[0])
        XY=np.array(orient(cut,sign=1.).exterior.coords)[:-1]
        top=tri[0,2]-((XY-tri[0,:2])@n[:2])/n[2]
        t=np.c_[XY,top]
        for j in range(1,len(t)-1):
            triangle=t[[0,j,j+1]]
            if np.cross(triangle[1]-triangle[0],triangle[2]-triangle[0])[2]>1e-9:facets.append(triangle)
    need(facets,'unmatched top surface')
    B=np.array(facets);m=B.mean(1);z,_=g.sample(m)
    B=B[abs(z-m[:,2])<.002]
    # Round to 1 micron for shared edge IDs in different projected triangles.
    V,idx=np.unique(B.reshape(-1,3).round(6),axis=0,return_inverse=True);F=idx.reshape(-1,3)
    F=F[(F[:,0]!=F[:,1])&(F[:,1]!=F[:,2])&(F[:,0]!=F[:,2])]
    area=sh.area(sh.polygons(V[F,:2])).sum();need(abs(area-p.area)<.005*p.area,'incomplete conformal coverage')
    edges=np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]])
    _,ix,ct=np.unique(np.sort(edges,1),axis=0,return_counts=True,return_index=True)
    need(ct.max()<=2,'overlapping support')
    ed=edges[ix[ct==1]];length0=length(V[ed[:,1],:2]-V[ed[:,0],:2]).sum()
    need(abs(length0-p.length)<.08,'internal crack')
    count=len(V);wall=[]
    for i,j in ed:wall.extend([[i,j,j+count],[i,j+count,i+count]])
    v=np.vstack([V,V+Z*.022]);faces=np.vstack([F[:,::-1],F+count,wall])
    E=np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),1)
    need((np.unique(E,axis=0,return_counts=True)[1]==2).all(),'unclosed skin')
    pos=(v.min(0)+v.max(0))*.5
    return dict(name='infill',shape='mesh',vertices=v-pos,triangles=faces,rotation=np.eye(3),pos=pos,size=np.ptp(v,axis=0),mat='glass',source='inferred',basis='image_fit')
def build(r,g,ev,idx):
    a=Assembly('glazed_roof',ev.copy())
    panel=skin(g,r,ev);a.parts.append(panel);poly=ev['polygon']
    border=[np.array([p,q])for p,q in zip(poly,np.roll(poly,1,0))]
    for i,line in enumerate(border+ev['lines']):
        regular=i>=len(border)
        pts=np.linspace(line[0],line[1],2+int(length(line[1]-line[0])/.86));u=r.world(pts)
        z,_=g.sample(u)
        need(np.isfinite(z).all(),'no continuous roof')
        size=.054 if regular else .085
        pp=np.c_[u,z+size*.5+.015]
        for c,b in zip(pp,pp[1:]):
            need(abs(c[2]-b[2])<.72,'discontinuous grid')
            a.beam('mullion' if regular else 'coping','aluminium',c,b,size,prior=False)
    a.evidence['surface_attachment']='clipped matching triangle skin, 22 mm prior'
    a.evidence['depth_source']='visible roof surface'
    return to_object(a,'framing_only','glaze'+str(idx),117.)
def collect_glass(r,g,denied):
    out=[]
    for i,t in enumerate(scan(r)):
        try:out.append(build(r,g,t,i))
        except ValueError as e:decline(denied,'glaze'+str(i),e)
    return out
if __name__=='__main__':
    for k in sys.argv[1:]:
        q=DATA/k;r=Roof(q);g=Surface(base(k));denied=[];z=collect_glass(r,g,denied)
        print(k,len(z),[(len(a['parts']),len(a['parts'][0]['vertices']),len(a['evidence']['lines']))for a in z],denied)
