"""Envelope of a measured parapet shoulder and circular roof chords; no warped strips."""
from profile import *
def parapet_panels(r,hull,sp,field):
    R=np.array(sp['rotation']);lo=np.array(sp['origin']);W,H=r['extent']
    caps=[]
    for a in r['sides'][:2]:
        need(a['n']>=20 and a['inside']>a['shoulder'],'cap unsupported')
        caps.append(dict(h=a['crest'],u=a['shoulder'],k=(a['median_inner']-a['crest'])/(a['inside']-a['shoulder']),source_samples=a['n']))
    sp['edge_caps']=caps;sp['kind']='repeat-cylinder-rim'
    def xy(st):return (np.asarray(st)+lo)@R.T
    def ht(g):
        s,t=(g@R-lo).T;z=field(g)
        for dist,c in zip((s,W-s),caps):z=np.maximum(z,c['h']+c['k']*np.maximum(0,dist-c['u']))
        return z
    # Arrange both shoulder and plane/bay intersections, including the shared line
    # where a roof crest and a parapet meet at a corner.
    cuts=[hull.exterior]
    u0,u1=caps[0]['u'],W-caps[1]['u']
    for u in (u0,u1):cuts.append(sh.LineString(xy([[u,-3],[u,H+3]])))
    for t in sp['stations']:cuts.append(sh.LineString(xy([[-5,t],[W+5,t]])))
    G=sh.node(sh.MultiLineString(cuts));a=sh.get_parts(sh.polygonize(sh.get_parts(G)))
    regions=[p for p in a if hull.contains(p.representative_point())]
    S=LEG['Shell']();n=0
    for p in regions:
        cc=np.asarray(p.exterior.coords[:-1]);s,t=(cc@R-lo).T
        branches=[p]
        for dist,c in zip((s,W-s),caps):
            if np.min(dist)>c['u']+5:continue
            dz=c['h']+c['k']*np.maximum(0.,dist-c['u'])-field(cc)
            if dz.min()>=-1.e-8 or dz.max()<=1.e-8:continue
            delta=np.c_[cc,np.ones(len(cc))]
            plane=np.linalg.lstsq(delta,dz,rcond=None)[0];need(np.max(abs(delta@plane-dz))<1.e-6,'linear chord')
            normal=plane[:2]/np.linalg.norm(plane[:2]);dir0=np.array([-normal[1],normal[0]])
            anchor=cc[0]-normal*dz[0]/np.linalg.norm(plane[:2])
            L=500.
            halfplane=sh.Polygon([anchor+L*dir0,anchor-L*dir0,anchor+L*(normal-dir0),anchor+L*(normal+dir0)])
            branches=[Q for part in branches for Q in (part.intersection(halfplane),part.difference(halfplane))if Q.area>1.e-8]
        for q in branches:
            S.face(q,ht,n);n+=1
    v,f,tags=S.make()
    need(abs(normal_z(v,f)-hull.area)<.005,'covered panels')
    return v,f,n
def normal_z(v,f):
    return normal(v,f)[:,2].sum()/2
