"""A bounded data extrapolation and a sloped internal wall shoulder.
Preserve the actual footing, every wall XY vertex and all clearance checks."""
from foundation import *
from rhythm import local,back
import meshcraft,pitch_graph
def constrained(c,Q,field,X):
    pts=pitch_graph.partition(Q,field)
    out=[]
    for k,p in enumerate(field.planes):
        uv=np.vstack([sh.get_coordinates(q)for j,q in pts if k==j])
        cloud=X[field.cells[k]['q']]
        lower,upper=np.quantile(cloud[:,2],[.01,.99])+[-.10,.10]
        center=np.median(cloud[:,2]);ext=uv@p[:2]+p[2]-center
        fac=min(1.,(upper-center)/max(1.e-6,ext.max()),(center-lower)/max(1.e-6,-ext.min()))
        if fac<1.:p[:2]*=fac;p[2]=center+fac*(p[2]-center)
        out.append(dict(segment=k+10,factor=fac,training_interval=[lower,upper]))
    field.r['limited_extrapolation']=out
    top=[];heights=[]
    for n,q in pts:
        u=sh.get_coordinates(q);p=field.planes[n]
        xy=back(field.T,u);z=u@p[:2]+p[2]
        need(z.min()>c['base']+1.58,'wall clearance')
        selected=sh.distance(Q.exterior,sh.points(xy))<.0001
        if selected.any():top.append(xy[selected]);heights.append(z[selected])
    x,y=np.vstack(top),np.hstack(heights)
    cap=float(y.min()-.18)
    try:
        meshcraft.wall_parts(dict(c,movable_intermediate=True),cap)
        return cap
    except ValueError as e:
        if 'observed floor reaches' not in str(e):raise
    shoulder=meshcraft.inclined_seam(c,Q,None,sampled=(x,y))
    field.r['shoulder']=dict(xy=x,heights=shoulder(x),minimum_eave_separation=float((y-shoulder(x)).min()))
    return shoulder
