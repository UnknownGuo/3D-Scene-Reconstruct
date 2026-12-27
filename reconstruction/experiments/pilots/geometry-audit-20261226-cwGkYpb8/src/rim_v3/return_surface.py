from foundation import *
from rhythm import local,back
from hypothesis import faces
def profile_edges(p,R):
    from extrusions import base
    x0,x1,y0,y1=p['limits'];T=p['T'];w,h=T['extent']
    profiles=[];center=p['valley']-1
    perimeter=np.array([[x0,y0],[x1,y0],[x1,y1],[x0,y1]])
    def edge(i):
        side=R['sides'][i]
        limit=[x0,w-x1,y0,h-y1][i]
        v=perimeter[[0,3] if i==0 else [1,2] if i==1 else [0,1] if i==2 else [2,3]]
        xy=np.linspace(v[0],v[1],400)
        z=float(base(p,*xy.T).max())
        first=min(limit-.07,max(.05,side['shoulder']))
        height=side['crest']
        inner=max(float(np.interp(limit,side['x'],side['z'])),z+.09)
        return [-1.,first,limit,limit+1.15],[height,height,inner,center]
    for i in [0,2]:
        q,z=edge(i);r,g=edge(i+1);size=w if i==0 else h
        profiles.append([np.r_[q,size-np.array(r)[::-1]],np.r_[z,g[::-1]]])
    return profiles
def edge_z(p,uv):
    # Independent return sections. At a junction, bound the two panels by
    # the higher support at each corner and interpolate along a true diagonal.
    # Unlike an additive height field, exaggeration cannot propagate along an eave.
    (x,a),(y,b)=p['returns']
    x,a,y,b=map(np.array,[x,a,y,b])
    u,v=uv.T;i=np.clip(x.searchsorted(u)-1,0,len(x)-2);j=np.clip(y.searchsorted(v)-1,0,len(y)-2)
    f=np.clip((u-x[i])/(x[i+1]-x[i]),0,1);g=np.clip((v-y[j])/(y[j+1]-y[j]),0,1)
    lo=np.maximum(a[i],b[j]);bot=np.maximum(a[i+1],b[j])
    top=np.maximum(a[i],b[j+1]);hi=np.maximum(a[i+1],b[j+1])
    return np.where(f+g<=1,(1-f-g)*lo+f*bot+g*top,(1-f)*top+(1-g)*bot+(f+g-1)*hi)
def edge_mesh(S,p,Q,low,xy,ring):
    t=p['T']
    shell=sh.Polygon(local(t,sh.get_coordinates(Q)))
    band=sh.Polygon(xy[ring])
    need(shell.contains(band),'rim bound')
    top=low.copy();top[ring,2]=edge_z(p,xy[ring])
    need((top[ring,2]-low[ring,2]).min()>.015,'rim below upper roof')
    for i,j in zip(np.roll(ring,1),ring):S.panel(low[j],low[i],top[i],top[j],20001)
    xs,ys=[v[0][1:-1]for v in p['returns']]
    cuts=[sh.LineString([(x,-10),(x,t['extent'][1]+10)])for x in xs]+[sh.LineString([(-10,y),(t['extent'][0]+10,y)])for y in ys]
    z0,z1=p['returns']
    for i,(x0,x1) in enumerate(zip(z0[0],z0[0][1:])):
        for j,(y0,y1) in enumerate(zip(z1[0],z1[0][1:])):
            # Never introduce a diagonal across the opening of the ring.
            if i in (2,3,4)and j in (2,3,4):continue
            if abs(z0[1][i]-z0[1][i+1])<.00001 or abs(z1[1][j]-z1[1][j+1])<.00001:continue
            cuts.append(sh.LineString([(x1,y0),(x0,y1)]))
    for n,patch in enumerate(faces(cuts,shell.difference(band))):
        if patch.area<1.e-10:continue
        q=sh.Polygon(back(t,sh.get_coordinates(patch)))
        S.face(q,lambda x:edge_z(p,local(t,x)),21000+n)
