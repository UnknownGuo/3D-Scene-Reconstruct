from foundation import *
from rhythm import local,back
from hypothesis import faces
def profile_edges(p,R):
    from extrusions import base
    x0,x1,y0,y1=p['limits'];T=p['T'];w,h=T['extent']
    profiles=[];center=p['rim_z']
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
        return [0.,first,limit,limit+1.15],[height-center,height-center,inner-center,0.]
    for i in [0,2]:
        q,z=edge(i);r,g=edge(i+1);size=w if i==0 else h
        profiles.append([np.r_[q,size-np.array(r)[::-1]],np.r_[z,g[::-1]]])
    # End the inner return above every point on the supporting arc.
    # The corner never pierces the continuous roof.
    for side in range(4):
        xy=np.linspace(perimeter[side-1],perimeter[side],501)
        loss=base(p,*xy.T)+.055-(center+np.interp(xy[:,0],*profiles[0])+np.interp(xy[:,1],*profiles[1]))
        if loss.max()>0:
            # Lift only the responsible end of the transition.
            axis=side%2
            h=profiles[axis][1]
            idx=2 if side<2 else -3
            h[idx]+=loss.max()
    return profiles
def edge_z(p,uv):
    return p['rim_z']+np.interp(uv[:,0],*p['returns'][0])+np.interp(uv[:,1],*p['returns'][1])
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
    for n,patch in enumerate(faces(cuts,shell.difference(band))):
        if patch.area<1.e-10:continue
        q=sh.Polygon(back(t,sh.get_coordinates(patch)))
        S.face(q,lambda x:edge_z(p,local(t,x)),21000+n)
