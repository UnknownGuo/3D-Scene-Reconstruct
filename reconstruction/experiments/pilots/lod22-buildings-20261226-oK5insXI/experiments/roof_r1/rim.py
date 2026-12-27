"""Detect parapet crest and interior edge independently on each side of a nearly rectangular building."""
from rhythm import *
def infer(P,T,X):
    w,h=T['extent']; u,v=local(T,X).T;z=X[:,2]
    # Do not distort the outer, surveyed polygon. Set an inner curb in the frame of the actual roof.
    outer=local(T,sh.get_coordinates(P))
    xs,ys=outer.T; side=[]
    for a,t,M,c in ((u,v,h,xs),(w-u,v,h,w-xs),(v,u,w,ys),(h-v,u,w,h-ys)):
        m=(t>2.)&(t<M-2.)&(a<2.5);need(m.sum()>20,'insufficient rim samples')
        d=.075;pos=np.arange(0.,2.51,d)
        curve=binmed(a[m]/d,z[m],len(pos))
        cap=np.quantile(curve[pos<=.62],.65)
        base=np.median(curve[pos>1.8])
        need(cap-base>.38,'no clear perimeter step')
        levels=smooth(curve,1.4)
        end=pos[np.flatnonzero(levels<cap-.28*(cap-base))[0]]
        # MVS mixing at a discontinuity is bounded by the adjacent plateaus.
        margin=max(c[c<.5*max(c)])+.12
        side.append(dict(level=cap,width=max(margin,end),x=pos,z=levels,median_inner=base,n=int(m.sum())))
    return side
def limits(R):
    a,b,c,d=[s['width'] for s in R['sides']];w,h=R['extent'];return a,w-b,c,h-d
def cap_height(R,u,v):
    w,h=R['extent'];a,b,c,d=[s['level'] for s in R['sides']]
    # Limit the transition between different parapet levels to corners.
    t=np.clip(np.minimum(v,h-v)/1.6,0,1)
    return np.where(u<w/2.,a,b)*t+np.where(v<h/2.,c,d)*(1-t)
def smooth_edge(R,u,v,base):
    w,h=R['extent'];z=base.copy()
    dist=np.stack([u,w-u,v,h-v]);k=dist.argmin(0)
    for i,s in enumerate(R['sides']):
        loc=(k==i)&(dist[i]<2.0)
        alpha=np.clip((2.-dist[i,loc])/.85,0,1)
        z[loc]=base[loc]*(1-alpha)+np.interp(dist[i,loc],s['x'],s['z'])*alpha
    return z
