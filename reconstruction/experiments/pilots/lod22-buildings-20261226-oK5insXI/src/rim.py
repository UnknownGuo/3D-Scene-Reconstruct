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
        # A stripe outside the crest can be the lower neighbouring roof. Follow the
        # *inner* falling flank after the local maximum, never the first low bin.
        peak=int(np.argmax(levels[pos<=.90]))
        crest=float(levels[peak])
        def crossing(frac):
            loc=np.flatnonzero((np.arange(len(levels))>=peak)&(levels<crest-frac*(crest-base)))
            need(len(loc)>0,'no supported return to roof')
            return pos[loc[0]]
        shoulder=max(margin,crossing(.20)-.15)
        inside=max(shoulder+.15,min(1.8,crossing(.80)+.04))
        side.append(dict(level=cap,width=max(margin,end),x=pos,z=levels,median_inner=base,n=int(m.sum()),
             crest=crest,shoulder=shoulder,inside=inside,peak_at=float(pos[peak]),
             basis='sampled rim with sloping inside face; transition extent includes MVS uncertainty'))
    return side
def limits(R,key='width'):
    a,b,c,d=[s[key] for s in R['sides']];w,h=R['extent'];return a,w-b,c,h-d
def crest_z(R,xy):
    u,v=local(R['T'],xy).T;w,h=R['extent'];a,b,c,d=[s['crest'] for s in R['sides']]
    dx=np.minimum(u,w-u);dy=np.minimum(v,h-v)
    wgt=np.clip(.5+(dy-dx)*.65,0.,1.)
    return wgt*np.where(u<w*.5,a,b)+(1.-wgt)*np.where(v<h*.5,c,d)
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
