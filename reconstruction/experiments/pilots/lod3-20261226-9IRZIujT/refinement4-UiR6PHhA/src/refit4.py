"""Anchor the fully visible part of an edge proposal to ONE wall plane.
Keep previous geometric thresholds and discard trims that change the semantic footprint."""
from facets4 import *
def adjust(face,rect,desc,reason):
    need(reason in ('multiple wall depths','corner off host','wall discontinuity'),reason)
    need(desc.get('quality')!='pattern_completion' and desc.get('contrast',0)>=13,reason)
    x,y,b,t=map(int,rect)
    F=face.face[y:t,x:b];D=face.wall[y:t,x:b];h,w=D.shape
    need(min(h,w)>=5 and np.isfinite(D).mean()>.70,reason)
    # Offset all rays to the centre in the dominant measured vertical plane.
    N=face.N[F[np.isfinite(D)]]
    N=N*np.sign(N@face.n)[:,None]
    n=unit(np.r_[np.median(N,0)[:2],0.])
    need(n@face.n>.82,reason)
    slope=-(n@face.u)/(n@face.n)
    bias=D-slope*np.arange(w)*face.step
    d=median(bias);on=np.isfinite(D)&(abs(bias-d)<.057)
    need(on.mean()>=.715,reason)
    # Tightest axis-aligned rectangle containing the centre with enough support.
    # Try only transitions in plane coverage, plus a one-pixel margin.
    def choices(v):
        k=min(int(round(.29/face.step)),int(.235*len(v)))
        values=[0,1]
        if k:
            for thresh in (.65,.95,.994):
                ii=np.flatnonzero(v[:k+1]>=thresh)
                if ii.size:values+=list(range(max(0,ii[0]-1),ii[0]+2))
            values.extend([round(k*.6),k])
        return np.unique(np.clip(values,0,k))
    c=on.mean(0);r=on.mean(1)
    l,a,u,v=np.meshgrid(choices(c),choices(r),choices(c[::-1]),choices(r[::-1]))
    l,a,r,d=[i.ravel().astype(int)for i in (l,a,w-u,h-v)]
    area=(r-l)*(d-a);coverage=area/(w*h);integ=cv2.integral(on.astype('u1'))
    same=(integ[d,r]+integ[a,l]-integ[d,l]-integ[a,r])/area
    valid=(coverage>=.77)&(same>=.972)&on[a,l]&on[d-1,l]&on[a,r-1]&on[d-1,r-1]
    rank=coverage+.34*same-.03*(abs(l-(w-r))/w+abs(a-(h-d))/h)
    for i in np.argsort(-np.where(valid,rank,-np.inf))[:12]:
        if not valid[i]:break
        p=(int(x+l[i]),int(y+a[i]),int(x+r[i]),int(y+d[i]))
        try:
            bind=face.host(p)
            return bind,dict(desc,geometry_retry=reason,previous_rect=list(rect),retained_fraction=coverage[i])
        except ValueError:pass
    raise ValueError(reason)
