"""Find a metric lattice of full modules from frame and half-cell contrast. Works on mixed orientations."""
from tile4 import *
import itertools
def signals(ims):
    values=[];valid=[]
    for im in ims:
        G=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype('f')
        b,g,r=im.astype('f').transpose(2,0,1)
        valid.append((r<b+3)&(r<g+6)&(r>16)&(r<200))
        a=[]
        for dim in (1,0):
            grad=G-(np.roll(G,6,dim)+np.roll(G,-6,dim))*.5
            # Retain narrow metal edges that run through most of one cell.
            a.append(cv2.GaussianBlur(grad.clip(-42,100),(3,3),.67))
        values.append(a)
    A=np.stack(values)
    steady=A[0]*.69+.31*A.mean(0)
    return (*steady,np.maximum(np.mean(valid,axis=0),valid[0]*.67).astype('f'))
def lines(M):
    a=cv2.blur(M,(1,31))
    s=.63*(a.clip(0,70)).mean(0)+.37*np.max(a,axis=0)
    peaks=find_peaks(s,prominence=3.1,distance=9)[0]
    hit=set(peaks[s[peaks]>6].tolist())
    # Small strips often do not share their frame lines with a wider neighbouring array.
    for stripe in a[17:-17:11]:
        for i in find_peaks(stripe,prominence=17,distance=15)[0]:
            if stripe[i]>24 and all(abs(j-i)>3 for j in hit):hit.add(int(i))
    return np.array(sorted(hit),int)
def rectangle(tab,x,y,w,h):
    H,W=tab.shape
    i,j=np.maximum(0,np.rint(np.stack((x-w*.5,y-h*.5))).astype(int))
    b,t=np.rint(np.stack((x+w*.5+1,y+h*.5+1))).astype(int)
    i=i.clip(0,W-1);b=b.clip(0,W-1);j=j.clip(0,H-1);t=t.clip(0,H-1)
    return (tab[j,i]+tab[t,b]-tab[t,i]-tab[j,b])/np.maximum((b-i)*(t-j),1)
def candidates_grid(ims,t):
    X,Y,C=signals(ims)
    ll,tt=lines(X),lines(Y.T)
    s=t['step']
    # Candidate intervals from physical panel scale, never an arbitrary texture optimum.
    intervals=[]
    for pts in (ll,tt):
        if len(pts)<2:return []
        a,b=np.array(list(itertools.combinations(pts,2))).T
        d=(b-a)*s
        short=(d>=.855)&(d<1.265);long=(d>1.439)&(d<2.495)
        intervals.append([np.array([a[m],b[m]]).T for m in [short,long]])
    # Outer rims should be more distinct than the midpoint of a half-cut laminate.
    x0=cv2.integral(X,sdepth=cv2.CV_64F);y0=cv2.integral(Y,sdepth=cv2.CV_64F);val=cv2.integral(C,sdepth=cv2.CV_64F)
    def support(tab,vertical,x,y,l):
        a=[]
        for off in (-2,-1,0,1,2):
            if vertical:g=rectangle(tab,x+off,y,0.,.79*l)
            else:g=rectangle(tab,x,y+off,.79*l,0.)
            a.append(g-1.25*abs(off))
        return np.maximum(np.max(a,axis=0),0.)
    ret=[]
    for hor in (True,False):
        h=intervals[0][int(hor)]
        k=intervals[1][int(not hor)]
        if not len(h) or not len(k):continue
        a,b=np.repeat(h,len(k),axis=0).T
        j,z=np.tile(k,(len(h),1)).T
        x=(a+b)*.5;y=(j+z)*.5;w=b-a;l=z-j
        m=rectangle(val,x,y,w*.78,l*.78)
        short=np.minimum(w,l)*s;long=np.maximum(w,l)*s
        ok=(m>.56)&(long/short>1.34)&(long/short<2.375)
        if not ok.any():continue
        a,b,j,z,x,y,w,l,m,short,long=[arr[ok]for arr in (a,b,j,z,x,y,w,l,m,short,long)]
        all_sides=np.stack([support(x0,True,p,y,l) for p in (a,b)]+[support(y0,False,x,p,w)for p in (j,z)])
        mid0=support(x0,True,x,y,l);mid1=support(y0,False,x,y,w)
        seam=mid0 if hor else mid1;cross=mid1 if hor else mid0
        # A repeated full-strength interior line is evidence of two frames, not a single panel.
        outer=np.sort(all_sides,axis=0)
        adv=.22*outer[0]+.35*outer[1]+.31*outer[2]+.12*outer[3]
        size_deviation=np.minimum.reduce([abs(short-i)*.9+abs(long-j)*.66 for i,j in [(1.,1.65),(1.05,1.75),(1.05,1.97),(1.12,2.13),(1.15,2.29)]])
        strength=adv+.63*np.minimum(27,seam)-.84*cross+20*m-34*size_deviation-.50*np.maximum(0.,seam-.89*adv)
        for i in np.where((strength>24)&(outer[1]>7)&(outer[2]>10))[0]:
            ret.append(dict(box=np.array([a[i],j[i],b[i],z[i]]),score=strength[i],size=np.array([short[i],long[i]]),
                            colour=m[i],sides=all_sides[:,i],middle=[seam[i],cross[i]],horizontal=hor))
    return sorted(ret,key=lambda g:-g['score'])
def overlap(a,b):
    t=np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])
    return np.prod(np.maximum(t,0))/min(np.prod(a[2:]-a[:2]),np.prod(b[2:]-b[:2]))
def scale_nms(props):
    good=[]
    for t in props:
        if all(overlap(a['box'],t['box'])<.105 for a in good):good.append(t)
    if not good:return [],None
    prior=np.stack([r['size']for r in good[:max(5,len(good)*2//3)]])
    size=np.median(prior,axis=0);best=[]
    for t in props:
        if (abs(t['size']-size)>[.11,.16]).any():continue
        if t['score']<.433*good[0]['score']:continue
        if all(overlap(a['box'],t['box'])<.09 for a in best):best.append(t)
    return best,size
def trial(t,q):
    ims,theta,inv=grid_view(t,q)
    props=candidates_grid(ims,t);keep,sz=scale_nms(props)
    cv=ims[0].copy()
    for i,r in enumerate(keep):
        a=r['box']
        c=(65,229,78) if r['horizontal']else (0,210,255)
        cv2.rectangle(cv,tuple(a[:2]+2),tuple(a[2:]-2),c,1)
        cv2.putText(cv,str(i),tuple(np.round((a[:2]+a[2:])*.5).astype(int)),0,.42,c,1)
    cv2.imwrite(str(q/(t['stem']+'_tiles.png')),cv)
    print(q.name,t['stem'],len(props),len(keep),Counter('H'if r['horizontal']else'V'for r in keep),np.round(sz,3)if sz is not None else'-',np.round([r['score']for r in keep[::3]],1))
    commit(q/(t['stem']+'_tiles.json'),dict(tiles=keep,extra=props[:90],scale=sz))
if __name__=='__main__':
    for key in readlist():
        q=DATA/key
        for t in load(q/'pvmaps.json'):trial(t,q)
