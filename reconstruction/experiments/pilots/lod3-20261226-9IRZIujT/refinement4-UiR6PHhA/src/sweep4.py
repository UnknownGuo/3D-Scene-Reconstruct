"""Reacquire row gaps by warping each primary camera onto the common header plane.
The colour response only localizes candidates. Classification is independently challenged on original chips.
"""
from secondlook import *
def homography(C,r,m,origin,s):
    U,V,z=m['u'],m['v'],m['z']
    R=C['R'];M=C['K']@R
    return M@np.stack([np.r_[r.R@U,0.]*s,np.r_[r.R@V,0.]*s,np.r_[r.world(origin),z]-C['C']],1)
def sweep(r,m,frames,step=.044):
    U,V,z,pitch=[m[k] for k in ('u','v','z','spacing')]
    UV=np.stack((U,V),1)
    corners=np.array([[0,0],[0,r.ext[1]],r.ext,[r.ext[0],0]])@UV
    low=corners.min(0)-.8
    origin=UV@low;w,h=np.ceil((np.ptp(corners,0)+1.6)/step).astype(int)
    def px(t):return int(round(t/step))
    def at(img,x,y):
        return np.roll(img,(-px(y),-px(x)),(0,1))
    planes=[];raw=[];choices=[];caps=[]
    for f,C in frames:
        H=homography(C,r,m,origin,step)
        mask=cv2.warpPerspective(C['rgb'],H,(int(w),int(h)),flags=cv2.WARP_INVERSE_MAP+cv2.INTER_LINEAR)
        mask=mask.astype('f')
        g=mask.min(2)*.77+mask.mean(2)*.23
        red=np.clip(mask[:,:,2]-mask[:,:,1],0,155)
        mid=cv2.blur(g,(px(.55*pitch),px(.155)))
        small=cv2.blur(g,(px(.19),px(.17)))
        strip=cv2.blur(red,(3,3))
        sides=[at(mid,0,k)for k in (-.42,.42)]
        cross=.55*np.minimum(*sides)+.45*np.maximum(*sides)
        ends=[];col=[]
        for sign in [-1,1]:
            ends.append(np.minimum.reduce([at(small,k*sign*pitch,0)for k in (.432,.493,.545)]))
            col.append(np.maximum.reduce([at(strip,k*sign*pitch,0)for k in (.393,.433,.47,.505,.54)]))
        cap=np.minimum(*col)*.65+np.maximum(*col)*.35
        contrast=mid-cross
        edge=mid-.5*(ends[0]+ends[1])
        score=(mid*.33+contrast*.59+edge*.47+cap*.46)
        score=np.where((mid>141)&(contrast>33)&(score>134),score,0.)
        planes.append(score);caps.append(cap)
        choices.append(f['i'])
        raw.append(mask.astype('u1'))
    vals=np.stack(planes)
    ids=np.array(choices)
    best=np.argmax(vals,axis=0); yy,xx=np.indices((h,w))
    best=np.where((vals>0).any(0),best,np.argmax([f['dir'][2] for f,C in frames]))
    im=np.stack(raw)[best,yy,xx]; n=(vals>0).sum(0)
    score=np.sum((vals-112).clip(0,260),axis=0)
    score=cv2.GaussianBlur(score,(5,5),1.2)
    mx=cv2.dilate(score,np.ones((px(.86)|1,px(.97*pitch)|1),'u1'))
    Y,X=np.where((score>=mx)&(n>=1)&(score>85))
    ret=[];cps=np.stack(caps)
    for i in np.argsort(-score[Y,X]):
        x,y=X[i],Y[i];p=origin+U*x*step+V*y*step
        ids1=ids[vals[:,y,x]>0]
        cap=cps[vals[:,y,x]>0,y,x]
        if r.distance(p)>.025 or abs(r.roof(p)-r.zz)>.19:continue
        if np.max(cap)<22 and (n[y,x]<3 or score[y,x]<320):continue
        if n[y,x]==1 and np.max(cap)<40 and score[y,x]<132:continue
        if any(length(t['xy']-p)<pitch*.695 for t in ret):continue
        ret.append(dict(xy=p,frames=ids1.tolist(),multiview=len(ids1),red=int((cap>37).sum()),strength=round(float(score[y,x])),peak=float(cap.max())))
    return ret,im,UV,origin,step
def run(k):
    q=DATA/k
    path=q/'rows.json'
    if not path.exists() or not load(path)['machines']:return
    rows=load(path);r=Roof(q)
    m={k:np.array(v) if k in ('u','v') else v for k,v in rows['model'].items()}
    U,V,H,S=m['u'],m['v'],m['z'],m['spacing']
    frames=list(primary(q,False))
    raw,im,Q,origin,scale=sweep(r,m,frames)
    old=np.array([t['xy']for t in rows['machines']])
    points=np.array([t['xy']for t in raw])
    fresh=[]
    for i,t in enumerate(raw):
        p=t['xy']
        delta=old-p; close=np.min(length(delta))
        within=abs(delta@V)<.67
        dx=abs(delta@U)
        if close<.94 or (within&(dx<.73*S)).any():t['status']='matched'
        else:
            ok=((abs((points-p)@V)<.29)&(abs(abs((points-p)@U)-S)<.21*S))
            t['neighbours']=int(ok.sum())
            if t['red']>=1 and (t['multiview']>=3 or t['neighbours'] or t['strength']>155) or (t['neighbours']and t['strength']>120):
                t['status']='challenge';fresh.append(t)
            else:t['status']='weak'
        c={'matched':(60,230,98),'challenge':(54,215,255),'weak':(125,125,125)}[t['status']]
        x,y=np.rint((p-origin)@Q/scale).astype(int)
        cv2.circle(im,(x,y),10,c,2)
        cv2.putText(im,str(i),(x-9,y+4),0,.4,(2,4,139),1)
    print(now(),k,'input',len(old),'sweep',len(raw),Counter(t['status']for t in raw),'new',[(np.round(t['xy'],1).tolist(),t['strength'],t['multiview'],t['red'])for t in fresh])
    cv2.imwrite(str(q/'sweep.png'),im)
    commit(q/'sweep.json',dict(old=digest(path),raw=raw,extra=fresh))
    G=r.d['depth'];y,x=np.where(r.mask&np.isfinite(G));sel=cKDTree(old).query(np.c_[x,y]*r.s)[0]<3.6
    z=G[y[sel],x[sel]]-H;z=z[(z<-1.2)&(z>-2.55)]
    print('height evidence',len(z),Counter(int(v)for v in np.round(z*10)).most_common(6))
if __name__=='__main__':
    for k in sys.argv[1:]or readlist():run(k)
