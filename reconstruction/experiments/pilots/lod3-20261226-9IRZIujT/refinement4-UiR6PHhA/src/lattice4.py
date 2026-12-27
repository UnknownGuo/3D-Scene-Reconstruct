"""Fit edges and seam spacings in a metric roof plane. A module has unequal dimensions.
No per-site templates or per-building constants."""
from panelmap4 import *
from scipy.ndimage import gaussian_filter1d
def tile_readings(t,q):
    ims=[]
    for file in t['files']:
        p=q/file['name'];need(digest(p)==file['sha'],'changed plane photo')
        ims.append(cv2.imread(str(p)))
    return ims
def corners(block,t):
    h,w=t['shape']
    if len(block['corners'])==8:
        q=np.asarray(block['corners']).reshape(4,2)
    else:
        a,b,c,d=block['box'];q=np.array([[a,b],[c,b],[c,d],[a,d]])
    need(np.isfinite(q).all() and q.min()>=-50 and q.max()<=1050,'malformed panel')
    return q*np.array([w,h])/1000.
def orientation(ims,b):
    gray=cv2.cvtColor(ims[0],cv2.COLOR_BGR2GRAY)
    mask=np.zeros_like(gray);cv2.fillConvexPoly(mask,b.round().astype('i'),255)
    lines=cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)[0]
    guess=unit(np.sum([b[1]-b[0],b[2]-b[3],-(left(b[2]-b[1])), -left(b[3]-b[0])],0))
    angle=np.arctan2(guess[1],guess[0])
    if lines is None:return angle
    x=lines.reshape(-1,2,2)
    centres=x.mean(1).astype(int);vec=x[:,1]-x[:,0];n=length(vec)
    a=(np.arctan2(vec[:,1],vec[:,0])+np.pi*.25)%(np.pi*.5)-np.pi*.25
    valid=(abs(a-angle)<.105)&(n>18)&(mask[centres[:,1],centres[:,0]]>0)
    if not valid.any():return angle
    grid=np.linspace(angle-.095,angle+.095,101)
    score=((((a[valid,None]-grid)**2*(-.5)/(.011**2))).clip(-30,0))
    m=grid[(np.exp(score)*n[valid,None]).sum(0).argmax()]
    good=valid&(abs(a-m)<.018)
    return np.average(a[good],weights=n[good])if good.any()else angle
def profiles(images,center,u,v,w,l,band):
    X,Y=np.meshgrid(np.arange(-w*.5-band,w*.5+band),np.arange(-l*.5-band,l*.5+band))
    p=center+u*X[...,None]+v*Y[...,None]
    out=[]
    for im in images:
        patch=cv2.remap(im,p.astype('f'),None,cv2.INTER_LINEAR)
        G=cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY).astype('f')
        out.append(G)
    def line(M):
        A=M[band+2:-band-2]
        score=(A-.5*np.roll(A,5,axis=1)-.5*np.roll(A,-5,axis=1)).clip(-50,90)
        bright=np.mean(score,axis=0)*.5+np.median(score,axis=0)*.5
        return gaussian_filter1d(bright,.8)
    a,b=[line(G)for G in out],[line(G.T)for G in out]
    return (np.average(a,0,weights=[1.,.48][:len(a)]),X[0]),(np.average(b,0,weights=[1.,.48][:len(b)]),Y[:,0])
def edges(prof,axis,width,step,hint,major):
    # Estimate frame pitch; penalise guessed extra half-cell divisions.
    wanted=np.array([1.59,1.76,1.96,2.11,2.29,2.39]) if major else np.array([.985,1.046,1.093,1.136,1.18])
    bounds=(1.43,2.56)if major else (.83,1.32)
    tol=int(np.clip(.235/step,6,12))
    s1=-width*.5+np.arange(-tol,tol+1);s2=width*.5+np.arange(-tol,tol+1)
    x,y=np.meshgrid(s1,s2);x=x.ravel();y=y.ravel()
    candidates=[]
    for n in range(max(1,int(width*step/bounds[1]) -1),min(40,2+round(width*step/bounds[0]))):
        d=(y-x)*step/n
        ok=(d>bounds[0])&(d<bounds[1])
        if not ok.any():continue
        q=x[:,None]+np.arange(n+1)*(y-x)[:,None]/n
        S=np.interp(q,axis,prof);S0=np.maximum(S,0.)
        outer=S0[:,[0,-1]].mean(1)
        avg=S0[:,1:-1].mean(1) if n>=2 else outer*.77
        inside=np.mean((S[:,1:-1]>4),axis=1) if n>=2 else np.ones(len(x))*.66
        dist=np.min(abs(d[:,None]-wanted),axis=1)
        cost=.52*avg+.34*outer+inside*7.-dist*(13 if major else 30)-.28*(abs(x+.5*width)+abs(y-.5*width))
        cost+=np.where(n==hint,3.9,0.)
        cost[~ok]=-np.inf
        i=np.argmax(cost);candidates.append((cost[i],n,x[i],y[i],S[i],d[i]))
    need(candidates,'no consistent module scale')
    best=max(candidates,key=lambda x:x[0]);return dict(score=best[0],count=best[1],start=best[2],end=best[3],seams=best[4],pitch=best[5])
def geom(t,o,ims):
    b=corners(o,t);s=t['step']
    need(0<int(o['cols'])<=40 and 0<int(o['rows'])<=40 and o['confidence']>=62,'low confidence layout')
    angle=orientation(ims,b);u=np.array([np.cos(angle),np.sin(angle)]);v=left(u);origin=b.mean(0)
    w,l=np.ptp(b@u),np.ptp(b@v)
    need(min(w,l)*s>.68,'tiny glazing')
    A,B=profiles(ims,origin,u,v,w,l,17)
    major=o['orientation']=='landscape'
    if o['orientation']=='uncertain':major=w/o['cols']>l/o['rows']
    fits=[]
    for islong in (major,not major):
        try:
            p=edges(*A,w,s,o['cols'],islong)
            q=edges(*B,l,s,o['rows'],not islong)
            ratio=max(p['pitch'],q['pitch'])/min(p['pitch'],q['pitch'])
            if not 1.34<ratio<2.46:continue
            mix=p['score']+q['score']-9.*(islong!=major)
            fits.append((mix,p,q,islong))
        except ValueError:pass
    need(fits,'grid unconfirmed')
    val,p,q,islong=max(fits,key=lambda a:a[0])
    nx,ny=p['count'],q['count']
    center=origin+u*.5*(p['start']+p['end'])+v*.5*(q['start']+q['end'])
    w,l=p['pitch']*nx,q['pitch']*ny
    U=np.array(t['U']);V=np.array(t['V']);x=U*u[0]+V*u[1];y=U*v[0]+V*v[1]
    C=t['origin']+s*(U*center[0]+V*center[1])
    # A gap needs local colour or geometry evidence when the visual count needs correction.
    valid=np.ones((ny,nx),bool);ratio=[]
    for j in range(ny):
        row=[]
        for i in range(nx):
            X,Y=np.meshgrid(np.linspace(.16,.84,13),np.linspace(.16,.84,13))
            coords=center+u*((i+X)/nx-.5)[...,None]*w/s+v*((j+Y)/ny-.5)[...,None]*l/s
            colors=[]
            for image in ims:
                m=cv2.remap(image,coords.astype('f'),None,cv2.INTER_LINEAR).astype(float)
                b0,g0,r0=m.transpose(2,0,1)
                colors.append(np.mean((m.min(2)>16)&(b0-r0>=-1.)&(g0-r0>=-7.)))
            blue=float(max(colors))
            row.append(blue)
            reported=(j*nx+i in o['empty'] and o['cols']==nx and o['rows']==ny)
            if blue<.255 or (reported and blue<.75):valid[j,i]=False
        ratio.append(row)
    need(valid.mean()>=.56 and valid.any(),'no panel appearance')
    need(val>10. and max(p['seams'].max(),q['seams'].max())>5,'no visible metallic frames')
    confidence=bool(min(p['score'],q['score'])>7.5)
    return dict(pos=C,X=x,Y=y,N=t['N'],w=w,h=l,mask=valid,dx=p['pitch'],dy=q['pitch'],size=[nx,ny],first=major,long_x=islong,profiles=[p,q],
                corner=origin,points=center,axes=np.stack([u,v]),total=val,colour=ratio,confirmed=confidence)
def inspect(k):
    q=DATA/k
    for t in load(q/'pvmaps.json'):
        if not(q/(t['stem']+'.json')).exists():continue
        ims=tile_readings(t,q);pic=ims[0].copy()
        for i,o in enumerate(load(q/(t['stem']+'.json'))['blocks']):
            try:
                g=geom(t,o,ims);nx,ny=g['size']
                print(k,t['stem'],i,o['orientation'],o['cols'],o['rows'],'->',nx,ny,'valid',g['mask'].sum(),np.round([g['dx'],g['dy'],g['total']],3),'confidence',g['confirmed'])
                U,V=g['axes'];C=g['points'];w=g['w']/t['step'];h=g['h']/t['step']
                for j in range(ny):
                    for x in range(nx):
                        P=np.array([C+U*w*((x+dx)/nx-.5)+V*h*((j+dy)/ny-.5)for dx,dy in [(0,0),(1,0),(1,1),(0,1)]])
                        cv2.polylines(pic,[P.round().astype('i')],True,(65,229,92)if g['mask'][j,x]else (40,53,248),1)
            except ValueError as e:print(k,t['stem'],i,o['cols'],o['rows'],str(e))
        cv2.imwrite(str(q/(t['stem']+'_grid.jpg')),pic)
if __name__=='__main__':
    for k in (sys.argv[1:] or readlist()):inspect(k)
