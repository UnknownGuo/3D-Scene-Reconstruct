"""Support array placement by solving for multiple fan centres on the top plane.
Use only photo-confirmed independent cases. Never count the same fan twice."""
from rays4 import *
from physical4 import worlddir
from scipy.ndimage import gaussian_filter
from functools import lru_cache
import math
@lru_cache(maxsize=1)
def cameras(q):return list(primary(q,False))
def mosaic(r,t,count):
    center=r.xyz(t['xy'],t['z']);U=worlddir(r,np.asarray(t['u']));V=worlddir(r,left(np.asarray(t['u'])))
    w,h=t['sz'];width=min(w/count,h)
    L=max(w*.5+.78,h*count*.67);step=max(.017,width/59.)
    nx=round(L/step);ny=round((h*.71+.4)/step)
    corners=[center+U*i*nx*step+V*j*ny*step for i,j in [(-1,-1),(1,-1),(1,1),(-1,1)]]
    views0=[]
    for row,C in cameras(r.q):
        uv,z=views.project(C,np.array(corners));n=unit(C['C']-center)
        scale=C['K'][0,0]/np.mean(z)
        if np.min(z)<1. or n[2]<.48 or width*scale<7.5:continue
        H,W=C['shape']
        if np.any(uv<0) or np.any(uv>=[W,H]):continue
        M=cv2.getPerspectiveTransform(uv.astype('f'),np.float32([[0,0],[2*nx,0],[2*nx,2*ny],[0,2*ny]]))
        im=cv2.warpPerspective(C['rgb'],M,(nx*2+1,ny*2+1),flags=cv2.INTER_LINEAR)
        views0.append((scale*n[2]**2,row['i'],im))
    if len(views0)<2:return None
    frames=sorted(views0,key=lambda x:-x[0])[:5]
    return dict(center=center,U=U,V=V,r=width,origin=np.array([nx,ny]),step=step,ids=[x[1]for x in frames],images=[x[2]for x in frames])
def circles(p,diam):
    filters=[]
    for im in p['images']:
        gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype('f')
        sig=diam/p['step']
        # Matched radial gradient of the rotor and bright square rim. Dark gaps between
        # casings are very strong responses to a plain centre-surround operator.
        Y,X=np.mgrid[:gray.shape[0],:gray.shape[1]].astype('f')
        gray=cv2.GaussianBlur(gray,(0,0),max(.85,.036*sig))
        stacks=[]
        for factor in (.76,.92,1.08,1.24,1.4):
            ring=[];brightness=[]
            for phi in np.arange(16)*np.pi/8:
                u,v=math.cos(phi)*sig*factor,math.sin(phi)*sig*factor
                get=lambda a:cv2.remap(gray,X+a*u,Y+a*v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
                inside=get(.178);rim=get(.319);beyond=get(.454)
                brightness.append(rim)
                ring.append(np.clip(rim-inside,-23,42)+.13*np.clip(rim-beyond,-28,36))
            ring=np.array(ring)
            pairs=np.minimum(ring[:8],ring[8:])
            bright=np.array(brightness)
            ambient=np.percentile(gray,85)
            S=.36*ring.mean(0)+.64*pairs.mean(0)+.33*np.clip(.57*bright.mean(0)+.43*np.min(bright,0)-ambient,-90,45)
            S+=.08*np.clip(gray-ambient,-80,55)
            stacks.append(S-abs(factor-1)*5)
        S=np.max(stacks,axis=0)
        filters.append(cv2.GaussianBlur(S,(0,0),.032*sig))
    return np.array(filters)
def fit(r,t,count):
    p=mosaic(r,t,count)
    if not p:return
    w,h=t['sz'];width=p['r'];origin=p['origin'];step=p['step']
    scores=circles(p,width);middle=(np.arange(count)-(count-1)*.5)
    # Metric centre, pitch, transversal shift and small angle are shared by the complete row.
    pitch0=.54*w/count+.46*h
    a,b,d,angle=np.meshgrid(np.linspace(-.50,.50,21)*width,np.linspace(-.32,.32,13)*width,
         np.linspace(.78,1.35,17)*pitch0,np.linspace(-.13,.13,7))
    x=a[...,None]+middle*(d*np.cos(angle))[...,None]
    y=b[...,None]+middle*(d*np.sin(angle))[...,None]
    xx=np.rint(x/step).astype(int)+origin[0];yy=np.rint(y/step).astype(int)+origin[1]
    valid=np.all((xx>=0)&(yy>=0)&(xx<scores.shape[2])&(yy<scores.shape[1]),-1)
    mm=scores[:,yy.clip(0,scores.shape[1]-1),xx.clip(0,scores.shape[2]-1)]
    aggregate=.64*np.median(mm,axis=0)+.36*np.mean(mm,axis=0)
    quality=aggregate.mean(-1)+.46*aggregate.min(-1)-6.2*abs(a)/width-4.6*abs(b)/width-13.4*abs(d/pitch0-1)-3.8*abs(angle)
    quality[~valid]=-np.inf
    key=np.unravel_index(quality.argmax(),quality.shape)
    pitch=d[key]
    uv=np.stack([x[key],y[key]],1);angle0=angle[key];agreement=mm[(slice(None),)+key]
    moved=np.max(length(uv-np.c_[middle*(w/count),np.zeros(count)]))
    consistent=np.sum(agreement>1,axis=0)
    good=quality[key]>8. and np.min(consistent)>=2 and moved<min(.79,.98*width)
    top=p['images'][0].copy()
    for j,c in enumerate(uv):
        color=(70,242,124)if good else(35,182,244)
        cv2.circle(top,tuple(np.rint(c/step+origin).astype(int)),round(width*.245/step),color,1)
    return dict(center_delta=[a[key],b[key]],theta=angle0,pitch=pitch,frames=p['ids'],support=consistent,
        scores=agreement,delta=moved,quality=quality[key],adopt=bool(good),debug=top)
def targets():
    keys=[]
    for k in readlist():
        q=DATA/k
        for file in q.glob('volume??.json'):
            if any(v['kind']=='hvac'and v['feature']=='fan'and v['distinct_units']>1 for v in load(file)['findings']):
                keys.append(k);break
    return keys
def check(key):
    from machinery4 import volume_decisions
    from quick import gallery
    q=DATA/key;r=Roof(q);vs=volume_decisions(q)
    pictures=[]
    for t in load(q/'equipment.json')['candidates']:
        v=vs.get(t['id'],{})
        if v.get('kind')!='hvac' or v.get('distinct_units',0)<2 or v['arranged']!='along':continue
        p=fit(r,t,v['distinct_units'])
        if p:
            print(key,t['id'],v['distinct_units'],np.round([p['pitch'],p['quality'],p['delta']],2),p['adopt'])
            pictures.append((str(t['id']),p['debug']))
    if pictures:gallery(pictures,D/'docs'/(key.replace('/','_')+'_centers.jpg'),2,430,205)
if __name__=='__main__':
    ks=targets();commit(R/'fans.json',ks)
    for k in ks:check(k)
