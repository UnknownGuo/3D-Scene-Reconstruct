"""Apply existing calibrated multi-view air-space audit to actual first intersections.
Keep every short or one-view warning. A separate test protects independently identified contact points.
"""
from core import *
from observations import depth,Survey
import ctypes as ct,sys,subprocess
from exchange import MAT,EV
def kernel():
    src=ROOT/'coarse/v2/src/sight.cpp'
    req(sha(src)=='2a71cdf53104bfd238e03e1563808abd54da663a1f1127e3bd395f17b45ba272','unrecognized sight kernel')
    destination=P/'work'/('sight'+str(os.getpid())+'.so')
    subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(src),'-o',str(destination)],check=True)
    fn=ct.CDLL(str(destination)).score
    fn.restype=None;fn.argtypes=[ct.c_int]+[ct.c_void_p]*3+[ct.c_int]*2+[ct.c_void_p]*2
    destination.unlink();return fn
def votes(site,fn,x):
    x=np.ascontiguousarray(x,dtype=np.float32)
    step=np.arange(len(x)+1,dtype=np.int32)
    stats=np.zeros((len(x),4),np.uint16)
    for i,f in enumerate(Survey(site).cameras()):
        h,w=f['shape'];dep=depth(f);k=f['K']
        pose=np.r_[f['R'].ravel(),f['C'],k[0,0],k[1,1],k[0,2],k[1,2]].astype('f8')
        fn(len(x),x.ctypes.data,step.ctypes.data,pose.ctypes.data,w,h,dep.ctypes.data,stats.ctypes.data)
        if i%200==0:print(site,i,len(x),flush=True)
    return stats
def free(z):
    s,n,b,m=z.astype('i4').T
    k=np.array([int(i).bit_count() for i in range(256)])[b]
    return (n>=np.maximum(3,2.5*s+1))&(k>=2)&(m>=1)
def check(site,fn,folder):
    d=folder/site
    a=dict(np.load(d/'hits.npz'));x=a['location'];y=a['endpoint'];n=len(x)
    s=votes(site,fn,np.r_[x,y]);meet=s[:n];end=s[n:]
    strong=free(meet)
    # Known wall and tyre locations close to the ground use the stricter 30 cm first-intersection test.
    # A corroborated hit on a supported extremity is never excused by the column's coarser 1.25m guard.
    asset=(a['type']!=0)&a['confirmed']&(end[:,0]>=2)
    used=strong|asset;ev=a['source'];mat=a['material']
    choices={'all':np.ones(n,bool),'observed':ev==0,'inferred':ev==1,'placeholder':ev==2,
       'estimated':ev!=0,'estimated_dry':(ev!=0)&(mat!=MAT.index('water')),'water':mat==MAT.index('water'),'wheel':a['type']==1,
       'wall':a['type']==2,'background':a['type']==0}
    res={}
    for k,t in choices.items():
        res[k]=dict(total=int(t.sum()),strong=int((strong&t).sum()),dual_close_asset=int((asset&t).sum()),flagged=int((used&t).sum()),end_3=int((used&t&(end[:,0]>=3)).sum()),
         top_gap_m=float(a['depth_gap'][t&used].max(initial=0)),z_gap_m=float(a['z_gap'][t&used].max(initial=0)))
    np.savez(d/'support_exact.npz',xyz=x,endpoint=y,score=meet,target=end,strong=strong,asset=asset,ev=ev,mat=mat,face=a['face'],type=a['type'],confirmed=a['confirmed'],camera=a['camera'])
    save(d/'support_exact.json',dict(site=site,counts=res,source=sha(d/'hits.npz'),method=sha(__file__),result=sha(d/'support_exact.npz')))
    print('SUPPORT',site,'flagged on estimated',res['estimated'],'contacts',int((asset&(ev!=0)).sum()),'water',res['water']['strong'],flush=True)
if __name__=='__main__':
    fn=kernel()
    for site in sys.argv[2:]:check(site,fn,Path(sys.argv[1]))
