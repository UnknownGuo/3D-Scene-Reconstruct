"""Local road/ground planes from direct samples. Each test masks the whole square first."""
from basis import *
from scipy.spatial import cKDTree
import time
cfg=CFG['road']
SIZES=(5,9,19,39)
def raw_surface(s):
    g,p,a=inputs(s)
    ref=(a['src']==1)&(g['num']>=2)
    raw=np.where(ref,g['f'][1],np.nan).astype(float)
    return raw,(a['w']>0)|a['ambig'],ref&(a['cls']==2)

def plane(raw,water,targets,k,power=1.):
    """All arguments are in grid coordinates except heights. No precomputed heights accepted."""
    train=np.argwhere(np.isfinite(raw)&~water)
    n=len(targets)
    dst=np.full((n,8),np.nan)
    if len(train)<12 or not n:return dst
    rad=k/2+6.
    vad=max(64,min(400,int(np.pi*rad**2)))
    d,idx=cKDTree(train).query(targets,k=vad,distance_upper_bound=rad)
    near=(d[:,0]<=k/2+.5)&(d[:,11]<rad)
    # Water or ambiguous land in or directly beside the support stencil disqualifies the target.
    if water.any():
        wd=cKDTree(np.argwhere(water)).query(targets)[0]
        near&=wd>np.maximum(3,d[:,0]+1.)
    goodidx=np.flatnonzero(near)
    for j in range(0,len(goodidx),600):
        ii=goodidx[j:j+600]
        ids=idx[ii].clip(max=len(train)-1)
        t=train[ids];z=raw[tuple(t.transpose(2,0,1))]
        d0=d[ii]*.5;finite=np.isfinite(d0)
        x=(t-targets[ii,None])*.5
        X=np.concatenate((x,np.ones((*t.shape[:2],1))),axis=2)
        wt=(.36+np.square(d0))**(-power)
        wt[~finite]=0
        w=wt.copy();I=np.eye(3)*1e-8
        for _ in range(4):
            A=X.transpose(0,2,1)*w[:,None,:]
            beta=np.linalg.solve(A@X+I,A@z[:,:,None])[:,:,0]
            err=np.abs(z-(X@beta[:,:,None])[:,:,0])
            w=wt*np.minimum(1,.09/np.maximum(err,.001))
        agree=(err<.22)&finite
        ratio=agree.sum(1)/finite.sum(1)
        keep_rough=np.sqrt((wt*err**2*agree).sum(1)/np.maximum(1e-7,(wt*agree).sum(1)))
        angles=np.where(agree,np.arctan2(x[:,:,0],x[:,:,1]),np.inf)
        angles.sort(axis=1);nagree=agree.sum(1)
        angles[~np.isfinite(angles)]=np.repeat(angles[:,0]+2*np.pi,(~np.isfinite(angles)).sum(1))
        angles[nagree==0]=0
        gap=np.max(np.diff(np.c_[angles,angles[:,0]+2*np.pi],axis=1),axis=1)
        local=np.where(finite,np.minimum(err,.6),0.)
        # The raw ring cannot be split into opposing high and low levels.
        rms=np.sqrt((wt*local**2).sum(1)/wt.sum(1))
        out=(nagree>=12)&(ratio>=.8)&(gap<=np.deg2rad(168))&(np.linalg.norm(beta[:,:2],axis=1)<=.21)&(keep_rough<=.13)&(rms<=.18)
        dst[ii]=np.c_[np.where(out,beta[:,2],np.nan),rms,ratio,gap,d0[:,0],nagree,beta[:,:2]]
    return dst

def lock_windows(s):
    raw,water,hard=raw_surface(s)
    original=load(baseline(s)/'windows.json')
    # All original centres kept. Additional square centres selected on density alone in
    # non-overlapping cells. Splits are by 40 m spatial block, no repeated mask in a stratum.
    cases=[dict(x=w['x'],y=w['y'],k=int(2*w['side_m']),group=w['cohort'],source='original') for w in original]
    H,W=raw.shape
    for k in SIZES:
        n=k//2; width=k+6
        density=ndi.uniform_filter(hard.astype(float),k,mode='constant')
        avoid=np.zeros_like(hard)
        for row in cases:
            if row['k']==k:
                i,j=row['y'],row['x']
                avoid[max(0,i-k+1):i+k,max(0,j-k+1):j+k]=True
        for i in range(0,H-k+1,width):
            for j in range(0,W-k+1,width):
                y,x=np.mgrid[i+n:min(H-n,i+width-n),j+n:min(W-n,j+width-n)]
                if not y.size:continue
                use=(density[y,x]>=.80-1e-8)&~avoid[y,x]
                if not use.any():continue
                rv=np.where(use,density[y,x],-1.)
                loc=np.unravel_index(rv.argmax(),rv.shape)
                u,v=int(x[loc]),int(y[loc])
                group='test' if (u//80+v//80)%2 else 'develop'
                cases.append(dict(x=u,y=v,k=k,group=group,source='pavement'))
    path=target(s)/'road_windows.json'
    if path.exists():assert cases==load(path)
    else:save(path,cases)
    print('locked',s,Counter((r['k'],r['source'],r['group']) for r in cases),sha(path),flush=True)

def one_case(raw,water,case):
    y,x,k=case['y'],case['x'],case['k']
    H,W=raw.shape;d=k+9;ix=np.s_[max(0,y-d):min(H,y+d+1),max(0,x-d):min(W,x+d+1)]
    z=raw[ix].copy();wet=water[ix].copy()
    ty,tx=np.indices(z.shape)
    hole=(np.abs(ty-y+ix[0].start)<=k//2)&(np.abs(tx-x+ix[1].start)<=k//2)
    assert hole.sum()==k*k
    truth=z[hole];valid=np.isfinite(truth);z[hole]=np.nan;wet[hole]=False
    ring=ndi.binary_dilation(hole,iterations=4)&~hole&np.isfinite(z)
    rough=np.ptp(np.percentile(z[ring],[5,95])) if ring.any() else None
    r=plane(z,wet,np.argwhere(hole),k)
    covered=np.isfinite(r[:,0])
    err=abs(r[:,0]-truth)[valid&covered]
    rate=valid.mean();coverage=(covered&valid).sum()/max(1,valid.sum())
    return dict(**case,reference=rate,coverage=coverage,all_targets=covered.mean(),n=int(valid.sum()),scored=len(err),
        eligible=bool(rate>=.8 and coverage>=.8),rough=rough,
        err=np.percentile(err,[50,90,100]).tolist() if len(err) else None,
        near=np.percentile(r[covered,4],[50,90,100]).tolist() if covered.any() else None)

def evaluate(s):
    start=time.time()
    raw,water,hard=raw_surface(s)
    cases=load(target(s)/'road_windows.json');rows=[]
    for c in cases:
        surface=raw if c['source']=='original' else np.where(hard,raw,np.nan)
        rows.append(one_case(surface,water,c))
    res={};gate={}
    for k in SIZES:
        for name in ['original','develop','test']:
            a=[r for r in rows if r['k']==k and (r['source']==name or r['group']==name)]
            b=[r for r in a if r['reference']>=.8]
            valid=[r for r in b if r['eligible']]
            bad=[r for r in valid if r['err'][1]>.30]
            stat=dict(n=len(a),ref=len(b),valid=len(valid),over=len(bad),errors=quant([r['err'][1] for r in valid]),coverage=quant([r['coverage'] for r in b]))
            res[f'{k}-{name}']=stat
            print(k,name,len(a),len(b),len(valid),len(bad),stat['errors']['p50_p90_max'],flush=True)
        # Only the dedicated hard-ground stratum can promote a gap. Other results retained.
        gate[str(k)]=all(res[f'{k}-{co}']['valid']>=5 and res[f'{k}-{co}']['over']==0 and
                         res[f'{k}-{co}']['valid']>=.8*res[f'{k}-{co}']['ref'] for co in ['develop','test'])
    save(target(s)/'road_results.json',dict(windows=rows,summary=res,gates=gate))
    print('road',s,gate,'time',round(time.time()-start,1),flush=True)
if __name__=='__main__':
    for site in get_sites():lock_windows(site)
    for site in get_sites():evaluate(site)
