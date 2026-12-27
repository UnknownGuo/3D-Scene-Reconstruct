"""Independent rectangular service-roof hypotheses fitted to repeated positive
departures. The underside is explicitly inferred and separated from the roof.
Completely unsupported gaps are not filled or classified as ventilation."""
from foundation import *
import extrusions as ex
from rhythm import local,back
from scipy.ndimage import maximum_filter
from regular_roof import box_world
from meshcraft import Shell,solid
from join_policy import self_count,tri
from audit import clip_pairs

def scan(p,X):
    uv=local(p['T'],X);u,v=uv.T
    res=X[:,2]-ex.height(p,uv)
    a,b,c,d=p['limits']
    keep=(u>a+.14)&(u<b-.14)&(v>c+.14)&(v<d-.14)
    g=.25
    pos=np.floor(uv/g).astype(int)
    sz=np.ceil(np.array(p['T']['extent'])/g).astype(int)+2
    def integral(mask):
        mat=np.zeros(sz,dtype='i')
        np.add.at(mat,tuple(pos[keep&mask].T),1)
        return np.pad(mat.cumsum(0).cumsum(1),((1,0),(1,0)))
    halo=integral((res>.32)&(res<3.5));occ=integral(res<.20)
    def count(arr,w,h):
        return arr[w:,h:]+arr[:-w,:-h]-arr[:-w,h:]-arr[w:,:-h]
    hits=[]
    for w,h in sorted({(w,h)for w in [3,4,5,6,8,10,12]for h in [5,8,12,16,22,30,39,50,64]} |
                      {(h,w)for w in [3,4,5,6,8,10,12]for h in [5,8,12,16,22,30,39,50,64]}):
        if w>=sz[0]or h>=sz[1]:continue
        evidence=count(halo,w,h);neg=count(occ,w,h)
        rank=evidence-2.0*neg-.18*w*h
        valid=(evidence>=max(15,.28*w*h))&(neg<=.23*evidence)&(rank>=8.)
        if not valid.any():continue
        good=valid&(rank==maximum_filter(rank,size=(5,5)))
        idx=np.argwhere(good)
        for i,j in idx[rank[good].argsort()[::-1][:15]]:
            hits.append((float(rank[i,j]),i*g+.012,(i+w)*g-.012,j*g+.012,(j+h)*g-.012))
    return sorted(hits,reverse=True),uv,res
def prism(p,q):
    poly=box_world(p['T'],[q['x'][0],q['y'][0]],[q['x'][1],q['y'][1]])
    S=Shell()
    z=q['top'];z0=q['bottom']
    S.face(poly,lambda x:np.full(len(x),z),1)
    S.face(poly,lambda x:np.full(len(x),z0),2,True)
    corners=sh.get_coordinates(poly)[:4]
    for b,a in zip(corners,np.roll(corners,1,axis=0)):
        S.panel(np.r_[b,z],np.r_[a,z],np.r_[a,z0],np.r_[b,z0],3)
    v,f,t=S.make()
    quality=solid((v,f[t!=1]),(v,f[t==1]))
    need(quality['closed'] and not self_count(v[f].astype(float)),'bad accessory shell')
    return v,f,t
def services(p,X,roof,rows=None):
    hits,uv,res=scan(p,X);u,v=uv.T
    chosen=[];blocked=[];peers=[];used=[]
    from perimeter import counts
    a,b,c,d=p['limits']
    for score,x0,x1,y0,y1 in hits:
        if len(chosen)>=28:break
        if not (a+.08<x0<x1<b-.08 and c+.08<y0<y1<d-.08):continue
        if any(not(x1<l or x0>r or y1<bot or y0>top)for l,r,bot,top in used):continue
        take=(u>=x0)&(u<=x1)&(v>=y0)&(v<=y1);high=take&(res>.3)
        if high.sum()<14 or high.sum()<.68*take.sum():continue
        z=np.median(X[high,2]);inlier=abs(X[high,2]-z)<.24
        if inlier.mean()<.59:continue
        grid=np.mgrid[x0:x1:complex(0,max(7,int(np.ceil((x1-x0)/.15)))),y0:y1:complex(0,max(7,int(np.ceil((y1-y0)/.15))))].reshape(2,-1).T
        zmin=float(max(ex.height(p,grid)))
        if z<zmin+.105:continue
        if min(z-zmin,.20)<.08:continue
        record=dict(x=[x0,x1],y=[y0,y1],n=int(take.sum()),n_supported=int(high.sum()),n_flat=int(inlier.sum()),top=z,
                    bottom=max(zmin+.04,z-.22),source='inferred',support='unknown',classification='raised linear element' if max(x1-x0,y1-y0)>3*min(x1-x0,y1-y0) else 'raised block',
                    note='upper surface inferred from training samples; thickness and clearance unobserved, not an equipment identification')
        m=prism(p,record);T=tri(m)
        if clip_pairs(T,tri(roof))or any(clip_pairs(T,tri(other))for other in peers):continue
        if rows is not None:
            primary=[r for r in rows if r['role']=='primary']
            xyz=np.c_[back(p['T'],grid),np.full(len(grid),z)]
            v0=counts(xyz,primary,.25)
            vote=(v0['yes']>=2);no=(v0['beyond']>=2)
            record['agree2']=float(vote.mean());record['beyond2']=float(no.mean())
            if vote.mean()<.5 or no.mean()>.32:
                if len(blocked)<50:blocked.append(dict(**record,reason='weak multi-view support'))
                continue
        peers.append(m);chosen.append(record);used.append((x0,x1,y0,y1))
    return chosen,peers,blocked
def monitor_check(p,rows):
    from perimeter import counts
    primary=[r for r in rows if r['role']=='primary']
    evidence=[]
    for k,q in enumerate(p['segments']):
        a,b=q['x'];c,d=q['y']
        grid=np.mgrid[a+.07:b-.07:21j,c+.05:d-.05:9j].reshape(2,-1).T
        xyz=np.c_[back(p['T'],grid),ex.cap(p,q,*grid.T)]
        votes=counts(xyz,primary,.25)
        yes=(votes['yes']>=2).mean();no=(votes['beyond']>=2).mean()
        evidence.append(dict(index=k,agree2=yes,beyond2=no,clear=bool(yes>=.50 and no<=.30)))
    return evidence
