"""Select a single editable roof by spatial coverage, with disjoint visual review."""
from evidence_tools import *
from spans import centres,cells

def split_role(n):
    # Stable per-registration name, unaffected by the order of available cameras.
    return hashlib.sha256(('cover-v1|'+n).encode()).digest()[0] < 64
def points(p,rec):
    zone=cells(sh.from_geojson(rec['polygon']),p['z'].shape)
    top=rec['top'];base=rec['bottom'];z=p['z']
    take=zone&p['good']&(z>=max(base+.47*(top-base),top-min(6,max(1.9,(top-base)*.43))))&(z<=top+max(3,.18*(top-base)))
    xy=centres(take)
    if len(xy)<150 or len(xy)<zone.sum()*.65:return None
    xyz=np.column_stack((xy,z[take]))
    return xyz,take
def samples(data,total=1200):
    # A reproducible spread over area, including non-rectangular outlines.
    if len(data)<=total:return data
    return data[np.sort(np.random.default_rng(108).choice(len(data),size=total,replace=False))]
def project_visible(xyz,f,margin=3):
    w,h=f[-2:]
    u=camera_xyz(xyz,f)
    good=(u[:,0]>=margin)&(u[:,0]<w-margin)&(u[:,1]>=margin)&(u[:,1]<h-margin)&(u[:,2]>.5)
    return u,good
def ztest(u,good,d,gate=.8):
    i=np.flatnonzero(good);x,y=u[i,:2].astype(int).T;seen=d[y,x]
    keep=good.copy();keep[i]=(seen>0)&(abs(u[i,2]-seen)<gate)
    return keep
def pick(rows,limit):
    """Greedy set cover with diminishing reward for repeated coverage."""
    avail=rows.copy();out=[]
    while avail and len(out)<limit:
        def score(k):
            r=avail[k];mask=r['seen']
            dist=min((np.linalg.norm(r['orientation']-s['orientation']) for s in out),default=.7)
            gain=np.where(count==0,4.,np.where(count==1,1.8,.12))[mask].sum()/len(mask)
            return (.23*r['score']+gain)*(.80+.20*min(1.,dist/.4))
        if not out:count=np.zeros_like(avail[0]['seen'],'i2')
        k=max(range(len(avail)),key=score)
        r=avail.pop(k);count+=r['seen'];out.append(r)
    def frac(n):
        return float((count>=n).mean()) if out else 0.
    return [{k:v for k,v in r.items() if k!='seen'} for r in out],dict(frac=frac(1),repeat=frac(2),views=len(out))
def choose_sets(rows):
    model,ms=pick([r for r in rows if not split_role(r['name'])],14)
    test,ts=pick([r for r in rows if split_role(r['name'])],5)
    if len(model)<4 or len(test)<2 or ms['frac']<.80 or ms['repeat']<.65 or ts['frac']<.60:return None
    names=[e['name'] for e in model+test]
    require(len(names)==len(set(names)),'duplicate camera')
    return dict(primary=model,review=test,summary=dict(model=ms,feedback=ts))
def find_tiles(q,key=None,limit=4):
    data=load(q.root/'assembly/inventory.json')
    targets=[r for r in data if r['cls']=='building' and r.get('support_group') and not r.get('clipped') and r['status']!='candidate' and (not key or key==r['id'])]
    if not targets:return []
    with np.load(q.root/'assembly/plane.npz') as a:p={k:a[k]for k in ['good','z']}
    groups=[]
    for r in sorted(targets,key=lambda v:-v['area'])[:max(16,4*limit)]:
        b=points(p,r)
        if b is None:continue
        pts=samples(b[0])
        groups.append((r,pts,[],np.median(pts,axis=0)))
    if not groups:return []
    expected={r['name']:r['z_sha'] for r in load(q.root/'depth.json')['frames']}
    for n,cam in q.fs.items():
        f=local(cam,q.o);w,h=f[-2:];d=None
        for r,pts,bucket,mid in groups:
            up=norm(f[2]-mid)
            if up[2]<.28 or f[2][2]<=r['top']+1:continue
            u,good=project_visible(pts,f)
            if good.mean()<.055:continue
            if d is None:
                require(n in q.allowed and sha(q.depth/(n+'.geometric.bin'))==expected[n],'depth signature')
                d=q.read_depth(n)
            seen=ztest(u,good,d)
            if seen.mean()<.05:continue
            xy=u[seen,:2]
            low,high=xy.min(0),xy.max(0)
            span=high-low
            if min(span)<25:continue
            lower=camera_xyz(np.c_[pts[seen,:2],np.full(seen.sum(),r['bottom'])],f)
            low=np.minimum(low,lower[:,:2].min(0));high=np.maximum(high,lower[:,:2].max(0))
            pad=max(18,max(span)*.08)
            crop=np.r_[np.maximum(0,np.floor(low-pad)),np.minimum([w,h],np.ceil(high+pad))].astype(int)
            weight=np.sqrt(np.prod(span)/(w*h))*(.55+.45*up[2])*np.sqrt(seen.mean())
            bucket.append(dict(name=n,crop=crop,score=weight,orientation=up,roof_in_frame=good.mean(),fraction=seen.mean(),seen=seen))
    result=[]
    for r,pts,rows,mid in groups:
        plan=choose_sets(rows)
        if not plan:continue
        a=plan['summary'];h=np.percentile(pts[:,2],90)-np.percentile(pts[:,2],10)
        # Rank roof sections with a clear, substantial relief signal and broad feedback coverage.
        score=(a['model']['repeat']+a['feedback']['frac'])*.45+min(1.,h/2.4)*.48+min(1.,np.sqrt(r['area'])/35)*.2
        a.update(probes=len(pts),relief=h,cameras=len(rows),rank=score)
        result.append((score,r,plan))
    return sorted(result,key=lambda t:(-t[0],t[1]['id']))[:limit]
def overhead(q,r,model,size=336):
    """Rectified from the selected photographs only. Value behind the roof is unknown."""
    with np.load(q.root/'assembly/plane.npz')as a:
        xyz,mask=points(dict(good=a['good'],z=a['z']),r)
    c,R,h=orient(sh.from_geojson(r['polygon']))
    uv=np.rint((xyz[:,:2]-c)@R*(size-10)/(2*max(h))+size/2-.5).astype(int)
    ii=np.full((size,size),-1,'i4');ii[uv[:,1],uv[:,0]]=np.arange(len(uv))
    d,nearest=nd.distance_transform_edt(ii<0,return_indices=True)
    y,x=np.where(d<max(2.,(size-10)*.45/(2*max(h))))
    sample=ii[tuple(nearest[:,y,x])]
    xyz2=np.c_[(np.c_[x,y]+.5-size/2)*(2*max(h))/(size-10)@R.T+c,xyz[sample,2]]
    best=np.zeros(len(sample));out=np.full((size,size,3),228,'u1')
    for m in model:
        name=m['name'];require(not split_role(name),'review image in overview')
        f=local(q.fs[name],q.o)
        u,inside=project_visible(xyz2,f)
        depth=q.read_depth(name);valid=ztest(u,inside,depth)
        weight=m['orientation'][2]*f[3][0,0]/np.maximum(.01,u[:,2])
        keep=valid&(weight>best)
        if not keep.any():continue
        a,b=u[keep,:2].astype(int).T
        out[y[keep],x[keep]]=read_input(q,name)[b,a];best[keep]=weight[keep]
    return out[::-1].copy(),float((best>0).mean())
def overview_row(q,r,plan,size=284):
    head,frac=overhead(q,r,plan['primary'],size)
    row=[head]
    for t in plan['primary'][:2]:
        x,y,X1,Y=t['crop'];row.append(clip_image(read_input(q,t['name'])[y:Y,x:X1],size))
    return np.hstack(row),frac
class TileEvidence(Evidence):
    def __init__(self,q,r,plan):
        self.q=q;self.rec=r;self.poly=sh.from_geojson(r['polygon'])
        self.initial=recover(q,r)
        self.model,self.review=plan['primary'],plan['review']
        require(len(self.model)>=4 and len(self.review)>=2 and all(not split_role(t['name'])for t in self.model) and all(split_role(t['name'])for t in self.review),'invalid camera partition')
        self.views={t['name']:t for t in self.model+self.review}
        require(len(self.views)==len(self.model)+len(self.review),'duplicate camera')
        self.cameras={n:local(q.fs[n],q.o) for n in self.views}
        self.pool={n:self.probe(n) for n in self.views}
        self.top,_=overhead(q,r,self.model)
    def inputs(self,count=3,size=384):
        return np.hstack([clip_image(self.top,size)]+[clip_image(self.pool[x['name']]['pic'],size)for x in self.model[:max(0,count-1)]])
if __name__=='__main__':
    q=Scene(path_for(*sys.argv[1:3]),False)
    where=X/'checks'/q.key/sys.argv[3]
    require(not where.exists(),'fresh check name')
    plans=find_tiles(q,limit=8)
    save(where/'cameras.json',plans)
    for score,r,plan in plans:
        log(r['id'],plan['summary'])
        row,f=overview_row(q,r,plan)
        writepic(where/(r['id']+'.png'),row);log(r['id'],'visible',f)
