from raw import *
from build3 import split_old,vertices,meshes
from common import Scene,decode,groupfile
from geo import test_ground,bird
from structure import seams
from sky import Evidence
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import spsolve
def smooth(u,fixed,trend,targets,weight):
    ids,sub=np.unique(u,return_inverse=True);sub=sub.reshape(u.shape)
    ii=sub.ravel();jj=np.roll(sub,1,axis=1).ravel();n=len(ids)
    adj=coo_matrix((np.ones(len(ii)),(ii,jj)),shape=(n,n)).tocsr();adj=adj+adj.T
    w=weight+.00001
    W=np.bincount(ii,np.repeat(w,4))
    rhs=np.bincount(ii,np.repeat(trend*.00001+weight*targets,4))
    A=diags(np.asarray(adj.sum(1)).ravel()+W)-adj
    Z=fixed.copy();values=Z[ids];k=np.isfinite(values)
    if (~k).any():
        mat=A[~k];values[~k]=spsolve(mat[:,~k],rhs[~k]-mat[:,k]@values[k])
    assert np.all(np.isfinite(values))
    Z[ids]=values
    return Z
def pilot():
    from types import SimpleNamespace
    g=SimpleNamespace(w=30);i,j=np.indices((30,30));u=vertices(g,i.ravel(),j.ravel())
    y,x=np.indices((31,31));plane=(.03*y-.04*x+105).ravel()
    test=plane.copy();test.reshape(y.shape)[1:-1,1:-1]=np.nan
    mid=plane[u].mean(1)
    val=smooth(u,test,mid,mid,mid*0)
    assert abs(val-plane).max()<.0001
    a,holes,v=context();g=a['g']
    base=np.load('browse/work/A/floor.npz')['z'];good=a['strong']&np.isfinite(base)
    errors=[]
    for size in [7,21,41]:
        safe=(nd.minimum_filter(np.isfinite(base)&~a['water'],size+2,mode='constant')&good)
        rows,cols=np.where(safe);rng=np.random.default_rng(543)
        i,j=np.indices((size-1,size-1));u=vertices(SimpleNamespace(w=size-1),i.ravel(),j.ravel())
        for k in rng.choice(len(rows),min(32,len(rows)),replace=False):
            y=rows[k]-size//2;x=cols[k]-size//2
            truth=base[y:y+size,x:x+size].astype(float).ravel()
            boundary=truth.copy();boundary.reshape(size,size)[1:-1,1:-1]=np.nan
            t=np.full(len(u),np.nanmean(boundary))
            fit=smooth(u,boundary,t,t,t*0)
            assert np.array_equal(fit[np.isfinite(boundary)],boundary[np.isfinite(boundary)])
            errors.append(abs(fit-truth).reshape(size,size)[1:-1,1:-1].ravel())
        print('mask',size,'windows',min(32,len(rows)),'p50/90',np.percentile(np.concatenate(errors[-min(32,len(rows)):]),[50,90]))
    assert np.percentile(np.concatenate(errors),90)<.5
def constraints(a,h):
    q=np.load(cd/'raw.npz');e=Evidence();g=a['g'];s=e.scan.reshape(h.sum(),9,4).astype(int)
    z=a['d']['terrain'][h].astype(float);n=len(z)
    assert np.allclose(z-2,e.point[:,2])
    r,c=np.where(h)
    t=q['samples'];t=t[abs(t[:,1])<=.72];idx=t[:,0].astype(int)
    raw=np.zeros(n);ok=np.zeros(n,bool)
    for k in np.unique(idx):
        vals=t[idx==k,1]
        if len(vals)>=3 and np.ptp(vals)<=.35:
            raw[k]=np.median(vals);ok[k]=True
    raw_votes=s[np.arange(n),4+np.rint(raw*2).astype(int),0]
    peak=np.argmax(s[:,3:6,0]-np.array([.1,0,.1]),axis=1)+3
    count=s[np.arange(n),peak,0]
    # A single facade return must not assert ground. Require spatially continuous support.
    qual=np.zeros(g.shape,bool);qual[h]=count>=3
    multi=(count>=3)&(nd.uniform_filter(qual.astype(float),3)[h]>.32)&~a['water'][h]
    supported=ok&(raw_votes>=2)&~a['water'][h]
    target=z+np.where(supported,raw,.5*(peak-4))
    w=np.where(supported,2.0,np.where(multi,.35,0.))
    flag=np.where(supported,2,np.where(multi,1,0))
    hard=(s[:,:,1]>=np.maximum(3,s[:,:,0]*2.5+1))&(e.cover[s[:,:,2]]>=2)&(s[:,:,3]>=1)
    cap=z+np.where(hard.any(1),.5*(hard.argmax(1)-4)-.30,np.inf)
    return z,target,w,flag,cap,e
def run():
    a,h,v=context();g=a['g'];d=a['d'];r,c=np.where(h);u=vertices(g,r,c)
    src=Scene();src.work=Path('browse/work/A')
    used=np.zeros((g.h+1)*(g.w+1),bool);used[u]=True
    base,old=split_old(src,g,used.reshape(g.h+1,g.w+1))
    info={m['id']:m for m in get(src.work/'terrain.json')}
    for row,*_ in base:row['source']=info[row['id']]['source']
    z,target,w,flag,cap,e=constraints(a,h)
    print('areas all, visible by 0=interp,1=depth,2=raw+depth',np.bincount(flag)/4,np.bincount(flag[v[h]],minlength=3)/4)
    # A disagreement cannot be repaired by forcing a metre-scale pit into one cell.
    # Distribute bounded adjustments over free neighbours, logging irreconcilable constraints.
    targets=target.copy()
    Z=smooth(u,old.ravel(),z,targets,w)
    mid=Z[u[:,[0,2]]].mean(1);bad=mid>cap
    print('cap count',bad.sum())
    if bad.any():
        extra=bad.astype(float)*.9
        proposal=np.where(bad,np.maximum(mid-.42,cap),mid)
        mix=np.where(bad,(w*targets+extra*proposal)/np.maximum(w+extra,1e-6),targets)
        Z=smooth(u,old.ravel(),z,mix,w+extra)
        mid=Z[u[:,[0,2]]].mean(1)
    grad=np.max(abs(Z[u]-Z[np.roll(u,1,axis=1)]),axis=1)/g.s
    xyz=np.c_[g.xy(r,c),mid];air=e.free(xyz,hard=True)
    print('slopes',np.percentile(grad,[50,90,99,99.9,100]),'delta',np.percentile(abs(mid-z),[50,90,99,100]),'conflicts',air.sum(),'beyond',sum(abs(mid-z)>2.25))
    f=dict(np.load(src.work/'ground.npz'));floor=f['domain'].copy()
    known=floor&np.isin(f['cat'],[2,4,5]);dist,nn=nd.distance_transform_edt(~known,return_indices=True)
    colors=f['cat'][tuple(nn)]
    blurred=np.stack([nd.gaussian_filter((colors==k).astype('f'),2) for k in (2,4,5)])
    colors=np.array([2,4,5])[blurred.argmax(0)]
    cat=np.where(d['valid'],colors,colors+10)
    added=list(meshes(g,h.astype('u1')*3,cat,Z,src.config['tile_m']))
    for row,*_ in added:
        row.update(source='nomesh' if row['cat']>=10 else 'closure',id='Y'+row['id'][1:],cat=row['cat']%10,semantic_id=0,view_color=True)
    np.savez_compressed(cd/'fit.npz',r=r,c=c,prior=z,z=mid,source=flag,xy=xyz[:,:2],tentative=~d['valid'][h],distance=dist[h]*g.s,air=air,cap=cap,slope=grad,raw_target=target)
    print('core',h[d['core']].sum()/4,'vis',v[d['core']].sum()/4,'large change',sum(abs(mid-z)>.5)/4)
    for overlay in [False,True]:
        s=Scene();s.work=root/('work' if overlay else 'model')/'A'
        take=h if overlay else h&d['valid']
        rows=base+[x for x in added if overlay or x[0]['source']!='nomesh']
        groupfile(s,'terrain',rows)
        f['domain']=floor|take;f['cat'][take]=colors[take];f['under'][take]=True;f['estimated_class'][take]=True
        f['grade'][take]=mid[take[h]]
        np.savez(s.work/'ground.npz',**f)
        if not overlay:test_ground(s)
        m,types,height=bird(s,['terrain'],g)
        assert np.array_equal(m,f['domain']) and np.array_equal(types,f['cat'])
        assert not (m&~d['e']).any() and not (take&f['building']).any()
        prev=np.load(src.work/'floor.npz')['z'];err=np.max(abs(height[floor]-prev[floor]))
        assert err<.00025 and np.max(abs(height[take]-f['grade'][take]))<.00025
        print('overlay',overlay,'area',take.sum()/4,'prior error',err,'no mesh',sum(~d['valid'][take])/4,'miss',(d['e']&~m&~f['building']).sum()/4,'seams',seams(g,m,decode(s,'terrain')))
        if overlay:
            assert not (d['e']&~m&~f['building']).any()
            np.savez(s.work/'floor.npz',z=height)
            dump(s.work/'overlay_check.json',dict(temporary=True,added=take.sum()/4,nomesh=sum(~d['valid'][take])/4,inherited_change=err))
if __name__=='__main__':
 pilot();run()
