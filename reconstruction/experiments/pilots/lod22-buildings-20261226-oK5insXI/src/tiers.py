"""Keep vertically separated roof levels and remove hidden lids in one candidate shell.
The roof-band check is a diagnostic. It never replaces the complete fixed test sample.
"""
from foundation import *
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from meshcraft import compact,wall_loop,Shell,solid,skirt
from audit import part
from roofplanes import normalized
import profiles as pr
def component(v,f):
    e=np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]])
    count,idx=connected_components(coo_matrix((np.ones(len(e)),e.T),shape=(len(v),len(v))),directed=False)
    return count,compact(v,f[idx[f[:,0]]==idx[v[:,2].argmin()]])
def levels(c,old):
    if c['old_profile']!='upstream':return
    k=c['target'];v,f=part(old,k+'.roof');z=np.unique(v[:,2]);t=v[f].astype(float)
    if len(z)<2 or len(z)>15 or np.ptp(t[:,:,2],axis=1).max()>0 or z[1]-z[0]<.45:return
    ps=[sh.orient_polygons(sh.union_all(sh.polygons(t[t[:,0,2]==x,:,:2])))for x in z]
    p=ps[0]
    if not all(q.geom_type=='Polygon' and q.is_valid and not q.interiors for q in ps):return
    if not all(p.contains_properly(q) and all(q.disjoint(h)for h in ps[1:i])for i,q in enumerate(ps[1:],1)):return
    if p.symmetric_difference(sh.from_geojson(c['roof'])).area>.01:return
    return list(zip(ps,map(float,z)))
def bin_level(q,X,level):
    ix=sh.contains_xy(q.buffer(-.16),*X[:,:2].T)&(abs(X[:,2]-level)<1.25)
    y=X[ix]
    if not len(y):return y
    b=np.floor(y[:,:2]*4).astype('i8');order=np.lexsort((y[:,2],b[:,1],b[:,0]));b=b[order]
    start=np.r_[0,np.flatnonzero((np.diff(b,axis=0)!=0).any(1))+1];n=np.diff(np.r_[start,len(b)])
    return y[order[start+(n-1)//2]]
def sample(lv):
    q=lv[0][0];a,b=np.array(q.bounds).reshape(2,2);X,tr,_=pr.dataset();x=X[tr.query_ball_point((a+b)*.5,np.linalg.norm(a-b)*.5+.2)]
    upper=sh.union_all([q for q,z in lv[1:]])
    return [bin_level(q if i else q.difference(upper),x,z)for i,(q,z)in enumerate(lv)]
def supported(y,z0):
    n=len(y)
    if not n:return z0,0,False
    z=y[:,2]
    # Dominant narrow mode near the frozen deck. Reject arbitrary low façade returns.
    s=np.sort(z);m=np.searchsorted(s,s+.25,'right')-np.arange(n)
    j=np.argmax(m);a=np.median(s[j:j+m[j]])
    ok=abs(z-a)<.22
    bins=np.unique(np.floor(y[ok,:2]),axis=0)
    valid=ok.sum()>=10 and len(bins)>=3 and m[j]>=.15*n
    return (float(np.median(z[ok])) if valid else z0),int(ok.sum()),bool(valid)
def learn(lv,points,i):
    entries=[]
    for idx,((p,z),X)in enumerate(zip(lv,points)):
        y=X[fold(X)!=i];h,n,valid=supported(y,z)
        if idx and h<entries[0]['height']+.4:h=z;valid=False
        entries.append(dict(polygon=sh.to_geojson(p),z0=z,height=h,n_train=len(y),n_support=n,refit=valid,
               source='inferred',basis='frozen separated level and local roof band'if valid else 'inherited geometry; insufficient band'))
    return dict(kind='tiers',parts=[],optional=[],plates=entries,fold=i,source='inferred')
def diagnostic(P,X,z):
    upper=X[abs(X[:,2]-z)<1.5];h,n,valid=supported(upper,z)
    T=normalized(P,axes(P))
    return dict(kind='deck',T=T,center=np.array(T['extent'])*.5,planes=[[0.,0.,h]],parts=[],optional=[],levels=[],
                limited_support=True,n_support=n,n_band=len(upper),basis='dominant mode near existing deck' if valid else 'frozen height retained')
def assemble(R,c,old):
    k=c['target'];plates=R['plates'];z0=plates[0]['height']
    walls={};Q=sh.from_geojson(plates[0]['polygon'])
    for suffix in ('.core','.wall'):
        count,(v,f)=component(*part(old,k+suffix));need(count==len(plates),'level/component count')
        ring=wall_loop(v,f)
        need(sh.Polygon(v[ring,:2]).equals(Q),'base footprint mismatch')
        v[ring,2]=z0;walls[suffix]=(v,f)
    U=Shell();cut=[]
    for j,q in enumerate(plates[1:],1):
        p=sh.orient_polygons(sh.from_geojson(q['polygon']));cut.append(p);h=q['height']
        need(h>z0+.20,'inverted upper deck')
        U.face(p,lambda x:np.full(len(x),h),10+j)
        x=np.asarray(p.exterior.coords[:-1])
        U.put(skirt(np.c_[x,np.full(len(x),h)],z0),900+j)
    U.face(Q.difference(sh.union_all(cut)),lambda x:np.full(len(x),z0),10)
    roof=U.make();qa={s:solid(w,roof)for s,w in walls.items()}
    import checks
    for s,(v,f)in walls.items():
        t=np.vstack([v[f],roof[0][roof[1]]]).astype(float)
        need(not len(checks.intersect(t,t,True)[0]),'tier self contact')
    return roof,None,walls,qa
def audit(lv,points,models):
    report=[]
    for j,((q,z),Y)in enumerate(zip(lv,points)):
        r=dict(n=len(Y),area=q.area,prior_height=z,scope='secondary band only, never used for admission')
        if len(Y):
            a=np.array([m['plates'][j]['height'] for m in models])
            r.update(old=stats(Y[:,2]-z),model=stats(Y[:,2]-a[fold(Y)]))
        report.append(r)
    return report
