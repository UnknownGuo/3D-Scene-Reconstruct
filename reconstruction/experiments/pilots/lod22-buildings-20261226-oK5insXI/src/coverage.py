"""Common support ledger. No labels from withheld data and no scoring only on predicted hits."""
from foundation import *
from perimeter import counts
from audit import bundles,part,solid,tris,clip_pairs
from rhythm import local
import checks
def surface_evidence(P,T,G,rows,d):
    m=sh.contains_xy(P,*G.T);a=G[m];h=roofs_at(T,a)
    need(np.isfinite(h).all(),'gap on interior samples')
    s=counts(np.c_[a,h],rows,.30)
    y=s['yes'];b=s['beyond'];f=s['front'];k=len(a)
    levels=np.where(y>=2,2,np.where(y==1,1,0))
    return dict(grid_step=d,samples=k,multi=int(sum(y>=2)),single=int(sum(y==1)),absent=int(sum(y==0)),
            clear_behind2=int(sum((b>=2)&(y==0))),foreground2=int(sum((f>=2)&(y==0))),
            ratio2=float(np.mean(y>=2)),sample_area=k*d*d,multi_area=float(sum(y>=2)*d*d)),dict(xy=a,h=h,level=levels,**s)
def grid(c,R,P,Q=None):
    d=.12 if P.area>1000 else (.10 if P.area>100 else .045)
    shape=P.union(Q)if Q else P
    # Keep the grid anchored to the frozen control, even when alternate bounds change.
    # Extend by whole sample steps. Never recompute a new starting corner from a proposal.
    base=np.asarray(P.bounds[:2])+.5*d
    lim=np.asarray(shape.bounds).reshape(2,2)
    lo=np.floor((lim[0]-base)/d).astype(int);hi=np.ceil((lim[1]-base)/d).astype(int)
    u,v=np.meshgrid(*[base[i]+np.arange(lo[i],hi[i])*d for i in range(2)],indexing='ij')
    return d,np.c_[u.ravel(),v.ravel()]
def audit_alt(c,R):
    d=bundles('.');k=c['target'];m,a,l=d
    alt=k+'.outline.'
    T=np.vstack([tris(d,alt+h)for h in ['wall','roof']])
    geom=solid(part(d,alt+'wall'),part(d,alt+'roof'))
    need({n for n in l[8]}=={alt+'wall',alt+'roof'},'wrong isolated variant')
    need(set(l[7])-set(l[0])==set(l[8]) and set(l[0])-set(l[7])=={k+'.wall',k+'.roof'},'nonlocal replacement')
    need(not set(l[1])&set(l[8]) and all(m[u]['source']=='inferred' for u in l[8]),'uncertainty leak')
    clash={}
    for name,cond in [('buildings',lambda u:u['cls']=='building'),('vehicles',lambda u:u['role']=='vehicle'),('ground',lambda u:u['role']in('ground','visible_veg','riser'))]:
        q=[tris(d,u)for u in l[7]if m[u]['parent_id']!=k and cond(m[u])]
        clash[name]=clip_pairs(T,np.vstack(q))if q else 0
    clash['self']=len(checks.intersect(T,T,True)[0])
    need(not any(clash.values()),('candidate conflict',clash))
    return dict(geometry=geom,contacts=clash,candidate_only=True,em=False)
def compare(c,R,F,P,Q,G=None):
    # One common XY domain. Paired alternative: support by the registered review views among
    # all union samples with reliable depth consistent with the extrapolated adjacent plane.
    import structure
    if G is None:G=np.load('perimeter.npz')
    xy=G['xyz'][:,:2];test=sh.contains_xy(P.union(Q),*xy.T)
    xyz=G['xyz'][test];a=sh.contains_xy(P,*xyz[:,:2].T);b=sh.contains_xy(Q,*xyz[:,:2].T)
    out={}
    for role in ['primary','review']:
        sub=[r for r in F if r['role']==role];q=counts(xyz,sub,.26)
        req=max(1,min(2,len(sub)))
        good=(q['yes']>=req)&(q['yes']>=q['beyond'])
        behind=(q['yes']==0)&(q['beyond']>=req)
        def score(m):
            return dict(n=int(m.sum()),compatible=int(np.sum(m&good)),unsupported=int(np.sum(m&behind)),
                lost=int(np.sum(~m&good)),other=int(np.sum(m&~(good|behind))),
                balanced=float((np.sum(m&good)+np.sum(~m&behind))/max(1,np.sum(good|behind))))
        out[role]=dict(views=len(sub),min_agree=req,n=len(xyz),compatible=int(sum(good)),beyond=int(sum(behind)),unknown=int(sum(~(good|behind))),
            fixed=score(a),candidate=score(b),cell_m2=G['d']**2)
    return out
def run():
    c,j,A=runtime();k=c['target'];R=load('fit.json');main=bundles('.');old=bundles(src(c['coarse']));P=sh.from_geojson(c['roof'])
    F=load('frames.json')['frames'];rows=[r for r in F if r['role']=='primary']
    ehd=R.get('boundary_alternative',False);Q=sh.from_geojson(load('proposal.json')['roof']) if ehd else None
    d,xy=grid(c,R,P,Q)
    surfaces=dict(coarse=tris(old,k+'.roof'),main=tris(main,k+'.roof'))
    if ehd:surfaces['boundary']=tris(main,k+'.outline.roof')
    elif R.get('optional'):
        extras=[tris(main,u) for u in main[2][8]]
        surfaces['enabled']=np.vstack([surfaces['main'],*extras])
    ledger={};G={}
    for key,t in surfaces.items():
        m,dat=surface_evidence(Q if key=='boundary' else P,t,xy,rows,d)
        ledger[key]=m
        for name,q in dat.items():G[key+'_'+name]=q
    print(k,'paired support two or more',[(key,round(q['ratio2'],4))for key,q in ledger.items()],flush=True)
    if ehd:
        ledger['boundary_audit']=audit_alt(c,R);ledger['reference_grid']=compare(c,R,F,P,Q)
        print(k,'boundary review',ledger['reference_grid']['review'],flush=True)
    if R['kind']=='parallel':
        alt=G['enabled_h']-G['main_h'];m=alt>.01
        ledger['addition']=dict(samples=int(m.sum()),plan_area_m2=float(m.sum()*d*d),
            multi_enabled=int((G['enabled_level'][m]==2).sum()),multi_main=int((G['main_level'][m]==2).sum()))
        u,v=local(R['T'],G['main_xy']).T;g=np.searchsorted(R['troughs'],v)
        ledger['parts']={}
        for key in np.unique(g):
            ii=key==g
            ledger['parts'][int(key)]=dict(samples=int(ii.sum()),multi=int((G['main_level'][ii]==2).sum()),
                 one=int((G['main_level'][ii]==1).sum()),absent=int((G['main_level'][ii]==0).sum()),candidate=int(np.sum(m&ii)))
    save('coverage.json',ledger);np.savez_compressed('coverage.npz',**G)
if __name__=='__main__':run()
