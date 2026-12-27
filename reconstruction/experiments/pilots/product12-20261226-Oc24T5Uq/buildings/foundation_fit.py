"""Compare fixed bottom rims and exact terrain, with diagnostic high/low alternatives."""
from base import *
sys.path.insert(0,str(P/'terrain'))
from sampler import Terrain as TerrainSource
def Terrain(site,root=None):
    if root is None:root=P/'terrain'/os.environ.get('P12_TERRAIN','out')
    return TerrainSource(site,root)
def rim_groups(v,f):
    n=normal(v,f)
    # Downward faces include soffits and lower caps. Isolate connected patches
    # for inspection instead of treating every overhang as a ground footprint.
    ids=np.flatnonzero(n[:,2]<-.025*np.linalg.norm(n,axis=1))
    g=f[ids]
    e,i,c=edges(g)
    pp=np.argsort(i);fork=np.flatnonzero(np.diff(i[pp])==0)
    x,y=pp[fork]//3,pp[fork+1]//3
    m,labels=connected_components(coo_matrix((np.ones(len(x)),(x,y)),shape=(len(g),)*2),directed=False)
    top,k=np.unique(i,return_index=True)
    border=labels[k[c==1]//3]
    for j in range(m):
        group=ids[labels==j]
        rim=e[c==1][border==j]
        if len(rim):yield group,rim
def samples(v,rim,step=.20):
    a,b=v[rim.T]
    count=np.maximum(1,np.ceil(np.linalg.norm((b-a)[:,:2],axis=1)/step).astype(int))
    i=np.repeat(np.arange(len(a)),count)
    t=(np.arange(len(i))-np.repeat(np.cumsum(count)-count,count)+.5)/count[i]
    return a[i]+(b[i]-a[i])*t[:,None]
def classify(v,f,ground):
    out=[];small=[];minv=v[:,2].min()
    a=normal(v,f)[:,2]
    for group,rim in rim_groups(v,f):
        p=samples(v,rim)
        qq=ground.query(p[:,:2]);z=qq['z'];delta=p[:,2]-z;finite=np.isfinite(delta)
        rz=np.quantile(p[:,2],[0,.5,1]);area=-a[group].sum()*.5
        low=rz[0]-minv<.85 or (finite.any()and np.nanquantile(delta,.1)<.25)
        k=dict(n=len(p),covered=int(finite.sum()),area=area,low_z=rz.tolist(),adjacent_to_low=bool(low),edge_count=len(rim))
        if finite.any():
            k.update(dict(zip(('min','p10','p50','p90','max'),np.nanquantile(delta,[0,.10,.5,.90,1]).tolist())))
            k.update(n_gaps=int((delta>.01).sum()),n_above25=int((delta>.25).sum()),n_below25=int((delta<-.25).sum()),evidence=Counter(qq['evidence'][finite].tolist()))
        out.append((group,rim,k))
    return out
def flag(roots):
    rows=[]
    for site in SITES:
        t=P/'terrain/out'/site/'ready.json'
        if not t.exists():print('missing',site);continue
        ground=Terrain(site)
        for p in sorted((roots/site).glob('*.npz')):
            q=read(p)
            if q['kind']!='building':continue
            v,f=q['v'],q['f']
            for i,(_,_,x)in enumerate(classify(v,f,ground)):
                rows.append(dict(site=site,id=p.stem,index=i,terrain=ground.version,**x))
        limits=[r for r in rows if r['site']==site and r['adjacent_to_low']and r['covered']]
        if not limits:continue
        print(site,len(limits),'rim samples',sum(t['n']for t in limits),'gap >.25',sum(t['n_above25']for t in limits),
              'buried >.25',sum(t['n_below25']for t in limits),
              'worst',[(q['id'],round(q['max'],2),round(q['min'],2))for q in sorted(limits,key=lambda x:-x['max'])[:3]],
              'caps',len([r for r in rows if r['site']==site]))
    return rows
if __name__=='__main__':save(M/sys.argv[2],flag(M/sys.argv[1]))
