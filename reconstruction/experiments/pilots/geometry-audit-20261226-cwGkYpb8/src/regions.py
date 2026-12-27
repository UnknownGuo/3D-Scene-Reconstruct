"""Evaluation-only frozen region masks. Never use these masks to estimate a model."""
from foundation import *
from rhythm import local
import structure, hipset
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix
from collections import Counter

def clusters(x,r):
    if not len(x): return []
    p=cKDTree(x).query_pairs(r,output_type='ndarray')
    conn=coo_matrix((np.ones(len(p)),p.T),shape=(len(x),len(x)))
    n,labels=connected_components(conn,directed=False)
    return [np.flatnonzero(labels==j) for j in range(n)]

def freeze_reference(folder,site,k,save_to):
    """Use preexisting registration bands and the old campaign's roof zones.
    Elevated/low clusters are observations to inspect, NOT assertions of building truth.
    Deliberately independent of the proposal, including its predicted break position.
    """
    a=np.load(folder/'samples.npz');U,F,N=a['U'],a['fold'],int(a['N'])
    c=load(folder/'case.json')
    need(len(U)==c['n'] and (F==fold(U)).all(), 'sampling changed')
    roof=load(folder/'fit.json')
    if (folder/'adaptive/full.json').exists():
        other=load(folder/'adaptive/full.json')['shape']
        if other.get('wings'):roof=other
    ids=np.arange(len(U));regions={};small=[]
    def add(name,idx,critical=True):
        v=np.asarray(idx)
        if v.dtype==bool:v=np.flatnonzero(v)
        if not len(v):return
        need(name not in regions,'duplicate reference zone')
        regions[name]=v.astype('i')
        if not critical: small.append(name)
    add('all',ids);add('original',ids[:N])
    if N<len(U):
        add('low',ids[N:],critical=len(U)-N>=30)
        cuts=clusters(U[N:,:2],.62)
        for j,v in enumerate(cuts):
            if len(v)>=12 and len(cuts)>1:add('low_zone_%d'%j,N+v)
    if 'T' in roof:
        uv=local(roof['T'],U)
        if 'troughs' in roof:
            ind=np.searchsorted(roof['troughs'],uv[:,1])
            for n in np.unique(ind):add('span_%02d'%n,ind==n)
            for j,r in enumerate(roof.get('parts',[])+roof.get('optional',[])):
                a,b=r['x'];l,h=r['y']; m=(uv[:,0]>=a)&(uv[:,0]<=b)&(uv[:,1]>=l)&(uv[:,1]<=h)
                add('roof_feature_%02d'%j,m)
        elif roof.get('wings'):
            wing=hipset.all_z(roof,U).argmax(1)
            face=hipset.labels(roof,U)
            for j in np.unique(wing):
                add('wing_%02d'%j,wing==j)
                for f in np.unique(face[wing==j]):
                    ix=(face==f)&(wing==j)
                    add('wing_%02d_plane_%02d'%(j,f),ix,critical=ix.sum()>=10)
        elif roof.get('planes'):
            Z=structure.planes(roof,U)
            if Z.shape[1]>1:
                facet=Z.argmin(1)
                for j in np.unique(facet):add('plane_%02d'%j,facet==j)
            for j,r in enumerate(roof.get('levels',[])):
                group=np.searchsorted(sorted(s['at'] for s in r['steps']),uv[:,0])
                for g in np.unique(group):add('slope_%02d_band_%d'%(j,g),(group==g)&(Z.argmin(1)==r['side']))
            if Z.shape[1]==1 and N>=100:
                # Derive compact accessory reference masks from the pre-existing scene only.
                # Preserve unclassified points in the global and band denominators.
                z=U[:N,2]; ref=np.median(z)
                a=ids[:N][z>ref+.35]
                for i,ix in enumerate(clusters(U[a,:2],.50)):
                    if len(ix)>=12 and np.ptp(U[a[ix],:2],axis=0).min()>.35:
                        add('raised_observation_%02d'%i,a[ix])
    if roof.get('plates'):
        for j,a in enumerate(roof['plates']):
            p=sh.from_geojson(a['polygon'])
            add('plate_%02d'%j,sh.contains_xy(p,*U[:,:2].T))
    # Include fold support counts and distinct square-metre cells.
    info={}
    for key,index in regions.items():
        count=np.bincount(F[index],minlength=3)
        cells=[len(np.unique(np.floor(U[index[F[index]==i],:2]),axis=0))for i in range(3)]
        info[key]=dict(n=len(index),fold_n=count,fold_blocks=cells,critical=key not in small)
    save_to.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(save_to/'index.npz',**regions)
    save(save_to/'definition.json',dict(site=site,id=k,n=len(U),sample_digest=digest(folder/'samples.npz'),
        index_digest=digest(save_to/'index.npz'),regions=info,source='prior campaigns, fixed registered bands and diagnostic spatial clusters; not ground truth'))

def grade_regions(U,F,pred,ref,threshold=30):
    """Score fixed region members even if a candidate misclassified them.
    30 cells alone cannot qualify an area: require support on all three folds.
    """
    spec=load(ref/'definition.json')
    need(len(pred)==len(U)==spec['n'] and digest(ref/'index.npz')==spec['index_digest'],'reference mismatch')
    result={};miss=~np.isfinite(pred);bad=[];weak=[];absent=[]
    with np.load(ref/'index.npz') as masks:
        for name,x in spec['regions'].items():
            index=masks[name]
            need(x['n']==len(index),'reference cardinality')
            enough=(x['n']>=threshold and min(x['fold_n'])>=5 and min(x['fold_blocks'])>=2)
            def residual(i):
                n=int(miss[i].sum())
                if n or not len(i):return dict(n=len(i),miss=n,median=None,p90=None,passed=False)
                e=abs(pred[i]-U[i,2]);m,h=np.quantile(e,[.5,.9])
                return dict(n=len(i),miss=0,median=m,p90=h,passed=bool(m<=.125 and h<=.30))
            fs=[residual(index[F[index]==j])for j in range(3)]
            all0=residual(index)
            status='pass'
            if not enough and name not in ('all','original'):
                status='needs_evidence' if x['critical'] else 'sparse'
                (weak if x['critical'] else absent).append(name)
            elif not all(q['passed'] for q in fs) or all0['miss']:
                status='failed';bad.append(name)
            result[name]=dict(status=status,all=all0,folds=fs)
    required={'all','original'}
    if required-set(result):bad+=sorted(required-set(result))
    return dict(passed=not (bad or weak),failed=bad,pending=weak,sparse=absent,detail=result)

def freeze(dest):
    total=0;scene={};sensitivity={s:Counter() for s in (20,30,45)}
    for site in load(ROOT/'result.json')['scenes']:
        scene[site]=dict()
        for k,c in load(ROOT/'batch'/site/'inventory.json').items():
            if c['category']!='building':continue
            d=ROOT/'batch'/site/'objects'/k;out=dest/site/k
            freeze_reference(d,site,k,out);spec=load(out/'definition.json')
            scene[site][k]=digest(out/'definition.json');total+=spec['n']
            for key,x in spec['regions'].items():
                if key in ('all','original'):continue
                for n in sensitivity:
                    ok=x['n']>=n and min(x['fold_n'])>=5 and min(x['fold_blocks'])>=2
                    sensitivity[n]['regions']+=1;sensitivity[n]['supported']+=ok
                    sensitivity[n]['enough_n_but_clustered']+=bool(x['n']>=n and not ok)
    need(total==682175 and sum(map(len,scene.values()))==180,'fixed sample drift')
    save(dest/'locks.json',dict(records=scene,total=total,support=sensitivity,cutoff=30,fold_min=5,fold_blocks_min=2))
    print('Locked',total,'grid samples',sensitivity)
if __name__=='__main__':
    freeze(Path(sys.argv[1]))
