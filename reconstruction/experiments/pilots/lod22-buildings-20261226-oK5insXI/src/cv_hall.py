"""Unmodified coarse check AND real discontinuous roof mesh evaluation. Keep both, plus the exact old samples."""
from foundation import *
import bays,continuous as support
from meshcraft import assemble
from collections import Counter
def main():
    import profiles as pr
    case,j,A=runtime();k=case['target'];P=sh.from_geojson(case['roof']);U=A['U'];F=A['fold']
    data,N=pr.sample(k);need(np.array_equal(data,U),'unexpected sample')
    out=Path('cv');out.mkdir(exist_ok=True)
    reports=[]
    z={key:np.zeros(len(U))+np.nan for key in ['envelope','main','enabled']}
    z['flat']=np.full(len(U),case['z0'])
    if Path('legacy.npz').is_file():
        H=np.load('legacy.npz');z['facets']=roofs_at(H['v'][H['f']],U)
    seen=np.zeros(len(U),int)
    for i in range(3):
        test=F==i;train=U[~test]
        R=bays.learn(P,train);save(out/f'shape_{i}.json',R)
        # The old height-field test has no representation for a vertical step.
        # This is a separate serialized continuous counterpart, not an override of any test.
        q,ev=support.legacy_check(P,case,A,train,i,R)
        np.savez_compressed(out/f'envelope_{i}.npz',**q)
        z['envelope'][test]=pr.height(q,U[test,:2]);seen[test]+=1
        roof,opt,wall,qa=assemble(R,case)
        v,f,ids=roof
        t=v[f].astype(float)
        np.savez_compressed(out/f'roof_{i}.npz',v=v,f=f,segment=ids)
        z['main'][test]=roofs_at(t,U[test])
        enabled=t if opt is None else np.concatenate([t,opt[0][opt[1]]])
        z['enabled'][test]=roofs_at(enabled,U[test])
        def heights(x):
            unique,invert=np.unique(x,axis=0,return_inverse=True)
            return roofs_at(t,unique)[invert.ravel()]
        cameras=pr.camera(k,heights);agree=sum(x>y+.035 for _,x,y in cameras)
        scores={key:stats(h[test]-U[test,2])for key,h in z.items()}
        row=dict(fold=i,n_train=len(train),n_test=int(test.sum()),screen=ev,main_scores=scores,
            parallel_runs=len(R['troughs'])-1,period=R['period'],component_counts=Counter(p['kind']for p in R['parts']),
            hypotheses=[(x['kind'],x['row'],x['col'])for x in R['optional']],solid_qa=qa,
            depth=dict(n=len(cameras),agree=agree,raw=cameras),range=[v[:,2].min(),v[:,2].max()])
        reports.append(row);save(out/f'fold_{i}.json',row)
        print(i,'proxy',np.round(ev['test'],4),ev['reject'],'mesh',np.round([scores['main']['median'],scores['main']['p90']],4),'depth',agree,len(cameras),'parts',row['component_counts'],row['hypotheses'],flush=True)
    need(np.all(seen==1),'cross-validation coverage')
    np.savez_compressed(out/'predictions.npz',fold=F,U=U,**z)
    scores={k:stats(h-U[:,2])for k,h in z.items()}
    R=bays.learn(P,U);save('bays.json',R)
    # Use the same bands for all comparisons. Only the partition of the report uses the full data landmark positions.
    labels=np.searchsorted(R['troughs'],bays.local(R['T'],U)[:,1])
    bands={str(i):{key:stats(h[labels==i]-U[labels==i,2]) for key,h in z.items()}for i in np.unique(labels)}
    summary=dict(folds=reports,scores=scores,bands=bands,all_coarse_pass=all(row['screen']['ok'] for row in reports),
        same_fold_count=len(U),screen_sha=digest(Path(pr.__file__)),note='three spatial development folds. facets used full data historically, not a held-out baseline. enabled is for completeness diagnostics only. proxy is a separate bounded continuous geometry channel, not the stepped roof.')
    save('cv.json',summary)
    print('three spatial folds',summary['all_coarse_pass'],{k:np.round([a['median'],a['p90'],a['p95']],4) for k,a in scores.items()})
if __name__=='__main__':main()
