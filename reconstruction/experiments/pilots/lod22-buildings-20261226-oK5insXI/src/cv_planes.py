"""Paired spatial cross-validation. Retain the original flat, admitted algorithm and saved model separately."""
from foundation import *
from meshcraft import assemble
import structure,profiles as pr
from audit import part,bundles
import gable
def continuous(R,delta=.22):
    T=R['T'];n,m=np.ceil(np.asarray(T['extent'])/delta).astype(int)+5
    lo=np.array(T['lo'])-2*delta;rot=np.array(T['R'])
    xy=(np.indices((m,n))[::-1].reshape(2,-1).T*delta+lo)@rot.T
    return dict(step=delta,R=rot,lo=lo,shape=(n,m),z=structure.predict(R,xy))
def main():
    c,j,A=runtime();k=c['target'];P=sh.from_geojson(c['roof'])
    U=A['U'];F=A['fold'];out=Path('cv');out.mkdir(exist_ok=True)
    need(np.array_equal(pr.sample(k)[0],U),'frozen split drift')
    z=dict(flat=np.full(len(U),c['z0']),main=np.full(len(U),np.nan),paired=np.full(len(U),np.nan))
    old=bundles(src(c['coarse']));v,f=part(old,k+'.roof');z['coarse']=roofs_at(v[f].astype(float),U)
    original=load('buildings.json')[k]['profile']
    reports=[]
    for i in range(3):
        test=F==i;train=U[~test];R=structure.learn(P,train)
        save(out/('shape_%d.json'%i),R)
        if original=='bounded':
            q=pr.smoothgrid(k,train);z['paired'][test]=pr.height(q,U[test,:2])
        elif original=='gable':
            _,q=gable.fit(pr.poly(k),train[:,:2],train[:,2]);need(q is not None,'reference gable unavailable')
            z['paired'][test]=gable.plane_z(U[test,:2],q)
        elif original=='upstream':
            z['paired'][test]=z['coarse'][test]
        else:raise ValueError(original)
        def solver(name,X,step):
            need(np.array_equal(train,X),'leak')
            return continuous(R)
        field,ev=pr.evaluate(k,fold0=i,solver=solver)
        np.savez_compressed(out/f'envelope_{i}.npz',**field)
        roof,opt,walls,qa=assemble(R,c);v,f,tag=roof;t=v[f].astype(float)
        np.savez_compressed(out/f'roof_{i}.npz',v=v,f=f,segment=tag)
        z['main'][test]=roofs_at(t,U[test])
        pred=structure.predict(R,U[test]);need(abs(pred-z['main'][test]).max()<.0005,'analytic mesh drift')
        cam=pr.camera(k,lambda x:roofs_at(t,x));agree=sum(x>y+.035 for _,x,y in cam)
        scores={name:stats(d[test]-U[test,2]) for name,d in z.items()}
        row=dict(fold=i,n_train=len(train),n_test=int(test.sum()),screen=ev,main_scores=scores,kind=R['kind'],solid_qa=qa,depth=dict(n=len(cam),agree=agree,raw=cam))
        reports.append(row);save(out/f'fold_{i}.json',row)
        print(k,i,R['kind'],'unchanged screen',ev['reject'],'mesh',np.round([scores['main']['median'],scores['main']['p90']],4),'depth',agree,len(cam),flush=True)
    scores={name:stats(d-U[:,2])for name,d in z.items()}
    R=structure.learn(P,U)
    save('shape.json',R)
    lab=structure.planes(R,U).argmin(1)
    if R.get('levels'):
        u=structure.local(R['T'],U)[:,0]
        for level in R['levels']:
            for step in level['steps']:lab+=2*(u>step['at'])
    if R['kind']=='deck':
        lab=np.sum((structure.local(R['T'],U)>R['center'])*np.array([1,2]),axis=1)
    bands={str(t):{key:stats(h[lab==t]-U[lab==t,2])for key,h in z.items()}for t in np.unique(lab)}
    save('cv.json',dict(folds=reports,scores=scores,bands=bands,all_coarse_pass=all(v['screen']['ok']for v in reports),
        same_fold_count=len(U),screen_sha=digest(Path(pr.__file__)),reference=original,
        note='paired is the admitted reference algorithm retrained on each fold, coarse is the frozen prior file. Envelope screen uses unmodified profiles.evaluate, mesh evaluated separately.'))
    np.savez_compressed(out/'predictions.npz',fold=F,U=U,region=lab,**z)
    print('all',k,{k:np.round([v['median'],v['p90'],v['p95']],4)for k,v in scores.items()},flush=True)
if __name__=='__main__':main()
