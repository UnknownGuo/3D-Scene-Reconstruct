"""Paired trained sectional vaults with and without separately editable equipment."""
from foundation import *
from audit import bundles
from join_policy import Scene,tri,add_hits,self_count
from assessment import screen_q,depth_test,table
from registered import Cameras,fuse,sample_views
from regions import grade_regions
from regular_mesh import write_and_check
from surface_review import evaluate
from trials import signature,check_trial
import profiles as pr,transfer,bays,continuous
import extrusions as ex,services_roof as sv
import time,traceback
W=Path(os.environ['W'])
def main(c,cam,scene,dest):
    t0=time.monotonic()
    site=c['site'];k=c['target'];d=Path('objects',k);out=dest/site/k;out.mkdir(exist_ok=True,parents=True)
    a=np.load(d/'samples.npz');U=a['U'];F=a['fold'];N=int(a['N'])
    parent=load(W/'experiments/prior'/site/k/'decision.json')
    need(np.array_equal(F,fold(U)) and np.array_equal(pr.sample(k)[0],U),'registered split')
    rows=cam.rows(c);Q=sh.from_geojson(c['roof'])
    O=np.load(d/'oof.npz')
    pred=np.full(len(U),np.nan);plain=pred.copy()
    records=[];pending=[]
    for i in (0,1,2,-1):
        test=F==i;X=U[~test]
        R=transfer.prepare(Q,X);label='fold%d'%i if i>=0 else 'full'
        need(R['kind']=='parallel'and clean(R)==load(d/(f'fit_fold{i}.json'if i>=0 else 'fit.json')),'base control')
        p=ex.profile(R,X)
        if i<0:
            evidence=sv.monitor_check(p,rows)
            save(out/'confirmed_segments.json',evidence)
            kept=[]
            for j,e in enumerate(evidence):
                r=p['segments'][j]
                if not e['clear'] and r['former_optional']:
                    p['unknown'].append(dict(r,reason='optional panel lacks multi-view support'));continue
                if not e['clear']:pending.append(j)
                kept.append(r)
            p['segments']=kept
        roof,wall,quality=ex.assemble(c,p)
        t,check=write_and_check(out/(label+'.npz'),roof,wall)
        params,solids,blocked=sv.services(p,X,roof,rows if i<0 else None)
        p.update(accessories=params,unconfirmed=blocked)
        qa={};npz={}
        for j,m in enumerate(solids):
            qa[j]=evaluate(*m)
            for nm,A in zip(('v','f','id'),m):npz['unit%d_%s'%(j,nm)]=A
        np.savez_compressed(out/(label+'_units.npz'),**npz)
        full=np.vstack([t]+[tri(m)for m in solids])
        need(not self_count(np.vstack([tri(wall),full])),'self contact')
        save(out/(label+'_model.json'),p);save(out/(label+'_surfaces.json'),dict(roof=check,units=qa))
        save(out/(label+'_shell.json'),quality)
        q=dict(fold=i,n_train=len(X),train_digest=signature(X),solid=quality['closed'],
               regular=check['passed']and all(j['passed'] for j in qa.values()),failed_segments=check['failed_segments'],
               main_elements=len(p['segments']),attachments=len(solids))
        records.append(q)
        print(k,label,len(solids),q['regular'],round(time.monotonic()-t0,2),flush=True)
        if i<0:break
        V=U[test]
        plain[test]=roofs_at(t,V);pred[test]=roofs_at(full,V)
        need(np.isfinite(pred[test]).all() and np.isfinite(plain[test]).all(),'uncovered fold')
        # Keep old gradient/clearance/gain checks via the unchanged projection operator
        # with the new exact sectional target and the same training samples.
        def solver(name,train,step):
            need(name==k and np.array_equal(X,train),'data contamination')
            from projected import envelope
            return envelope(Q,train,R,section=p)
        _,r=pr.evaluate(k,fold0=i,solver=solver)
        q.update(plain=stats(plain[test]-V[:,2]),main=stats(pred[test]-V[:,2]),screen={x:r[x] for x in ('ok','test','test_all','reject','agree','reference','slopes','zspan')})
    np.savez_compressed(out/'oof.npz',fold=F,U=U,pred=pred,plain=plain,old=O['old'],previous=O['z'])
    ref=W/'meta/regions'/site/k
    grades=grade_regions(U,F,pred,ref);noextra=grade_regions(U,F,plain,ref)
    save(out/'regions.json',grades);save(out/'plain_regions.json',noextra)
    before=scene.contacts(k,scene.bodies[k]);after=scene.contacts(k,np.vstack([tri(wall),full]))
    contact=dict(before=before,after=after,added=add_hits(before,after),self_count=0)
    raw=load(d/'display_check.json')
    models=dict(plain=fuse([wall[:2],roof[:2]]),new=fuse([wall[:2],roof[:2]]+[s[:2]for s in solids]))
    views=sample_views(c,models,rows,out)
    need({(q['role'],q['name']):q['n']for q in load(out/'views.json')['frames']}=={(q['role'],q['name']):q['n']for q in raw['frames']},'view drift')
    dep=depth_test(views,'new',raw['summary'])
    memo=dict(primary=depth_test(views,'plain',raw['summary']),declined=pending)
    score=stats(pred-U[:,2]);oldscore=stats(O['old']-U[:,2])
    extra=[]
    if pending:extra.append('unconfirmed_panels')
    if score['p90']>=oldscore['p90']:extra.append('no_p90_gain')
    fail=check_trial(c,parent,records,grades,dep,contact,extra)
    result=dict(status='measured',site=site,id=k,kind='parallel',passes=records,n=len(U),registered=c['registered'],
           regular=all(r['regular']for r in records),screen=screen_q(records[:3]),local_failed=grades['failed'],local_weak=grades['pending'],
           old_p90=parent['oof_p90'],coarse_p90=oldscore['p90'],score=score,plain_score=stats(plain-U[:,2]),
           depth=dep,contacts=contact,components=memo,boxes=len(solids),unknown=len(blocked)+len(p['unknown']),failures=fail,
           eligible01=not fail,eligible02=False,elapsed=time.monotonic()-t0)
    save(out/'result.json',result)
    print(k,'RESULT',score['p90'],dep['passed'],fail,grades['failed'],pending,flush=True)
if __name__=='__main__':
    dest=Path(sys.argv[1]);cam=Cameras();scene=Scene(bundles('.'),0)
    for k,c in load('inventory.json').items():
        if c['category']=='building'and load(Path('objects')/k/'fit.json')['kind']=='parallel':
            main(c,cam,scene,dest)
    save(dest/load('scene.json')['site']/'consumed.json',cam.receipts)
