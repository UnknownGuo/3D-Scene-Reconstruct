"""Post-freeze diagnostic only. A tier model follows the original level-specific training path.
Never consult photo checks or the review action for fitting. No promotion or change to the first run.
"""
from fresh import *
from policy import O
from seal import verify_result
import tiers
def recover(k,c,db,folder):
    d=Path('objects')/k
    ref=load(d/'fit_report.json');need(ref['method']=='tiers' and not c['registered'],'not a tier diagnostic')
    levels=tiers.levels(c,db);need(levels,'no frozen level structure')
    band=tiers.sample(levels)
    with np.load(d/'oof.npz')as a:
        U,F=a['U'],a['fold'];baseline=a['old'];previous=a['z']
    need(np.array_equal(fold(U),F),'different split')
    result=[];pred=np.full(len(U),np.nan)
    for i in (0,1,2,-1):
        R=tiers.learn(levels,band,i)
        target=load(d/('fit.json' if i==-1 else f'fit_fold{i}.json'))
        need(clean(R)==target,'tier parameters mismatch')
        geom,_,wall,qa=tiers.assemble(R,c,db)
        v,f=wall['.wall'];parts=dict(roof=geom,wall=(v,f,np.full(len(f),900,'i')))
        loc=folder/('full'if i<0 else f'fold{i}')
        o=save_parts(loc/'upstream',parts);report=check_geometry(o)
        if i>=0:
            test=U[F==i]
            need(np.allclose(heights(o,test),previous[F==i],rtol=0,atol=1e-6),'cannot reproduce prior tier test')
        model,log=checked(o,U[F!=i]);new=save_parts(loc/'linked',model)
        if i>=0:
            pred[F==i]=heights(new,test);need(np.isfinite(pred[F==i]).all(),'uncovered')
        result.append(dict(fold=i,locked_model=True,closed=report['closed'],training=[hashlib.sha256(np.ascontiguousarray(y[fold(y)!=i]).view('u1')).hexdigest()for y in band],linked=log))
    np.savez_compressed(folder/'paired.npz',U=U,fold=F,previous=previous,pred=pred)
    stats0=[stats(pred[F==i]-U[F==i,2])for i in range(3)]
    return dict(status='reproduced',levels=len(levels),training=result,before=stats(previous-U[:,2]),after=stats(pred-U[:,2]),folds=stats0,
       all_height=all(z['median']<=.125 and z['p90']<=.30 for z in stats0))
def run_tiers(site):
    root=W/'survey'/site/'v1';rec=verify_result(root)
    path=W/'products/phase3'/site/'detail'/site;os.chdir(path)
    db=bundles(src(load('scene.json')['coarse']));inv=load('inventory.json')
    parent=O/'tier_replay'/site;parent.mkdir(parents=True,exist_ok=True)
    items=[]
    for k,row in load('transfer.json').items():
        if row.get('method')!='tiers':continue
        folder=parent/k;folder.mkdir(exist_ok=True)
        v=dict(id=k,source='inferred',admissible=False,scope='post-freeze implementation diagnostic, supplementary only')
        try:v.update(recover(k,inv[k],db,folder))
        except Exception as e:
            traceback.print_exc();v.update(status='failed',error=repr(e))
        items.append(v);save(folder/'case.json',v);print(k,v['status'],v.get('all_height'),v.get('error'),flush=True)
    need(verify_result(root)==rec,'frozen drift')
    save(parent/'summary.json',items)
if __name__=='__main__':run_tiers(sys.argv[1])
