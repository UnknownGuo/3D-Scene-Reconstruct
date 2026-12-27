"""Same metre-block folds on every building. Compare existing roofs and keep all unsuccessful trials."""
from foundation import *
from audit import bundles,tris
from meshcraft import assemble
from cv_planes import continuous
import structure,profiles as pr,continuous as continuous_bays,bays
from collections import Counter
import traceback,time
def prepare(P,X):
    # Geometry-driven dispatch. The series detector demands several regular, parallel troughs.
    flags=[]
    if len(X)>2500 and P.area>340. and P.area/P.minimum_rotated_rectangle.area>.83 and np.ptp(np.percentile(X[:,2],[5,95]))>.55:
        try:
            R=bays.learn(P,X)
            R['family_trials']=['parallel']
            return R
        except (IndexError,ValueError,ArithmeticError) as e:
            flags.append('series rejected: '+str(e)[:105])
    R=structure.learn(P,X)
    R['family_trials']=flags
    return R
def representation(R,P,X):
    if R['kind']=='parallel':return continuous_bays.envelope(P,X,R)
    return continuous(R)
def train_eval(c,d,old):
    c=dict(c,movable_intermediate=True)
    k=c['target'];P=sh.from_geojson(c['roof']);A=np.load(d/'samples.npz')
    U=A['U'];F=A['fold'];N=int(A['N']);nm=c['category']
    result=dict(target=k,site=c['site'],n=len(U),N=N,kind=nm,profile=c['old_profile'],registered=c['registered'],
        clipped=c['clipped'],covered=c['covered'],pilot=c['pilot'],reasons=[],issues=[],screen_pass=None,fit_complete=False,mesh_complete=False)
    if nm!='building':
        result['reasons']=['preserve_open_canopy' if nm=='canopy'else 'unconfirmed_structure']
        return result
    if c['clipped']:result['reasons'].append('boundary_clipped')
    if not c['registered']:result['reasons'].append('supplementary_only')
    if c['covered']<=.52:result['reasons'].append('low_coverage')
    if len(U)<60 or np.min(np.bincount(F,minlength=3))<8:
        result['reasons'].append('insufficient_folds');return result
    if P.geom_type!='Polygon' or not P.is_valid or P.interiors:
        result['reasons'].append('compound_footprint');return result
    oldz=roofs_at(tris(old,k+'.roof'),U)
    if not np.isfinite(oldz).all():
        result['issues'].append('old_missing_fixed_samples');result['missing']=int(np.isnan(oldz).sum());return result
    import tiers
    lv=tiers.levels(c,old)
    if lv:
        need(not c['registered'],'tier references require explicit registered adapter')
        upper=tiers.sample(lv)
    def learn(x,i):
        if lv:return tiers.learn(lv,upper,i)
        try:return prepare(P,x)
        except ValueError as e:
            if str(e)!='no supported planes':raise
            return tiers.diagnostic(P,x,c['z0'])
    def mesh(r):
        return tiers.assemble(r,c,old) if lv else assemble(r,c)
    record=[];z=np.full(len(U),np.nan);models=[];solutions=[]
    if c['registered']:
        need(np.array_equal(pr.sample(k)[0],U),'spatial split changed')
    for i in range(3):
        test=F==i;X=U[~test]
        R=learn(X,i);models.append(R['kind']);solutions.append(R)
        save(d/f'fit_fold{i}.json',R)
        def read(h):return stats(h-U[test,2])
        # Evaluate the serialized upper roof, not a smoothed analytic surrogate.
        try:
            roof,opt,wall,qa=mesh(R);v,f,tag=roof
            zz=roofs_at(v[f].astype(float),U[test]);need(np.isfinite(zz).all(),'missing reconstructed roof hits')
            used='mesh'
        except (ValueError,KeyError,IndexError,sh.errors.GEOSException) as e:
            if lv:raise
            result['issues'].append('geometry_fold%d: '%i+str(e)[:150])
            zz=(bays.predict(R,P,U[test,:2])if R['kind']=='parallel'else structure.predict(R,U[test]))
            used='unstitched_diagnostic'
        z[test]=zz
        if c['registered']:
            def solver(name,y,step):
                need(np.array_equal(y,X),'unexpected training sample')
                return representation(R,P,X)
            _,test0=pr.evaluate(k,fold0=i,solver=solver)
            screen={x:test0[x]for x in ('ok','reject','test','test_all','reference','agree','zspan')}
            screen['cameras']=len(test0['depth'])
        else:screen=None
        record.append(dict(fold=i,n_train=len(X),n_test=int(test.sum()),old=read(oldz[test]),main=read(zz),method=R['kind'],score_surface=used,screen=screen))
    need(np.isfinite(z).all() and sum(f['n_test']for f in record)==len(U),'failed cross-fold')
    R=learn(U,-1);save(d/'fit.json',R)
    if lv:result['roof_band']=tiers.audit(lv,upper,solutions)
    if any(r.get('limited_support')for r in [*solutions,R]):result['reasons'].append('insufficient_plane_support')
    np.savez_compressed(d/'oof.npz',z=z,old=oldz,U=U,fold=F)
    oldscore=stats(oldz-U[:,2]);score=stats(z-U[:,2])
    result.update(fit_complete=True,method=R['kind'],folds=record,main=score,old=oldscore,
        screen_pass=all(q['screen']['ok']for q in record)if c['registered']else None)
    if not all(t==R['kind'] for t in models):result['reasons'].append('family_unstable')
    if not all(q['main']['median']<=.125 and q['main']['p90']<=.30 for q in record):result['reasons'].append('validation_error')
    if score['p90']>=oldscore['p90']:result['reasons'].append('no_p90_gain')
    if result['screen_pass'] is False:result['reasons'].append('prior_screen')
    if c['old_status']!='joined':result['reasons'].append('existing_joint_gap')
    try:
        roof,opt,walls,qa=mesh(R)
        m={'roof_v':roof[0],'roof_f':roof[1],'roof_id':roof[2]}
        for s,(v,f) in walls.items():m[s[1:]+'_v']=v;m[s[1:]+'_f']=f
        if opt is not None:m.update(extra_v=opt[0],extra_f=opt[1],extra_id=opt[2])
        np.savez_compressed(d/'geometry.npz',**m)
        result.update(mesh_complete=True,full_geometry=qa,
                   fit_all=stats(roofs_at(roof[0][roof[1]].astype(float),U)-U[:,2]))
    except (ValueError,IndexError,KeyError,sh.errors.GEOSException) as e:
        result['issues'].append('geometry_all: '+str(e)[:150])
    return result
def main(redo):
    idx=load('inventory.json');conf=load('scene.json');old=bundles(src(conf['coarse']));rows={}
    for k,c in idx.items():
        d=Path('objects')/k;f=d/'fit_report.json'
        if f.exists() and 'all'not in redo and k not in redo:
            rows[k]=load(f);continue
        t=time.time()
        try:q=train_eval(c,d,old)
        except Exception as e:
            traceback.print_exc()
            q=dict(target=k,site=c['site'],kind=c['category'],fit_complete=False,mesh_complete=False,
                profile=c['old_profile'],issues=['exception: '+repr(e)[:200]],reasons=['failed_fit'],n=c['n'],N=c['N'],registered=c['registered'],pilot=c['pilot'])
        q['elapsed_s']=time.time()-t;save(f,q);rows[k]=q
        print(k,c['n'],q.get('method','-'),'%.3f->%.3f'%(q['old']['p90'],q['main']['p90']) if q['fit_complete'] else '-',q['reasons'],q['issues'][:1],'%.1fs'%q['elapsed_s'],flush=True)
    save('transfer.json',rows)
    print('COMPLETE',len(rows),'fit',sum(r['fit_complete'] for r in rows.values()),'mesh',sum(r['mesh_complete']for r in rows.values()),'issues',sum(bool(r['issues'])for r in rows.values()),Counter(r.get('method') for r in rows.values()),flush=True)
if __name__=='__main__':main(sys.argv[1:])
