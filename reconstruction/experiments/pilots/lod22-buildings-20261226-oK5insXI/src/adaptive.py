"""Re-test a secondary, adjacent-sample roof hypothesis on difficult records only.
The original fit and release screen remain untouched. No secondary mesh may replace the main layer.
"""
from foundation import *
from localroof import Function,select,assemble,continuous
from registered import Cameras,sample_views,fuse,old_parts
from join_policy import tri,self_count,Scene
from meshcraft import wall_loop,solid
from audit import bundles,part
from collections import Counter
from hypothesis import underside
import profiles as pr
import time
def eligible(c,m,r):
    return c['category']=='building' and m['mesh_complete'] and not m['issues'] and not r['issues'] and not r['alt'] and (
        'validation_error'in m['reasons'] or 'family_unstable'in m['reasons']) and (
        not c['clipped'] and c['covered']>.52 and c['n']>250 and m['old']['p90']>.28 and m['method']not in ('tiers','parallel'))
def grade(c,m,scene,old,cams,regularise=False,stepped=False):
    k=c['target'];p=Path('objects')/k;d=p/('terrace_trial' if stepped else 'plane_trial' if regularise else 'adaptive');d.mkdir(exist_ok=True);c=dict(c,movable_intermediate=True)
    a=np.load(p/'samples.npz');X=a['U'];F=a['fold'];P=sh.from_geojson(c['roof'])
    o=np.load(p/'oof.npz');oldz=o['old']
    need(np.array_equal(F,fold(X)) and np.array_equal(X,o['U']),'incomparable bins')
    if c['registered']:need(np.array_equal(pr.sample(k)[0],X),'registered bins changed')
    result=dict(target=k,status='candidate_only',allowed=False,registered=c['registered'],reasons=[],folds=[],method='local_support',
        original=m['old'],single_model=m['main'],source='inferred',coverage=c['covered'],em=False,n=len(X))
    rec=result['folds'];reject=result['reasons'];pred=np.full(len(X),np.nan)
    if stepped:
        import terrace
        Q,result['seam']=terrace.outline(c,load('inventory.json'))
    for i in [0,1,2,-1]:
        use=F!=i;U=X[use]
        base=load(p/('fit.json' if i<0 else f'fit_fold{i}.json'))
        if stepped:
            need(base['kind']=='deck','inconsistent base for height separation')
            roof,walls,qa,notes,field=terrace.solve(c,Q,base,U)
            R=dict(kind='terrace',upper=base,lower=notes['height'],partition=notes['low_polygon'],
                   method='separate neighbouring height bands along an existing pair of eave vertices')
            why=dict(step_m=notes['gap_m'],train=len(U),low=notes['low'],misclassified=notes['wrong'])
        else:
            R,why=select(P,U,base)
        if regularise:
            from patchwork import CellField
            need(R['kind']=='compound_hip' and len(R['wings'])>1,'inconsistent intersecting wings')
            field=CellField(R,U)
            why['partition']=field.patches
        elif not stepped:field=Function(R,U)
        label='full' if i<0 else 'fold%d'%i
        save(d/(label+'.json'),dict(shape=R,training=why))
        try:
            if not stepped:roof,walls,qa,notes=assemble(c,P,field)
        except (IndexError,ValueError,sh.errors.GEOSException)as e:
            result.update(status='geometry_guard',guard=str(e)[:180],failed_pass=label)
            reject.append('secondary_mesh_not_usable')
            return result
        extra=notes.pop('unsupported_grid')
        v,f,t=roof
        np.savez_compressed(d/(label+'.npz'),roof_v=v,roof_f=f,roof_id=t,unknown_xy=extra)
        T=tri(roof)
        if i<0:break
        V=X[~use];Z=roofs_at(T,V);need(np.isfinite(Z).all(),'uncovered validation bin')
        pred[~use]=Z
        screen=None
        if c['registered']:
            def solver(key,train,step):
                need(key==k and np.array_equal(U,train),'secondary training drift')
                return continuous(field)
            _,ev=pr.evaluate(k,fold0=i,solver=solver)
            screen={s:ev[s]for s in ('ok','reject','test','test_all','agree','zspan','slopes')}
        rec.append(dict(fold=i,method=R['kind'],wings=len(R.get('wings',[])),screen=screen,n_train=len(U),
           main=stats(Z-V[:,2]),old=stats(oldz[~use]-V[:,2]),diagnostics=notes))
    need(sum(q['main']['n'] for q in rec)==len(X),'secondary denominator error')
    report=stats(pred-X[:,2]);result.update(proposed=report,method=R['kind'],wings=len(R.get('wings',[])),geometry=qa,diagnostics=notes)
    np.savez_compressed(d/'oof.npz',U=X,fold=F,coarse=oldz,original=o['z'],proposed=pred)
    if any(q['method']!=R['kind'] for q in rec):reject.append('family_unstable')
    if any(q['main']['median']>.125 or q['main']['p90']>.30 for q in rec):reject.append('validation_error')
    if report['p90']>=m['main']['p90']or report['p90']>m['old']['p90']-.035 or report['median']>m['old']['median']:reject.append('no_paired_gain')
    if notes['max_distance']>1.6:reject.append('no_local_support')
    if any(r['wings']!=result['wings'] for r in rec):reject.append('wing_count_unstable')
    if stepped and not all(np.array_equal(r['diagnostics']['endpoints'],notes['endpoints'])for r in rec):
        reject.append('terrace_step_unstable')
    # Check the actual display surface. If its inherited skirt intersects a ground
    # triangle, try a separate, terrain-conforming foundation at exactly the same XY.
    wall=walls['.wall'];T0=np.vstack([tri(wall),T])
    clashes=scene.contacts(k,T0);result['initial_contact']=clashes;support=notes.get('foundation')
    if clashes and not reject and all(n in scene.static for n in clashes):
        u,g=wall;loop=u[wall_loop(u,g)]
        if np.ptp(loop[:,2])<1.e-6:
            try:
                W=sh.Polygon(loop[:,:2])
                adjusted,al=underside(W,float(loop[0,2]),c['base'],merge_nearby=.0001)
                unit=solid(adjusted,roof);Y=np.vstack([tri(adjusted),T])
                changed=scene.contacts(k,Y)
                need(not changed,'remaining contacts '+str(changed))
                need(not self_count(Y),'underside self contact')
                wall=adjusted[:2];T0=Y;support=al;clashes={}
                result.update(surface_retry='footprint fixed',candidate_unit=unit)
            except (ValueError,KeyError,IndexError,sh.errors.GEOSException)as e:
                result['surface_retry']=str(e)[:145]
    result['candidate_contact']=clashes;result['foundation']=support
    if clashes:reject.append('unresolved_contact')
    if not reject and self_count(T0):reject.append('self_contact')
    rows=cams.rows(c)
    if not rows:reject.append('no_registered_views')
    else:
        models=dict(coarse=old_parts(old,k),display=fuse([part(old,k+'.wall'),part(old,k+'.roof')]),
           proposed=fuse([wall[:2],roof[:2]]))
        depth=sample_views(c,models,rows,d);result['depth']=depth
        prior=load(p/'views.json')['summary']
        need(all(z.get('coarse')==prior[key].get('coarse')for key,z in depth.items()),'changed camera denominator')
        if not all(a and a['coarse']['n']>0 and a['proposed']['pct30']>max(a['coarse']['pct30'],a['display']['pct30']) for a in depth.values()):
            reject.append('depth_not_supported')
        if stepped and any(a and a['proposed']['within'+str(h)]<a['display']['within'+str(h)]
                           for a in depth.values()for h in [50,80]):
            reject.append('terrace_depth_tail')
    np.savez_compressed(d/'geometry.npz',wall_v=wall[0],wall_f=wall[1],roof_v=v,roof_f=f,roof_id=t)
    result.update(allowed=not reject,candidate_geometry=solid(wall,roof),score_type='development; all original bins and all original camera rays')
    return result
def revised(c,m,scene,old,cams):
    original=grade(c,m,scene,old,cams)
    if original.get('guard')=='insufficient local clearance' and m['method']=='deck':
        # A continuous surface may be bridging two locally observed elevations.
        # The failed fit and its reason remain available regardless of the retry.
        root=Path('objects')/c['target'];trial=root/'terrace_trial';folder=root/'adaptive'
        archive=root/'continuous_guard'
        shutil.copytree(folder,archive,dirs_exist_ok=True);save(archive/'evaluation.json',original)
        try:
            stepped=grade(c,m,scene,old,cams,stepped=True)
        except (ValueError,sh.errors.GEOSException,IndexError)as e:
            original['step_trial']=dict(used=False,error=str(e)[:180])
            return original
        save(trial/'evaluation.json',stepped)
        change=dict(used=stepped['allowed'],previous_guard=original['guard'],previous_pass=original['failed_pass'],
                    reasons=stepped['reasons'],path='terrace_trial/evaluation.json',previous='continuous_guard/evaluation.json')
        if stepped['allowed']:
            for z in trial.iterdir():
                if z.name!='evaluation.json'and z.is_file():shutil.copy2(z,folder/z.name)
            original=stepped
        original['step_trial']=change
        print('TERRACE',c['target'],change,flush=True)
        return original
    if not(original.get('method')=='compound_hip' and original.get('wings',0)>1):return original
    root=Path('objects')/c['target']
    test=root/'plane_trial'
    try:
        r=grade(c,m,scene,old,cams,True)
    except (ValueError,sh.errors.GEOSException,IndexError)as e:
        original['partition']=dict(used=False,error=str(e)[:170])
        return original
    save(test/'evaluation.json',r)
    def short(q):
        return dict(n=q['n'],p90=q.get('proposed',{}).get('p90'),median=q.get('proposed',{}).get('median'),
            review30=q.get('depth',{}).get('review',{}).get('proposed',{}).get('pct30'),
            faces=q.get('diagnostics',{}).get('triangles'),allowed=q['allowed'],reasons=q['reasons'])
    note=dict(local=short(original),regular=short(r),used=False)
    # Both alternatives are assessed against the same frozen evidence. Check for
    # a simpler surface and lower cross-validated tail before selecting the new fit.
    if r['allowed'] and r['proposed']['p90']<original['proposed']['p90'] and r['diagnostics']['triangles']<original['diagnostics']['triangles']:
        base=root/'adaptive';archive=root/'local_control'
        shutil.copytree(base,archive,dirs_exist_ok=True);save(archive/'evaluation.json',original)
        control=np.load(archive/'oof.npz');changed=np.load(test/'oof.npz')
        need(all(np.array_equal(control[k],changed[k])for k in ('U','fold','coarse','original')),'new plane partition drift')
        for key in ['primary','review']:
            need(original['depth'][key]['coarse']==r['depth'][key]['coarse'],'new plane camera drift')
        for path in test.iterdir():
            if path.name!='evaluation.json' and path.is_file():shutil.copy2(path,base/path.name)
        note['used']=True
        original=r
    original['partition']=note
    print('PLANES',c['target'],note,flush=True)
    return original
def main(redo):
    scene=load('scene.json');inv=load('inventory.json');base=load('transfer.json');views=load('review.json')
    db=bundles(src(scene['coarse']));preview=Scene(db,0);cams=Cameras();report={}
    for k,c in inv.items():
        if not eligible(c,base[k],views[k]):continue
        path=Path('objects')/k/'adjacent.json'
        if path.exists()and k not in redo and 'all'not in redo:
            report[k]=load(path);continue
        started=time.monotonic()
        info=revised(c,base[k],preview,db,cams)
        info['elapsed']=time.monotonic()-started;report[k]=info
        save(path,info)
        print('LOCAL',k,info['method'],info.get('wings'),round(info.get('proposed',{}).get('p90',-1),3),info['allowed'],info['reasons'],info.get('surface_retry',''),info.get('guard',''),round(info['elapsed'],2),flush=True)
    ledger=load('consumed.json')
    for n,v in cams.receipts.items():ledger.setdefault(n,{}).update(v)
    save('consumed.json',ledger);save('adaptive.json',report)
    print('SECONDARY',scene['site'],len(report),'admissible candidates',sum(x['allowed']for x in report.values()),Counter(y for x in report.values()for y in x['reasons']),flush=True)
if __name__=='__main__':main(sys.argv[1:])
