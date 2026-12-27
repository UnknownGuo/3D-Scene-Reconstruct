"""Fixed identity trial. An object that cannot be meshed never receives a surrogate CV score."""
from foundation import *
from assessment import depth_test,screen_q,PROXY,table,ROLES
from regions import grade_regions
import regular_v2 as rr,regular_mesh as rm,registered as rg
import profiles as pr
from audit import bundles,part
from join_policy import Scene,add_hits,tri
import localroof as lr
import time,traceback,hashlib
W=Path(os.environ['W'])
def signature(array):
    return hashlib.sha256(np.ascontiguousarray(array).view('u1')).hexdigest()
def registered_test(c,X,i,m):
    if not c['registered']:return None
    class field:
        r=m['shape']
        def __call__(self,x):return rr.predict(m,x)
    def solver(k,train,step):
        need(k==c['target'] and np.array_equal(X,train),'leak or spatial split change')
        return lr.continuous(field())
    _,ev=pr.evaluate(c['target'],fold0=i,solver=solver)
    return {x:ev[x]for x in ['ok','reject','test','test_all','reference','agree','zspan','slopes']}
def reproject(c,w,r,rows,out,folder):
    ref=load(folder/'display_check.json')
    need({(q['role'],q['raw'])for q in rows}=={(q['role'],q['name'])for q in ref['frames']},'camera replacement')
    z=rg.sample_views(c,{'new':rg.fuse([w[:2],r[:2]])},rows,out)
    q=load(out/'views.json')
    need({(a['role'],a['name']):a['n'] for a in q['frames']}=={(a['role'],a['name']):a['n']for a in ref['frames']},'masked denominator drift')
    return depth_test(z,'new',ref['summary'])
def check_trial(c,prior,rec,grades,dep,contact,extra):
    fail=[]
    if len(rec)!=4 or not all(q.get('solid')for q in rec):fail.append('R1_mesh')
    if not c['registered']:fail.append('R2_supplementary')
    if {'original','all'} & set(grades['failed']):fail.append('R2_errors')
    if contact['added']or contact['self_count']or extra or screen_q(rec[:3])['nonheight']:fail.append('R3_structure')
    if not dep['passed']:fail.append('R4_depth')
    if prior['old_reasons']!=['prior_screen'] or not prior['proxy_only']or prior['surface']!='08':fail.append('R5_not_sole_proxy')
    if any(not q['regular']for q in rec):fail.append('R6_geometry')
    if (set(grades['failed'])-{'all','original'}) or grades['pending']:fail.append('R7_regions')
    return fail
def evaluate(c,inv,cam,scene,out,result,style):
    from pathlib import Path
    k=c['target'];site=c['site'];d=Path('objects')/k
    a=np.load(d/'samples.npz');U,F=a['U'],a['fold'];N=int(a['N'])
    need(np.array_equal(F,fold(U))and len(U)==c['n'],'changed split')
    if c['registered']:
        u,n=pr.sample(k);need(np.array_equal(u,U)and n==N,'registered split drift')
    base=load(d/'fit.json');prior=load(W/'experiments/prior'/site/k/'decision.json')
    result.update(kind=base['kind'],n=len(U),original=N,registered=c['registered'],old_p90=prior['oof_p90'],
            group=prior['review_group'],previous=prior['old_alt'],old_low=prior['low_p90'])
    if base['kind']not in ['deck','shed','hip','gable']:
        result.update(status='separate_family');return
    rows=cam.rows(c)
    if style=='anchor':
        from meshcraft import wall_parts,snap_roof
        walls,w=wall_parts(dict(c,movable_intermediate=True),max(c["z0"]+.5,c['base']+2.))
        foot=sh.orient_polygons(sh.from_geojson(c['roof']))
        Q=snap_roof(foot,w)
        plan=dict(support='original',seam=dict(shift_m=foot.hausdorff_distance(Q),delta_m2=foot.symmetric_difference(Q).area))
    else:Q,plan=rm.plan(c,inv)
    pred=np.full(len(U),np.nan)
    rec=result['passes']=[]
    result['status']='planning'
    # Calculate the full fit solely to determine if a new model is needed.
    # Fold shapes and support are learned independently of this result.
    full=rr.learn(Q,U,base,allow_boxes=style!='cut',allow_steps=style!='boxes')
    raw_count=len(full['boxes'])
    full=rr.confirm(full,rows,cam)
    result.update(boxes=len(full['boxes']),proposed_boxes=raw_count,unknown=len(full['unknown']),step=full['low'] and full['low']['mode'])
    save(out/'full_model.json',full)
    if style=='both' and not (full['boxes']or full['low'] or base.get('levels') or prior['old_alt']=='adjacent'):
        result.update(status='no_supported_change');return
    old=np.load(d/'oof.npz')['old']
    for i in (0,1,2,-1):
        label='full' if i==-1 else 'fold%d'%i
        result.update(status='mesh_failed',step_failed=label)
        X=U[F!=i]
        if i>=0:
            # The frozen trial records are paired training-only plane fits. Regenerate the fit
            # for every fold to prevent a dependency on any full-grid reconstruction.
            import transfer
            R=transfer.prepare(sh.from_geojson(c['roof']),X)
            oldshape=load(d/(f'fit_fold{i}.json'))
            need(clean(R)==oldshape,'training-only fit does not replay')
            m=rr.learn(Q,X,R,allow_boxes=style!='cut',allow_steps=style!='boxes')
            save(out/(label+'_model.json'),m)
        else:m=full
        roof,wall,qa=rm.assemble(c,Q,plan,m)
        t,check=rm.write_and_check(out/(label+'.npz'),roof,wall)
        save(out/(label+'_surfaces.json'),check)
        save(out/(label+'_shell.json'),qa)
        q=dict(fold=i,train_digest=signature(X),n_train=len(X),solid=qa['solid']['closed'],regular=check['passed'],
               failed_segments=check['failed_segments'],kind=m['shape']['kind'],step=bool(m['low']),boxes=len(m['boxes']))
        rec.append(q)
        if i==-1:break
        V=U[F==i];z=roofs_at(t,V);need(np.isfinite(z).all(),'missed fold ray')
        pred[F==i]=z
        result['status']='screen_failed'
        q.update(test_digest=signature(V),main=stats(z-V[:,2]),screen=registered_test(c,X,i,m))
    need(np.isfinite(pred).all()and sum(q['main']['n'] for q in rec[:3])==len(U),'fold coverage')
    need(digest(d/'samples.npz')==load(W/'meta/regions'/site/k/'definition.json')['sample_digest'],'fixed sample digest changed')
    np.savez_compressed(out/'oof.npz',U=U,fold=F,original_n=N,old=old,pred=pred)
    report=grade_regions(U,F,pred,W/'meta/regions'/site/k)
    save(out/'regions.json',report)
    score=stats(pred-U[:,2]);oldscore=stats(old-U[:,2])
    before=scene.contacts(k,scene.bodies[k]);after=scene.contacts(k,np.vstack([tri(wall),tri(roof)]))
    contact=dict(before=before,after=after,added=add_hits(before,after),self_count=qa['self_count'])
    result.update(status='view_failed',coarse_p90=oldscore['p90'],score=score,new_low=report['detail'].get('low',{}).get('all',{}).get('p90'),
                  local_failed=report['failed'],local_weak=report['pending'],contacts=contact)
    dep=reproject(c,wall,roof,rows,out,d)
    extra=[]
    if c['clipped']:extra.append('clipped')
    if c['covered']<=.52:extra.append('coverage')
    if any(q['kind']!=rec[-1]['kind'] or q['step']!=rec[-1]['step'] for q in rec):extra.append('unstable_family')
    if score['p90']>=oldscore['p90']:extra.append('no_p90_gain')
    if c['old_status']!='joined':extra.append('inherited_joint_gap')
    if prior['issues']or prior['old_assembly']:extra.append('previous_assembly')
    if prior['nonheight']:extra.append('previous_nonheight')
    fail=check_trial(c,prior,rec,report,dep,contact,extra)
    result.pop('step_failed',None)
    result.update(status='measured',depth=dep,regular=all(q['regular']for q in rec),
           screen=screen_q(rec[:3]),additional=extra,failures=fail,eligible01=not fail,eligible02=False)
def run(dest,style,cases):
    site=load('scene.json')['site'];dest=dest/site
    dest.mkdir(exist_ok=True,parents=True)
    cam=rg.Cameras();db=bundles(Path('.'));scene=Scene(db,0);inv=load('inventory.json')
    for k,c in inv.items():
        if c['category']!='building'or (cases and k not in cases):continue
        start=time.monotonic();out=dest/k;out.mkdir(exist_ok=True)
        if (out/'result.json').exists():continue
        result=dict(site=site,id=k,status='initialization_failed',style=style,eligible01=False,eligible02=False)
        try:evaluate(c,inv,cam,scene,out,result,style)
        except Exception as exc:
            result['error']=str(exc);(out/'trace.txt').write_text(traceback.format_exc())
        result['elapsed']=time.monotonic()-start
        print(site,k,result['status'],str(result.get('error',''))[:100],result.get('step','-'),result.get('boxes','-'),round(result['elapsed'],1),flush=True)
        save(out/'result.json',result)
    save(dest/'consumed.json',cam.receipts)
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2],sys.argv[3:])
