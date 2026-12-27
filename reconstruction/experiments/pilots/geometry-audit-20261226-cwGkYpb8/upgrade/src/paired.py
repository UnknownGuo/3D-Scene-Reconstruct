from jointfit import *
from policy import A,W,O,assess,labels,unionarea,table,depth_test
from cohort import units
from topology_base import save_parts,combine,Scene,add_hits,bundles
from regions import grade_regions
import time,traceback
def one(r,mode,cam,scene,root):
    s,k=r['site'],r['id'];p=W/r['evidence'];q=ROOT/'batch'/s/'objects'/k
    out=root/s/k/mode;out.mkdir(exist_ok=True,parents=True)
    d=load(p/'result.json')
    c=load(q/'case.json')
    with np.load(p/'oof.npz')as arr:
        F=arr['fold'];U=arr['U'];ref=arr['pred']
    need(np.array_equal(F,fold(U)),'fold drift')
    pred=np.full(len(U),np.nan);runs=[];blocks=[]
    for i in [0,1,2,-1]:
        label='full' if i==-1 else 'fold%d'%i
        parts=units(p,label)
        train=U[F!=i]
        test=U[F==i]
        need(hashlib.sha256(np.ascontiguousarray(train).view('u1')).hexdigest()==d['passes'][i]['train_digest'],'fold digest')
        before=heights(parts,test) if i>=0 else None
        if i>=0:need(np.allclose(before,ref[F==i],rtol=0,atol=1.e-6),'input mesh drift')
        new,log=checked(parts,train,mode)
        if not log['regular']:blocks.append(label+'_surface')
        if i>=0:
            z=heights(new,test);pred[F==i]=z
            need(np.isfinite(z).all(),'uncovered cell')
            log.update(fold=i,before=stats(before-test[:,2]),after=stats(z-test[:,2]))
        runs.append(log)
    new=save_parts(out,new)
    geo=check_geometry(new)
    score=stats(pred-U[:,2]);old=stats(ref-U[:,2])
    g=assess(r,p,U,F,pred);oldg=assess(r,p,U,F,ref)
    issues,ignored=labels(g,s,k)
    reg_fail=sorted(set(g['regions']['failed'])&{'all','original'})
    before_all=not set(oldg['regions']['failed'])&{'all','original'}
    losses=[];gain=[]
    for refname,grade in g.items():
        for name,a in grade['detail'].items():
            if name in ('all','original') or a['status'] in ('sparse','needs_evidence'):continue
            b=oldg[refname]['detail'][name]
            for j,(u,v) in enumerate(zip(a['folds'],b['folds'])):
                if v['passed'] and not u['passed']:losses.append([refname,name,j,v['p90'],u['p90']])
                if u['passed'] and not v['passed']:gain.append([refname,name,j,v['p90'],u['p90']])
    if reg_fail:blocks.append('whole')
    if losses:blocks.append('local_loss')
    if issues:blocks.append('regions')
    if not geo['regular']:blocks.append('surface')
    base=scene.contacts(k,scene.bodies[k]);after=scene.contacts(k,tris_of(new))
    extra=add_hits(base,after)
    if extra:blocks.append('contact')
    rows=cam.rows(c)
    scores=registered.sample_views(c,{'joint':combine(new)},rows,out)
    saved=load(q/'display_check.json')
    need({(a['role'],a['name']):a['n']for a in saved['frames']}=={(a['role'],a['name']):a['n']for a in load(out/'views.json')['frames']},'frame denominator')
    depth=depth_test(scores,'joint',saved['summary'])
    if not depth['passed']:blocks.append('multiview')
    cmp=load(p/'views.json')['summary']
    paired={}
    for role in ('primary','review'):
        if not scores[role]:continue
        a=scores[role]['joint'];b=cmp[role]['new']
        need(a['n']==b['n'],'camera mismatch')
        paired[role]={j:a[j]-b[j] for j in ('within30','within50','within80','missing')}
        if any(paired[role][j]<0 for j in ('within30','within50','within80')) or paired[role]['missing']>0:blocks.append('paired_'+role)
    if score['p90']>=old['p90']:blocks.append('no_p90_gain')
    inherited=[x for x in r['fail01'] if x not in ['R7_regions','R2_errors','R4_depth','R6_geometry']]
    blocks+=inherited
    diff=(abs(pred-U[:,2])>.30)&(abs(ref-U[:,2])<=.30)
    save(out/'fit.json',dict(training=runs,reference=digest(p/'oof.npz'),added_contact=extra,depth=depth,paired=paired,lost=losses,restored=gain,provenance='inferred',review_only=True))
    for key,gr in g.items():save(out/(key+'.json'),gr)
    np.savez_compressed(out/'oof.npz',U=U,fold=F,reference=ref,pred=pred)
    return dict(status='evaluated',n=len(U),before=old,after=score,before_whole=before_all,after_whole=not reg_fail,regular=all(a['regular'] for a in runs),
        prior_regular=r['regular'],lost_folds=len(losses),restored_folds=len(gain),new_fail=unionarea(U,diff),before_camera=r['dep'],depth=depth['passed'],
        paired=paired,blocks=sorted(set(blocks)),action='retain_reference' if blocks else 'requires_fresh_screen',support=runs[-1]['n_covered'])
def main(target):
    os.chdir(ROOT/'batch'/target)
    cam=registered.Cameras();scene=Scene(bundles(Path('.')),0);rows=[]
    root=O/'fit';root.mkdir(exist_ok=True)
    for r in load(A/'rows.json'):
        if r['site']!=target or r['trial_status']!='measured':continue
        k=r['id']
        for mode in (['linked','host'] if r['method']=='vault3' else ['linked','regularized']):
            path=root/target/k/mode/'metrics.json'
            if path.exists():rows.append(load(path));continue
            row=dict(site=target,id=k,mode=mode,method=r['method']);t=time.monotonic()
            try:row.update(one(r,mode,cam,scene,root))
            except Exception as e:
                row.update(status='failed',error=str(e)[:180]);traceback.print_exc()
            row['seconds']=time.monotonic()-t;save(path,row);rows.append(row)
            print(k,mode,row['status'],round(row.get('after',{}).get('p90',-1),3),flush=True)
    save(root/(target+'.json'),rows)
if __name__=='__main__':main(sys.argv[1])
