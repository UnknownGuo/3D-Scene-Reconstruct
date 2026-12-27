from foundation import *
import block_planes
import pitch_graph as pg,patchwork,terrace,meshcraft
from regular_mesh import write_and_check
from trials import signature,check_trial,reproject
from join_policy import Scene,tri,self_count,add_hits
from registered import Cameras
from regions import grade_regions
from assessment import screen_q
from audit import bundles
from hypothesis import underside
from localroof import select,continuous
import time,traceback
import transfer,profiles as pr
W=Path(os.environ['W'])
def run(c,inv,scene,cam,out,r):
    k=c['target'];site=c['site'];d=Path('objects',k)
    P=sh.orient_polygons(sh.from_geojson(c['roof']));w=sh.orient_polygons(sh.from_geojson(c['wall']))
    fixed=True
    if fixed:
        walls,w=meshcraft.wall_parts(dict(c,movable_intermediate=True),c['z0']+.5)
        Q=meshcraft.snap_roof(P,w);seam=dict(shift_m=P.hausdorff_distance(Q))
    else:Q,seam=terrace.outline(c,inv);w=Q
    rows=cam.rows(c);a=np.load(d/'samples.npz');U=a['U'];F=a['fold']
    need(np.array_equal(F,fold(U)) and len(U)==c['n'],'spatial denominator')
    ref=load(W/'experiments/prior'/site/k/'decision.json')
    rec=r['passes']=[];pred=np.full(len(U),np.nan)
    for i in (0,1,2,-1):
        test=F==i;X=U[~test];label='fold%d'%i if i>=0 else 'full'
        r['working']=label
        start=transfer.prepare(P,X)
        field=block_planes.PlaneTree(P,X,start)
        R=field.r
        from pitch_support import constrained
        elevation=constrained(c,Q,field,X)
        roof,base,info=pg.model(Q,field,w,shoulder=elevation)

        if fixed:
            wall=meshcraft.wall_parts(dict(c,movable_intermediate=True),base)[0]['.wall']
            support='original'
        else:wall,support=underside(w,base,c['base'],merge_nearby=.0001)
        qa=meshcraft.solid(wall,roof)
        need(not self_count(np.vstack([tri(wall),tri(roof)])),'crossed surfaces')
        t,check=write_and_check(out/(label+'.npz'),roof,wall)
        save(out/(label+'_surfaces.json'),check)
        save(out/(label+'_model.json'),dict(shape=R,geometry=info,source='inferred',support=support,seam=seam))
        save(out/(label+'_shell.json'),qa)
        row=dict(fold=i,train_digest=signature(X),n_train=len(X),cells=info['cells'],facets=len(field.planes),
                 solid=qa['closed'],regular=check['passed'],failed_segments=check['failed_segments'])
        rec.append(row)
        if i<0:break
        V=U[test];z=roofs_at(t,V);need(np.isfinite(z).all(),'uncovered test grid')
        pred[test]=z
        screen=None
        if c['registered']:
            class Field:
                r=R
                def __call__(self,xy):return field(xy)
            def solver(key,Y,step):
                need(key==k and np.array_equal(X,Y),'training mismatch')
                return continuous(Field())
            _,ev=pr.evaluate(k,fold0=i,solver=solver)
            screen={h:ev[h]for h in ('ok','reject','test','test_all','slopes','agree','zspan')}
        row.update(main=stats(z-V[:,2]),screen=screen)
    need(sum(u['main']['n'] for u in rec[:3])==len(U),'fold denominator')
    old=np.load(d/'oof.npz')['old'];np.savez_compressed(out/'oof.npz',U=U,fold=F,pred=pred,old=old)
    grade=grade_regions(U,F,pred,W/'meta/regions'/site/k);save(out/'regions.json',grade)
    stats0=stats(pred-U[:,2]);coarse=stats(old-U[:,2])
    before=scene.contacts(k,scene.bodies[k]);after=scene.contacts(k,np.vstack([tri(wall),t]))
    contact=dict(before=before,after=after,added=add_hits(before,after),self_count=0)
    dep=reproject(c,wall,roof,rows,out,d)
    issue=[]
    if len({q['facets'] for q in rec})!=1:issue.append('unstable partition count')
    if stats0['p90']>=coarse['p90']:issue.append('no_p90_gain')
    if c['clipped'] or c['covered']<=.52 or c['old_status']!='joined' or ref['nonheight']:issue.append('previous_nonheight')
    fail=check_trial(c,ref,rec,grade,dep,contact,issue)
    r.pop('working')
    r.update(status='measured',additional=issue,n=len(U),registered=c['registered'],regular=all(q['regular']for q in rec),
        screen=screen_q(rec[:3]),local_failed=grade['failed'],local_weak=grade['pending'],old_p90=ref['oof_p90'],
        coarse_p90=coarse['p90'],score=stats0,depth=dep,contacts=contact,failures=fail,eligible01=not fail,eligible02=False)
if __name__=='__main__':
    inv=load('inventory.json');cam=Cameras();scene=Scene(bundles('.'),0)
    for k,c in inv.items():
        a=Path('objects')/k/'adaptive/full.json'
        if not a.is_file() or load(W/'experiments/prior'/c['site']/k/'decision.json')['old_alt']!='adjacent':continue
        if len(load(a)['shape'].get('wings',[]))>=2 or load(W/'experiments/regular'/c['site']/k/'full_model.json')['low']:continue
        if load(W/'experiments/tree'/c['site']/k/'result.json')['status']=='measured':continue
        if load(W/'experiments/tree_fix'/c['site']/k/'result.json')['status']=='measured':continue
        out=Path(sys.argv[1])/c['site']/k;out.mkdir(exist_ok=True,parents=True)
        if (out/'result.json').exists():continue
        t=time.monotonic();r=dict(site=c['site'],id=k,kind=load(Path('objects')/k/'fit.json')['kind'],status='mesh_failed',eligible01=False,eligible02=False)
        try:run(c,inv,scene,cam,out,r)
        except Exception as e:
            (out/'trace.txt').write_text(traceback.format_exc());r['error']=str(e)
        r['elapsed']=time.monotonic()-t;save(out/'result.json',r)
        print(k,r['status'],r.get('error'),r.get('working'),r.get('regular'),r.get('score',{}).get('p90'),r.get('depth',{}).get('passed'),flush=True)
    save(Path(sys.argv[1])/load('scene.json')['site']/'consumed.json',cam.receipts)
