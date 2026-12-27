"""Site-independent development layers, invoked in the registered detail directory.
Only modeling views are available. No access to an external evaluation roster.
"""
from foundation import *
from topology_base import save_parts,read_parts,combine,check_geometry,tris_of,add_hits,Scene,bundles,part
from regions import freeze_reference,grade_regions
from assessment import table
from layout_model import display_names
from raw_cameras import Cameras
from jointfit import heights,checked
import registered as rg,regular_v2,regular_mesh,extent_trial,structure,traceback
from collections import Counter
from meshcraft import assemble
from time import monotonic
W=Path(os.environ['W'])
def setup():
    job=load('scene.json');site=job['site']
    need(job['binding']['modeling_only'] and all(a['role']=='modeling'for a in load('job.json')['frames']),'input scope')
    db=bundles(src(job['coarse']));return site,db,Scene(db,0),load('inventory.json')
def parts_base(db,k):
    return rg.fuse([part(db,k+'.core'),part(db,k+'.roof')])
def newmesh(c,X,R,inv,cam=None,rows=None):
    P=sh.from_geojson(c['roof'])
    if R['kind']=='parallel':
        roof,_,walls,_=assemble(R,dict(c,movable_intermediate=True))
        wall=walls['.wall'];m=dict(shape=R,low=None,boxes=[])
    else:
        Q,sup=regular_mesh.plan(c,inv)
        m=regular_v2.learn(Q,X,R)
        if cam is not None:m=regular_v2.confirm(m,rows,cam)
        roof,wall,_=regular_mesh.assemble(c,Q,sup,m)
    prior=dict(roof=roof,wall=(wall[0],wall[1],np.full(len(wall[1]),900,'i')))
    cand,log=checked(prior,X)
    return cand,log,m
def evaluate(c,inv,cam,db,scene,r):
    k=c['target'];site=c['site'];dest=Path('fresh',k);d=Path('objects',k);dest.mkdir(parents=True,exist_ok=True)
    tr=load(d/'fit_report.json')
    r.update(coarse_fit=tr['fit_complete'],base_issues=tr.get('issues',[]))
    if c['category']!='building' or not tr['fit_complete']:
        r.update(status='retain',reason=tr.get('reasons',[]));return
    with np.load(d/'samples.npz')as data:U,F=data['U'],data['fold']
    need(np.array_equal(fold(U),F) and len(U)==c['n'],'unregistered grid')
    scope=dest/'regions'
    freeze_reference(d,site,k,scope)
    old=np.load(d/'oof.npz')['old']
    need(np.isfinite(old).all(),'parent misses')
    rows=cam.rows(c);rec=[];pred=np.full(len(U),np.nan)
    for i in [0,1,2,-1]:
        X=U[F!=i]
        R=load(d/('fit.json'if i==-1 else f'fit_fold{i}.json'))
        import transfer
        need(clean(transfer.prepare(sh.from_geojson(c['roof']),X))==R,'non-reproducible fold fit')
        parts,log,m=newmesh(c,X,R,inv,cam if i==-1 else None,rows)
        rec.append(dict(fold=i,family=R['kind'],adjust=log,training=hashlib.sha256(np.ascontiguousarray(X).view('u1')).hexdigest()))
        parts=save_parts(dest/('full'if i<0 else 'fold%d'%i),parts)
        q=check_geometry(parts)
        if i>=0:pred[F==i]=heights(parts,U[F==i])
    need(np.isfinite(pred).all(),'fold miss')
    g=grade_regions(U,F,pred,scope)
    save(dest/'scores.json',dict(fits=rec,model=m,regions=g))
    np.savez_compressed(dest/'oof.npz',pred=pred,old=old,fold=F,U=U)
    r.update(status='measured',regular=all(t['adjust']['regular']for t in rec),kind=R['kind'],before=stats(old-U[:,2]),
             after=stats(pred-U[:,2]),whole=not bool({'all','original'}&set(g['failed'])),failed=g['failed'],pending=g['pending'])
    options={'original':parts_base(db,k),'fixed':combine(parts)}
    geom={'fixed':parts}
    r['external_outline']='untested'
    try:
        P=sh.from_geojson(c['roof'])
        Q,w,info=extent_trial.outline(c,R,rows,inv)
        # Do not cut through a service or a step. Never extrapolate to a
        # courtyard without independent support.
        need(not m['low'] and not Q.interiors and all(Q.buffer(-.01).contains(sh.from_geojson(x['foot'])) for x in m['boxes']),'sensitive component')
        moved,foot=extent_trial.assembly(c,Q,w,m)
        moved=save_parts(dest/'boundary',moved)
        gm=check_geometry(moved)
        info.update(new_area=Q.difference(P).area,removed_area=P.difference(Q).area,regular=gm['regular'],base=foot)
        save(dest/'boundary/evidence.json',info)
        r['external_outline']=dict(net=info['delta'],regular=gm['regular'],added=info['new_area'],lost=info['removed_area'])
        options['boundary']=combine(moved);geom['boundary']=moved
    except (ValueError,IndexError,KeyError,sh.errors.GEOSException,ArithmeticError)as e:
        r['external_outline']=dict(reject=repr(e)[:170])
    scores=rg.sample_views(c,options,rows,dest);before=scene.contacts(k,scene.bodies[k])
    checks={}
    for name,items in geom.items():
        fail=[];delta={}
        for role in ['primary','review']:
            value=scores[role].get(name);ref=scores[role].get('original')
            if not value or not ref or value['n']==0:fail.append('missing_'+role);continue
            need(ref['n']==value['n']==value['hits']+value['missing'],'mask change')
            delta[role]={j:value[j]-ref[j]for j in ('within30','within50','within80','missing')}
            if any(delta[role][j]<0 for j in ('within30','within50','within80')) or delta[role]['missing']>0:fail.append('lost_'+role)
        after=scene.contacts(k,tris_of(items));extra=add_hits(before,after)
        if extra:fail.append('new_contact')
        if not r['regular'] or not r['whole'] or not c['registered'] or c['clipped'] or c['covered']<=.52:fail.append('geometry_or_coverage')
        if r['after']['p90']>=r['before']['p90']:fail.append('no_gain')
        if name=='boundary':
            a=r['external_outline']
            if not a['regular'] or min(a['net'].values())<=0:fail.append('insufficient_boundary_evidence')
        checks[name]=dict(failed=fail,extra=extra,delta=delta)
    r.update(views=scores,checks=checks,action='review_fixed'if not checks['fixed']['failed']else 'retain')
    if 'boundary'in checks and not checks['boundary']['failed'] and not checks['fixed']['failed']:
        if all(all(checks['boundary']['delta'][role][j]>=checks['fixed']['delta'][role][j] for j in ('within30','within50','within80')) and checks['boundary']['delta'][role]['missing']<=checks['fixed']['delta'][role]['missing'] for role in ('primary','review')):
            r['action']='review_boundary'
def run():
    site,db,scene,inv=setup();cam=Cameras()
    ledger=[]
    Path('fresh').mkdir(exist_ok=True)
    for k,c in sorted(inv.items()):
        block=Path('fresh',k,'record.json')
        if block.exists():ledger.append(load(block));continue
        r=dict(site=site,id=k,n=c['n'],category=c['category'],kind=None,status='retain',action='retain',source='inferred',eligibility='diagnostic only')
        start=monotonic()
        try:evaluate(c,inv,cam,db,scene,r)
        except Exception as exc:
            r.update(status='failed',reason=repr(exc)[:250],action='retain');traceback.print_exc()
        r.update(elapsed=monotonic()-start);block.parent.mkdir(parents=True,exist_ok=True);save(block,r);ledger.append(r)
        print(k,r['status'],r.get('reason',''),r['action'],flush=True)
    # Linked proposals require a fresh contact check against every prior insertion.
    for r in ledger:
        if r['action']=='retain':continue
        k=r['id'];candidate=read_parts(Path('fresh',k,'boundary'if r['action']=='review_boundary' else 'full'));T=tris_of(candidate)
        if add_hits(scene.contacts(k,scene.bodies[k]),scene.contacts(k,T)):
            r['action']='retain';r['joint']='collision'
        else:scene.put(k,T)
    save('ledger.json',ledger);save('camera_receipts.json',cam.receipts)
    table(Path('fresh/ledger.csv'),ledger)
    print('MEASURED',site,Counter(r['status']for r in ledger),Counter(r['action']for r in ledger))
def layout():
    s,db,_,inv=setup();r=load('ledger.json')
    model=src(load('scene.json')['coarse'])/'model.blend'
    n=len(db[2]);clones=display_names(db)
    preview={q['id']:q for q in r if q['action']!='retain'}
    scene=[clones.get(a,a) for a in db[2][0] if not(db[0][a]['parent_id'] in preview and db[0][a]['cls']=='building')]
    added={};buf={};diag=[];bc=[]
    for q in r:
        if q['status']!='measured':continue
        k=q['id']
        for name,mode,layer,collection in [('full','test',n+1,diag),('boundary','edge',n+2,bc)]:
            if mode=='edge'and 'boundary' not in q.get('checks',{}):continue
            path=Path('fresh',k,name);parts=read_parts(path)
            use=k in preview and (q['action']=='review_boundary')==(name=='boundary')
            for role,(v,f,t) in parts.items():
                uid=k+'.'+mode+'.'+role
                for tag,val,dtype in [('v',v,'f'),('f',f,'i'),('id',t,'i')]:buf[uid+'_'+tag]=np.ascontiguousarray(val,dtype=dtype)
                added[uid]=dict(mask=[n,layer]if use else [layer],role=role,parent_id=k,component=role,source='inferred',
                              evidence=str(path),basis='development only; evidence quality and exact material unverified')
                collection.append(uid)
                if use:scene.append(uid)
    extra={f'{n+1:02d} 屋面与边界复核':scene,f'{n+2:02d} 全部屋面试验':diag,f'{n+3:02d} 外轮廓试验':bc}
    spec=dict(stage=3,site=s,parent=str(model),digest=digest(model),original_layers=n,display_copies=clones,radio=db[2][1],
       created=added,added_layers=extra,inspect=list(preview),note='原片流程开发验证。01 与 02 保留粗模。新增视图仅供检查。全部拟合构件为推断。')
    save('layout.json',spec);np.savez_compressed('changes.npz',**buf)
if __name__=='__main__':{'refine':run,'layout':layout}[sys.argv[1]]()
