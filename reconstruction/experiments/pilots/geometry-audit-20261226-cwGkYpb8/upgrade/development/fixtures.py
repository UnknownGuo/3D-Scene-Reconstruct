"""Training-only compact elevated patches. Physical contact is not implied by a footprint.
Candidates are optional components with an explicit air gap and a conservative rollback.
"""
from policy import *
from jointfit import heights,checked
from cohort import units
import services_roof,regular_roof,registered,views,perimeter
from topology_base import save_parts,combine,check_geometry
from rhythm import local,back
from arrange import penalty
import traceback
def infer(mesh,X,c,rows):
    P=sh.from_geojson(c['roof']);z=heights(mesh,X);res=X[:,2]-z
    ids=np.flatnonzero((res>.24)&(res<4.0));accepted=[];poly=[];new=dict(mesh);ref={}
    for g in regular_roof.groups(X[ids,:2],.61):
        if len(g)<6:break
        H=X[ids[g]];R=axes(P);h=np.median(H[:,2]);support=abs(H[:,2]-h)<.25
        if support.sum()<6 or support.mean()<.57:continue
        K=H[support];h=np.median(K[:,2])
        best=None
        for angle in (R,axes(sh.MultiPoint(K[:,:2]).convex_hull)):
            T=regular_roof.frame(P,angle);uv=local(T,K)
            for extra in [.07,.16,.28]:
                a,b=np.quantile(uv,[.03,.97],axis=0)+[[-extra],[extra]]
                cut=regular_roof.box_world(T,a,b)
                if min(b-a)<.36 or max(b-a)>6 or not P.buffer(-.02).covers(cut) or any(cut.distance(q)<.04 for q in poly):continue
                samples=sh.contains_xy(cut,*X[:,:2].T);cells=int(samples.sum())
                if cells<6:continue
                a0=abs(res[samples]);a1=abs(X[samples,2]-h)
                if (a1<=.3).mean()<.68:continue
                delta=(penalty(a0)-penalty(a1)).sum()-.40*cut.area-.2*cut.length
                if delta<1.3:continue
                lo=np.mgrid[.03:.98:9j,.03:.98:9j].reshape(2,-1).T
                xy=back(T,a+lo*(b-a));surf=heights(mesh,xy)
                if not np.isfinite(surf).all() or h-surf.max()<.14:continue
                q=dict(x=[a[0],b[0]],y=[a[1],b[1]],top=h,bottom=float(surf.max()+.055))
                if best is None or best[0]<delta:best=delta,q,T,cut,xy
        if best is None:continue
        score,q,T,cut,xy=best
        name='unit%d'%len(accepted)
        e=dict(source='inferred',interpretation='unclassified raised return',support='unknown',foot=sh.to_geojson(cut),proxy=q,gain=score)
        if rows:
            hits=perimeter.counts(np.c_[xy,np.full(len(xy),q['top'])],rows,.25)
            e.update(agreement=float(np.mean(hits['yes']>=2)),conflict=float(np.mean(hits['beyond']>=2)))
            if e['agreement']<.5 or e['conflict']>.25:continue
        try:
            box=services_roof.prism(dict(T=T),q);variant=dict(new);variant[name]=box
            check_geometry(variant)
        except (ValueError,IndexError,sh.errors.GEOSException):continue
        new=variant;accepted.append(e);poly.append(cut)
    return new,accepted
def run(s):
    os.chdir(ROOT/'batch'/s);cam=registered.Cameras();out=[]
    for r in load(A/'rows.json'):
        if r['site']!=s or r['method']not in ('tree','tree_slope') or r['trial_status']!='measured':continue
        k=r['id'];rec=dict(site=s,id=k,status='failed',folds=[]);out.append(rec)
        dst=O/'fixtures'/s/k;dst.mkdir(exist_ok=True,parents=True)
        try:
            folder=W/r['evidence'];c=load(Path('objects')/k/'case.json')
            rows=cam.rows(c);model_rows=[t for t in rows if t['role']=='primary']
            data=np.load(folder/'oof.npz');U,F,ref=data['U'],data['fold'],data['pred']
            z=np.full(len(U),np.nan);need(np.array_equal(fold(U),F),'invalid split')
            for i in [0,1,2,-1]:
                label='full'if i==-1 else 'fold%d'%i
                parts=units(folder,label)
                X=U[F!=i]
                trial,ev=infer(parts,X,c,model_rows if i<0 else None)
                trial=save_parts(dst/label,trial);qa=check_geometry(trial)
                rec['folds'].append(dict(fold=i,units=ev,n=len(ev),regular=qa['regular'],closed=qa['closed']))
                if i<0:break
                z[F==i]=heights(trial,U[F==i])
            need(np.isfinite(z).all(),'sample loss')
            g=assess(r,folder,U,F,z);save(dst/'regions.json',g)
            scores=registered.sample_views(c,{'plus':combine(trial),'remove':combine(parts)},rows,dst)
            rec.update(status='measured',before=stats(ref-U[:,2]),after=stats(z-U[:,2]),
                whole=not set(g['regions']['failed'])&{'all','original'},restored_cells=int(((abs(ref-U[:,2])>.3)&(abs(z-U[:,2])<=.3)).sum()),
                lost_cells=int(((abs(ref-U[:,2])<=.3)&(abs(z-U[:,2])>.3)).sum()),consistent=all(t['n']==len(ev) for t in rec['folds']),
                with_unit=depth_test(scores,'plus',load(Path('objects')/k/'display_check.json')['summary']),evidence_only=True)
            np.savez_compressed(dst/'oof.npz',U=U,fold=F,pred=z)
        except Exception as e:
            traceback.print_exc();rec.update(reason=repr(e)[:200])
        save(dst/'record.json',rec)
        print(s,k,rec['status'],[v['n']for v in rec['folds']],rec.get('whole'),flush=True)
    save(O/'fixtures'/(s+'.json'),out)
if __name__=='__main__':run(sys.argv[1])
