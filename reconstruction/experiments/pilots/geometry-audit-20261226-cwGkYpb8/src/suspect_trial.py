"""Separate existence trials for inventoried suspects. A flat top alone is insufficient."""
from topology_base import *
from facade_observations import views_of,wall_grid,stored_photo
import structure,registered as rg,views,perimeter,hypothesis,scene,regular_mesh as rm
from extent_trial import assembly,as_model
from scipy.spatial import cKDTree
from roofplanes import normalized
from rhythm import local,back
import time,traceback
def axis_fit(c,X):
    P=sh.from_geojson(c['roof']);R=structure.learn(P,X)
    need(R['kind'] in ['deck','shed','gable','hip'],'shape')
    return R
def derive(c,cams,base,sc,out,info,inv):
    k=c['target'];site=c['site']
    a=np.load(Path('objects')/k/'samples.npz');U=a['U'];F=a['fold']
    need(np.array_equal(F,fold(U)),'sample cells')
    P=sh.orient_polygons(sh.Polygon(sh.get_coordinates(sh.from_geojson(c['roof'])).astype('f')))
    R=axis_fit(c,U);save(out/'fit.json',R)
    info.update(area=P.area,base=c['base'],top=c['z0'],control_cells=len(U),shape=R['kind'])
    rows=cams.rows(c);train=[r for r in rows if r['role']=='primary']
    X=U[:,:2];h=structure.predict(R,X);vote=perimeter.counts(np.c_[X,h],train)
    info.update(roof_confirmed=float(np.mean(vote['yes']>=2)),roof_contradicted=float(np.mean((vote['yes']==0)&(vote['beyond']>=2))),roof_above=float(np.quantile(h,.1)-c['base']))
    center=X.mean(0);q=np.r_[center,np.median(h)]
    if train:
        choose=max(train,key=lambda r:float((cams.cams[r['raw']]['C']-q)[2]/np.linalg.norm(cams.cams[r['raw']]['C']-q)))
        stored_photo(cams,choose,out/'nadir.jpg')
    cams.need_rgb=True
    try:green=hypothesis.veg_check(train,X[::3],h[::3])
    finally:cams.need_rgb=False
    info['green']=float(np.median(green)) if green else None
    A=scene.data(site)[4];cc=scene.hitcells(P,A['src'].shape)
    road=cc[(A['road_direct'].ravel()[cc])&(A['src'].ravel()[cc]==1)]
    info['road_direct']=len(road);info['overlap']={name:float(p.intersection(P).area)for name,c2 in inv.items() if name!=k and c2['category']!='suspect'and(p:=sh.from_geojson(c2['roof'])).intersects(P)}
    # An oriented bounding box is an observation frame, not a replacement footprint.
    bbox=sh.orient_polygons(P.minimum_rotated_rectangle);sides=[]
    xyz=sh.get_coordinates(bbox)
    for j,(p,q) in enumerate(zip(xyz,xyz[1:])):
        target,n,shape=wall_grid(p,q,c['base']+.46,float(np.quantile(h,.1)-.44))
        if not len(target):continue
        frames=views_of(c,cams,target,n)
        if frames:stored_photo(cams,frames[0],out/('side%d.jpg'%j))
        rec=dict(side=j,p=p,q=q,n=n,seen=[r['index']for r in frames])
        best=None
        # A real wall needs vertically distributed support in two separated views.
        for shift in np.arange(-.16,1.4,.10):
            t=target.copy();t[:,:2]-=n*shift;v=perimeter.counts(t,frames,.24)
            good=(v['yes']>=2)&(v['yes']>=v['beyond'])
            ok=good.reshape(shape);D=np.mean(ok,axis=0)
            free=(v['yes']==0)&(v['beyond']>=2);fg=v['front']>=2
            rank=float(good.mean()-.5*free.mean())
            stats0=dict(offset=round(shift,2),supported=float(good.mean()),upright_columns=float((D>.56).mean()),
                through=float(free.mean()),foreground=float(fg.mean()),height_rows=float(np.mean(ok.mean(1)>.22)),score=rank)
            if best is None or rank>best['score']:best=stats0
        rec.update(best)
        rec['adequate']=bool(rec['supported']>=.28 and rec['upright_columns']>=.20 and rec['height_rows']>=.54)
        sides.append(rec)
    save(out/'sides.json',sides)
    info.update(wall_count=sum(int(z['adequate'])for z in sides),wall_pairs=[(p['side'],q['side'])for i,p in enumerate(sides)for q in sides[i+1:]if p['adequate']and q['adequate']and abs(p['n']@q['n'])<.3])
    # Roof fits and wall evidence use disjoint evidence roles. Height errors
    # have no standing as prior registered building trials.
    floor=c['base']
    rec=[];pred=np.empty(len(U));m=as_model(R)
    for i in (0,1,2,-1):
        tag='full'if i<0 else 'fold%d'%i
        r=R if i<0 else axis_fit(c,U[F!=i])
        items,foot=assembly(c,P,P,as_model(r))
        items=save_parts(out/tag,items)
        check=check_geometry(items);t=tri(items['roof']);v=dict(fold=i,regular=check['regular'],surface=r['kind'],closed=check['closed'])
        if i>=0:
            pred[F==i]=roofs_at(t,U[F==i]);v.update(stats(pred[F==i]-U[F==i,2]))
        rec.append(v)
        save(out/tag/'quality.json',dict(mesh=check,ground=foot,projection=r))
    np.savez_compressed(out/'oof.npz',U=U,F=F,pred=pred)
    info.update(passes=rec,p90=stats(pred-U[:,2])['p90'],artifact=str((out/'full').relative_to(P2)),contacts=sc.contacts(k,tris_of(items)))
    summary=rg.sample_views(c,{'new':combine(items)},rows,out)
    info['depth']={role:summary[role].get('new')for role in ROLES}
    flags=[]
    if info['roof_confirmed']<.65 or info['roof_contradicted']>.12 or info['roof_above']<2.2:flags.append('weak_roof')
    if not info['wall_pairs']:flags.append('no_independent_wall_pair')
    if len(road)or any(s>.00001 for s in info['overlap'].values()):flags.append('road_or_overlap')
    if info['green'] is None or info['green']>.33:flags.append('appearance_ambiguous')
    if any(z.get('p90',0)>.3 or z.get('median',0)>.125 or not z['regular'] for z in rec):flags.append('unstable_mesh')
    if info['contacts']:flags.append('contacts')
    if any(not z or z['pct30']<76 for z in info['depth'].values()):flags.append('weak_depth')
    # Require clear non-vehicle, non-canopy evidence. A near-rectangular top
    # with weak facade evidence never automatically supplies walls.
    if info['wall_count']<3 or len(sides)<4:flags.append('enclosure_uncertain')
    info.update(status='diagnostic'if flags else 'eligible_for_review',issues=flags,independent_identity_confirmed=False)
def run():
    s=os.environ['SITE'];validate_checkpoint(s)
    db=bundles('.');r,base,sc=scene11(s,db);inv=load('inventory.json');cam=rg.Cameras()
    dest=P2/'proposals/suspects'/s;dest.mkdir(parents=True,exist_ok=True)
    for k,c in inv.items():
        if c['category']!='suspect':continue
        d=dest/k;d.mkdir(exist_ok=True)
        info=dict(site=s,id=k,status='not_constructible',source='inferred')
        t=time.monotonic()
        try:derive(c,cam,base,sc,d,info,inv)
        except Exception as exc:
            info['error']=str(exc);(d/'trace.txt').write_text(traceback.format_exc())
        info['elapsed']=time.monotonic()-t;save(d/'result.json',info)
        print(s,k,info['status'],info.get('roof_confirmed'),info.get('wall_count'),info.get('issues'),info.get('error'),round(info['elapsed'],2),flush=True)
    save(dest/'consumed.json',cam.receipts)
if __name__=='__main__':run()
