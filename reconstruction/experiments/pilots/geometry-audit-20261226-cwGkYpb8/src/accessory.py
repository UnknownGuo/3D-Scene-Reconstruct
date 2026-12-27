"""Retry independent presence trials as subordinate volumes. Do not assign
building ownership from the external inventory or from a roof alone."""
from topology_base import *
from extent_trial import assembly,as_model
from rhythm import back,local
import registered as rg,perimeter,coverage,profiles,footprints,scene,structure
import time,traceback

def resolve(source,c,inv,sc,cams,out,r):
    d=load(source/'result.json');sides=load(source/'sides.json')
    R=load(source/'fit.json');P=sh.from_geojson(c['roof']);T=R['T']
    rows=cams.rows(c);X,tr,_=profiles.dataset()
    center=np.array(P.centroid.coords[0]);radius=np.linalg.norm(sh.get_coordinates(P)-center,axis=1).max()+6.
    G=perimeter.grid(c,{},R,points=X[tr.query_ball_point(center,radius)],frame_rows=rows)
    # Fit from primary depth support, with no access to independent mapping.
    # The evidence of an adjacent house cannot create new support for the garage.
    opt=dict(c,wall=c['roof'])
    try:
        Q,_,record=footprints.calc(opt,R,G,(),False)
        need(.60<footprints.overlap(P,Q)and Q.area<1.65*P.area,'ambiguous roof growth')
        r['extent']='primary'
    except (ValueError,IndexError,KeyError)as exc:
        r['outline_rejected']=str(exc);Q=footprints.f32(P);r['extent']='original'
    # Clip the wall to its observed planes where a tall, upright return exists.
    geom=Q.buffer(-.096,join_style='mitre');cuts=[]
    for a in sides:
        if not a['adequate']:continue
        start=np.array(a['p']);end=np.array(a['q']);n=np.array(a['n']);edge=end-start;t=edge/np.linalg.norm(edge)
        x=start-n*a['offset']
        mask=sh.Polygon([x-t*120,x+t*120,x+t*120-n*140,x-t*120-n*140])
        geom=geom.intersection(mask);cuts.append(a['side'])
    A=scene.data(c['site'])[4];cc=scene.hitcells(Q.buffer(.02),A['src'].shape)
    direct=cc[(A['road_direct'].ravel()[cc])&(A['src'].ravel()[cc]==1)]
    road=sh.union_all(scene.boxes(direct,A['src'].shape[1]))if len(direct)else sh.Polygon()
    if not road.is_empty:geom=geom.difference(road.buffer(.021,join_style='mitre'))
    need(geom.geom_type=='Polygon' and not geom.interiors and geom.area>.57*Q.area,'guarded footprint')
    wall=footprints.f32(geom.simplify(.005))
    need(not wall.intersects(road)and Q.buffer(-.02).contains(wall),'direct road or eave obstruction')
    near={k:float(sh.from_geojson(v['roof']).distance(Q))for k,v in inv.items()if v['category']!='suspect' and sh.from_geojson(v['roof']).distance(Q)<4.}
    r.update(supported_sides=cuts,paired_walls=bool(d['wall_pairs']),road_floor_intersection=wall.intersection(road).area,road_roof_intersection=Q.intersection(road).area,
             area=Q.area,wall_area=wall.area,against_road=len(direct),neighbours=near,plan=sh.to_geojson(Q),wall=sh.to_geojson(wall))
    reasons=[]
    if any(dist<.005 for dist in near.values()):reasons.append('adjacent_footprint')
    if d['roof_confirmed']<.65 or d['roof_contradicted']>.12 or d['roof_above']<2.2:reasons.append('weak_roof')
    if not d['wall_pairs']or len(cuts)<3:reasons.append('enclosure_uncertain')
    if d['green']is None or d['green']>.33:reasons.append('vegetation')
    if r['road_roof_intersection']>.0001:reasons.append('overhang_over_road')
    # Do not derive the owning identity from a near enclosure or inward side.
    if len(cuts)<4 or min(near.values(),default=10.)<.56:reasons.append('identity_unverified')
    a=np.load(source/'oof.npz');U=a['U'];F=a['F'];parts=[]
    for i in (0,1,2,-1):
        field=R if i<0 else structure.learn(P,U[F!=i])
        items,foot=assembly(c,Q,wall,as_model(field))
        target=out/('full'if i<0 else 'fold%d'%i)
        items=save_parts(target,items);test=check_geometry(items);save(target/'qa.json',dict(shape=field,ground=foot,mesh=test))
        if not test['regular']:reasons.append('irregular')
        if i>=0:
            v=U[F==i];pred=roofs_at(tri(items['roof']),v)
            keep=np.isfinite(pred);e=abs(pred-v[:,2]);e[~keep]=np.inf
            def quant(t):
                x=np.sort(e)[int(np.ceil(len(e)*t))-1];return float(x) if np.isfinite(x)else None
            parts.append(dict(fold=i,n=len(v),missing=int((~keep).sum()),within30=int((e<=.30).sum()),median=quant(.5),p90=quant(.9)))
            if not keep.all() or np.median(e)>.125 or np.quantile(e,.9)>.3:reasons.append('fold_error_or_miss')
    hits=sc.contacts(c['target'],tris_of(items))
    if hits:reasons.append('contacts')
    compare=rg.sample_views(c,{'previous':combine(read_parts(source/'full')),'alternative':combine(items)},rows,out)
    for role in ROLES:
        v=compare[role];need(v['previous']==d['depth'][role],'prior camera mismatch')
        if not v['alternative']['n'] or v['alternative']['pct30']<76:reasons.append('weak_depth')
        if any(v['alternative']['within'+str(h)]<v['previous']['within'+str(h)] for h in CUTS):reasons.append('weaker_than_initial')
    r.update(artifact=str((out/'full').relative_to(P2)),status='diagnostic' if reasons else 'candidate_pending_identity',
        flags=sorted(set(reasons)),folds=parts,views=compare,conflicts=hits,source_evidence=str(source.relative_to(P2)))
def run():
    s=os.environ['SITE'];validate_checkpoint(s)
    db=bundles('.');_,_,sc=scene11(s,db);inv=load('inventory.json');cam=rg.Cameras()
    dest=P2/'proposals/accessory'/s;dest.mkdir(parents=True,exist_ok=True)
    for k,c in inv.items():
        if c['category']!='suspect':continue
        d=dest/k;d.mkdir(exist_ok=True)
        info=dict(site=s,id=k,status='unavailable',source='inferred',ownership='unknown',independent_identity_confirmed=False)
        t=time.monotonic()
        try:resolve(P2/'proposals/suspects'/s/k,c,inv,sc,cam,d,info)
        except (ValueError,IndexError,KeyError,sh.errors.GEOSException)as exc:
            if 'prior camera mismatch' in str(exc):raise
            info['error']=str(exc);(d/'trace.txt').write_text(traceback.format_exc())
        info['elapsed']=time.monotonic()-t;save(d/'result.json',info)
        print(s,k,info['status'],info.get('flags'),info.get('error'),round(info['elapsed'],2),flush=True)
    save(dest/'consumed.json',cam.receipts)
if __name__=='__main__':run()
