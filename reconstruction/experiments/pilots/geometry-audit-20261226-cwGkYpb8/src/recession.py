"""One conservative alternative, selected only after failure of full resegmentation.
Remove only whole peripheral patches with positive through-rays in primary
views. Preserve the rest of the silhouette and existing ground plan."""
from topology_base import *
import registered,perimeter,coverage,profiles,footprints
from extent_trial import evaluate
import time,traceback
def outline(c,R,rows,inv):
    k=c['target'];src=P2/'extent'/c['site']/k
    initial=load(src/'outline.json');P=sh.from_geojson(c['roof']);prior=sh.from_geojson(c['wall'])
    Q=sh.from_geojson(initial['roof']);parts=sh.get_parts(P.difference(Q))
    X,tr,_=profiles.dataset()
    p=np.array(P.centroid.coords[0]);radius=np.linalg.norm(sh.get_coordinates(P)-p,axis=1).max()+6.
    G=perimeter.grid(c,{},R,points=X[tr.query_ball_point(p,radius)],frame_rows=rows)
    grid=G['xyz'][:,:2];good=G['good'];negative=G['weak']
    used=[];regions=[]
    for patch in parts:
        take=sh.contains_xy(patch,*grid.T);n=int(take.sum());loss=int(np.sum(good&take));empty=int(np.sum(negative&take))
        strong=(n>=30 and empty>=.44*n and empty>3*loss and patch.area>.20)
        regions.append(dict(area=patch.area,samples=n,positive_lower=empty,agree=loss,eligible=strong))
        if strong:used.append(patch)
    need(used,'no coherent clear return')
    # Recut using the source polygons to avoid subtraction micro-slivers.
    q=P.difference(sh.union_all(used).buffer(.0001,join_style='mitre'))
    need(q.geom_type=='Polygon'and q.is_valid and not q.interiors,'ambiguous cut')
    q=footprints.f32(q.simplify(.003))
    need(q.is_valid and q.difference(P).area<.0005,'invented roof')
    # A minimum reveal produces a distinct, closed fascia without expanding
    # into an existing street setback. Unsupported patio doors stay unknown.
    if prior.equals(P):wall=q
    else:
        wall=q.buffer(-.045,join_style='mitre').intersection(prior)
        need(wall.geom_type=='Polygon'and wall.is_valid and not wall.interiors,'severed pre-existing footing')
        wall=footprints.f32(wall.simplify(.001))
        need(q.covers(wall) and wall.difference(prior).area<.0005,'footing growth')
    import scene
    a=scene.data(c['site'])[4];cells=scene.hitcells(wall,a['src'].shape)
    road=cells[a['road_direct'].ravel()[cells]&(a['src'].ravel()[cells]==1)]
    area=wall.intersection(sh.union_all(scene.boxes(road,a['src'].shape[1]))).area if len(road)else 0.
    delta=coverage.compare(c,R,rows,P,q,G)
    nearby=sum(q.intersection(sh.from_geojson(v['roof'])).area for j,v in inv.items() if j!=k and v['category']!='suspect')
    return q,wall,dict(roof=sh.to_geojson(q),wall=sh.to_geojson(wall),source='inferred',em=False,components=regions,
        iou_to_control=footprints.overlap(P,q),lost_m2=P.difference(q).area,gained_m2=q.difference(P).area,
        prior=footprints.support_metrics(P,G),proposal=footprints.support_metrics(q,G),neighboring_footprint_overlap=nearby,
        intersection_direct_road=area,evidence=delta,delta={r:h['candidate']['balanced']-h['fixed']['balanced'] for r,h in delta.items()})
def run():
    s=os.environ['SITE'];validate_checkpoint(s);inv=load('inventory.json')
    ctrl,base,sc=scene11(s,bundles('.'))
    root=P2/'recession'/s;root.mkdir(exist_ok=True,parents=True);cam=None
    for k,r in ctrl.items():
        origin=P2/'extent'/s/k
        z=load(origin/'result.json')
        if not z['variants']:continue
        a=load(origin/'outline.json')['evidence']['primary'];p,q=a['fixed'],a['candidate']
        if p['unsupported']-q['unsupported']<=max(25,q['lost']):continue
        if not cam:cam=registered.Cameras()
        out=root/k;out.mkdir(exist_ok=True)
        if (out/'result.json').exists():continue
        m=dict(site=s,id=k,status='not_applicable',variants={},choice=None,protected=r['high_group']=='high')
        t=time.monotonic()
        try:evaluate(inv[k],r,base[k],sc,cam,out,m,inv,outline)
        except (ValueError,KeyError,IndexError,sh.errors.GEOSException)as exc:
            if 'parent view mismatch' in str(exc) or 'denominator' in str(exc)or 'rays changed' in str(exc):raise
            m['why']=str(exc)[:200];(out/'trace.txt').write_text(traceback.format_exc())
        m['elapsed']=time.monotonic()-t
        print(s,k,m['status'],m['choice'],m.get('why',''),round(m['elapsed'],2),flush=True)
        save(out/'result.json',m)
    if cam:save(root/'consumed.json',cam.receipts)
if __name__=='__main__':run()
