"""Construct independently editable eaves, plane patches, vertical steps, and raised boxes."""
from foundation import *
from meshcraft import Shell,wall_parts,snap_roof,solid
from plane_mesh import join_perimeter
from join_policy import self_count,tri
from hypothesis import faces,underside
from regular_roof import learn,predict
import structure
from surface_review import evaluate

def upper(S,poly,R,features):
    shapes=[sh.from_geojson(b['foot'])for b in features]
    def height(xy):return structure.predict(R,xy)
    boundaries=structure.structure_lines(R)
    # Assign distinct planar patches to the offset bands and the transitional faces.
    for q in faces(boundaries+[p.exterior for p in shapes],poly):
        p=q.representative_point()
        xy=np.array(p.coords);side=int(structure.planes(R,xy).argmin())
        cut=0
        if R.get('levels'):
            from rhythm import local
            u=local(R['T'],xy)[0,0]
            cut=sum(u>v for h in R['levels'] for v in h['values'][0][1:-1])
        tag=10+side+4*cut
        i=next((j for j,b in enumerate(shapes)if b.contains(p)),None)
        if i is None:S.face(q,height,tag)
        else:
            tag=1000+i
            z=features[i]['elevation']
            S.face(q,lambda x:np.full(len(x),z),tag)
            pts=sh.get_coordinates(sh.orient_polygons(q).exterior)
            for a,b in zip(pts,pts[1:]):
                if sh.distance(sh.Point((a+b)/2),shapes[i].exterior)>.00001:continue
                h,g=height(np.array([a,b]))
                need(max(h,g)<z-.035,'feature below adjacent roof')
                S.panel(np.r_[b,z],np.r_[a,z],np.r_[a,h],np.r_[b,g],tag)
    return S
def build(Q,W,m,base):
    S=Shell();R=m['shape'];step=m['low']
    hi=sh.from_geojson(step['upper']) if step else Q
    upper(S,hi,R,m['boxes'])
    if step:
        lo=sh.from_geojson(step['foot']);z=step['level']
        need(lo.intersection(hi).area<1e-7 and lo.union(hi).symmetric_difference(Q).area<.00001,'split changed outline')
        join_perimeter(S,hi,hi,z)
        S.face(lo,lambda x:np.full(len(x),z),50)
    join_perimeter(S,Q,W,base)
    return S.make()
def plan(c,inv):
    import terrace
    P=sh.orient_polygons(sh.from_geojson(c['roof']));W=sh.from_geojson(c['wall'])
    # Prefer the archived wall and protected foot. For a preexisting gap or
    # submillimetre shared line use the audited, independent preview support.
    if W.equals(P):
        try:
            Q,ev=terrace.outline(c,inv)
            if c['old_status']!='joined' or ev['shift_m']>0:
                return Q,dict(support='separate',seam=ev)
        except ValueError:pass
    walls,w=wall_parts(dict(c,movable_intermediate=True),max(c['z0']+.5,c['base']+2.))
    Q=snap_roof(P,w)
    return Q,dict(support='original',seam=dict(shift_m=P.hausdorff_distance(Q),delta_m2=P.symmetric_difference(Q).area))
def assemble(c,Q,plan,m,full=False):
    z=m['low']['level'] if m['low'] else float(predict(m,sh.get_coordinates(sh.segmentize(Q,.15))).min())
    base=float(z-.17);need(z>c['base']+1.6,'insufficient wall clearance')
    report=dict(plan);report['zbase']=base
    if plan['support']=='original':
        try:
            walls,W=wall_parts(dict(c,movable_intermediate=True),base)
            wall=walls['.wall']
        except ValueError as exc:
            if str(exc)!='observed floor reaches proposed eave' or m['low']:raise
            from meshcraft import inclined_seam
            base=inclined_seam(c,Q,m['shape'])
            walls,W=wall_parts(dict(c,movable_intermediate=True),base)
            wall=walls['.wall'];report['inclined']=True
    else:
        W=Q
        wall,qa=underside(Q,base,c['base'],merge_nearby=.0001)
        report['foundation']=qa
    roof=build(Q,W,m,base)
    report['solid']=solid(wall,roof)
    report['self_count']=self_count(np.vstack([tri(wall),tri(roof)]))
    need(not report['self_count'],'self intersection')
    return roof,wall[:2],report
def write_and_check(d,roof,wall):
    d.parent.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(d,roof_v=roof[0],roof_f=roof[1],roof_id=roof[2],wall_v=wall[0],wall_f=wall[1])
    with np.load(d)as a:
        vv,ff,ids=a['roof_v'],a['roof_f'],a['roof_id']
        solid((a['wall_v'],a['wall_f']),(vv,ff))
        return vv[ff].astype(float),evaluate(vv,ff,ids)
