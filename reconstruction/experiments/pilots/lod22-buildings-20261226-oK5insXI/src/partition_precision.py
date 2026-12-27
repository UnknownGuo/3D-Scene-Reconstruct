"""Tolerance repair of shared floating-point edges for an already admissible
same-footprint alternative. No widening, no new release or EM geometry.
The previous rejected large-outline test remains separately available.
"""
from foundation import *
import hypothesis as h
from meshcraft import solid,snap_roof
from join_policy import self_count,tri
import structure
from footprints import f32
def shrink(P,avoid,offset):
    clipped=P.difference(avoid.buffer(offset,join_style='mitre'))
    if not isinstance(clipped,sh.Polygon) or clipped.interiors:raise ValueError('overlap changed components')
    # Quantise new endpoints toward the original polygon. A blind float32
    # cast can widen an oblique wall by half a storage unit.
    xy=sh.get_coordinates(clipped.simplify(offset*.35))[:-1]
    u=xy.astype('f')
    for i in np.flatnonzero(~sh.covers(P,sh.points(u))):
        step=np.abs(np.spacing(u[i]))
        choices=u[i]+(np.indices((5,5)).reshape(2,-1).T-2)*step
        choices=choices[sh.covers(P,sh.points(choices))]
        need(len(choices)>0,'no inward representation')
        u[i]=choices[np.argmin(np.linalg.norm(choices-xy[i],axis=1))]
    return f32(sh.Polygon(u))
def model(c,R,avoid,offset):
    P,W=[sh.from_geojson(c[tag])for tag in ['roof','wall']]
    A=sh.orient_polygons(shrink(W,avoid,offset))
    B=snap_roof(shrink(P,avoid,offset),A)
    diff=[max(x.hausdorff_distance(y),x.boundary.hausdorff_distance(y.boundary))for x,y in [(P,B),(W,A)]]
    need(max(diff)<.0006 and all(q.is_valid for q in [A,B]),'movement '+str(diff))
    need(B.intersection(avoid).area<1.e-9,'residual overlap')
    cap=float(structure.predict(R,sh.get_coordinates(h.faces(structure.structure_lines(R),B))).min()-.25)
    roof=h.top(B,A,R,cap,[]);wall,report=h.underside(A,cap,c['base'],merge_nearby=.0001)
    z=solid(wall,roof)
    return (roof,wall),dict(roof=sh.to_geojson(B),wall=sh.to_geojson(A),geometry=z,area_changed=P.symmetric_difference(B).area,max_hausdorff_m=max(diff),foundation=report)

def retest(c,inv,db,current,cams,prior):
    from registered import sample_views,old_parts,fuse
    from audit import part
    k=c['target'];base=Path('objects')/k;d=base/'seam';d.mkdir(exist_ok=True)
    P=sh.from_geojson(c['roof']);W=sh.from_geojson(c['wall'])
    neighbors={n:sh.from_geojson(q['roof'])for n,q in inv.items() if k!=n and 'roof'in q}
    affected={n:p for n,p in neighbors.items() if p.distance(P)<.001}
    avoid=sh.union_all(list(affected.values()))
    overlap=P.intersection(avoid).area
    rec=dict(source='inferred',em=False,status='not_numeric',other=list(affected),prior_overlap_m2=overlap,trials=[])
    # Only an already coincident edge may be retessellated. The largest
    # tolerated displacement is below 0.6 mm and never defines a new roof plan.
    if not set(affected).intersection(prior) or overlap>.0002 or P.interiors or W.interiors:
        return None,rec
    R=load(base/'fit.json')
    if R['kind'] not in ('deck','hip','gable','shed'):return None,rec
    obs=np.load(base/'samples.npz')['U']
    rows=cams.rows(c)
    old=load(base/'views.json')['summary']
    if not rows or any(not old[r] or not old[r]['coarse']['n']for r in ('primary','review')):return None,rec
    for e in (.00012,.00022,.00028,.00035):
        step=dict(inward_m=e);rec['trials'].append(step)
        try:
            (roof,wall),q=model(c,R,avoid,e)
            Q=sh.from_geojson(q['roof']);A=sh.from_geojson(q['wall'])
            need(Q.difference(P).area<.00001 and A.difference(W).area<.00001,'widening')
            need(q['area_changed']<.00005*P.area,'excess area change')
            T=np.vstack([tri(roof),tri(wall)])
            hits=current.contacts(k,T);own=self_count(T)
            need(not hits and not own,'unresolved intersections '+str((hits,own)))
            p=roofs_at(tri(roof),obs)
            need(np.isfinite(p).all() and np.max(abs(p-structure.predict(R,obs)))<.0005,'sample set changed')
            models=dict(coarse=old_parts(db,k),display=fuse([part(db,k+'.wall'),part(db,k+'.roof')]),seam=fuse([wall[:2],roof[:2]]))
            scores=sample_views(c,models,rows,d)
            need(all(r['coarse']==old[a]['coarse'] and r['seam']['within30']>=max(r['coarse']['within30'],r['display']['within30']) for a,r in scores.items()),'depth guard')
            np.savez_compressed(d/'geometry.npz',wall_v=wall[0],wall_f=wall[1],roof_v=roof[0],roof_f=roof[1],roof_id=roof[2])
            step['ok']=True
            rec.update(q,status='verified',depth=scores,hits=hits,self=own,n=len(obs),
                reason='Coincident partitions with sub-millimetre overlap. Adjacent faces move inward within numerical tolerance. Separate terrain-conforming candidate underside, unsupported portions remain inferred.')
            save(d/'evaluation.json',rec)
            return T,rec
        except (ValueError,IndexError,KeyError,sh.errors.GEOSException)as ex:
            step['failure']=repr(ex)[:180]
    rec['status']='guarded'
    save(d/'evaluation.json',rec)
    return None,rec
