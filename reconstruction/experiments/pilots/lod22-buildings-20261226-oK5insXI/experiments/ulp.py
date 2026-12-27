from foundation import *
import hypothesis as h
from meshcraft import solid,snap_roof
from join_policy import Scene,bundles,self_count,tri
import structure
from footprints import f32
def shrink(P,avoid,offset):
    clipped=P.difference(avoid.buffer(offset,join_style='mitre'))
    if not isinstance(clipped,sh.Polygon) or clipped.interiors:raise ValueError('overlap changed components')
    return f32(clipped.simplify(offset*.35))
def model(c,R,avoid,offset):
    P,W=[sh.from_geojson(c[tag])for tag in ['roof','wall']]
    A=sh.orient_polygons(shrink(W,avoid,offset))
    B=snap_roof(shrink(P,avoid,offset),A)
    diff=[max(x.hausdorff_distance(y),x.boundary.hausdorff_distance(y.boundary))for x,y in [(P,B),(W,A)]]
    need(max(diff)<.001 and all(q.is_valid for q in [A,B]),'movement '+str(diff))
    need(B.intersection(avoid).area<1.e-9,'residual overlap')
    cap=float(structure.predict(R,sh.get_coordinates(h.faces(structure.structure_lines(R),B))).min()-.25)
    roof=h.top(B,A,R,cap,[]);wall,report=h.underside(A,cap,c['base'],merge_nearby=.0001)
    z=solid(wall,roof)
    return (roof,wall),dict(roof=sh.to_geojson(B),wall=sh.to_geojson(A),geometry=z,area_changed=P.symmetric_difference(B).area,max_hausdorff_m=max(diff),foundation=report)
if __name__=='__main__':
 import traceback
 I=load('inventory.json');scene=load('scene.json');p=Scene(bundles(src(scene['coarse'])),0)
 for key in sys.argv[1:]:
    c=I[key];P=sh.from_geojson(c['roof']);R=load(Path('objects')/key/'fit.json')
    avoid=sh.union_all([sh.from_geojson(v['roof']) for k,v in I.items() if k!=key and 'roof'in v and sh.from_geojson(v['roof']).distance(P)<.1])
    q=p.contacts(key,p.bodies[key])
    print(key,'before',q,'intersection',P.intersection(avoid).area)
    for e in (.00012,.00022,.00035):
        try:
            (roof,wall),rec=model(c,R,avoid,e)
            t=np.vstack([tri(roof),tri(wall)])
            hits=p.contacts(key,t);own=self_count(t)
            print(key,e,'max',rec['max_hausdorff_m'],'area',rec['area_changed'],'after',hits,own)
            if not hits and not own:
                p.put(key,t);break
        except Exception as x:print(type(x).__name__,str(x)[:140])
