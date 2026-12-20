"""Build a parallel revision exclusively from the fixed scene inputs.
Do not re-infer any locations from the holdout images or the audit tracks.
"""
from clockwork import *
from common import Scene,base,decode,groupfile
from shapely.geometry import shape
from terrain import mesh,interior
from geo import test_ground
from cars import outline
from scipy.spatial import cKDTree
import shutil,sys
from floor2 import build as fit
from finalize import roots,strip
def build(name='candidate',trees='crownD',buildings='facadeC'):
    dest=V/'review'/name
    assert dest!=wk and dest!=before
    dest.mkdir(exist_ok=True)
    s=Scene();g,d=base(s);src=Scene()
    for k in ['evidence.json','base.npz','train.json','vehicles.npz','vehicles.json','vehicle-ids.json','template-faces.npz','tracked.npz','face-repair.json','road-updates.json','wheel-review.json','car_solutions.json','assembly-review.json','levels.npz','levels.json','elevated.npz']:
        shutil.copyfile(wk/k,dest/k)
    for k in ['footprints.json','buildings.npz','buildings.json','wall-review.json']:
        shutil.copyfile(V/'review'/buildings/k,dest/k)
    s.work=dest;new=fit(s)
    orig=np.load(V/'review/assembledA/original/ground.npz')
    road=np.load(V/'review/roadB/ground.npz')
    # The local road correction is admissible only where it is independent of the facade change.
    active=(road['domain']!=orig['domain'])|~np.isclose(road['grade'],orig['grade'],rtol=0,atol=0,equal_nan=True)
    assert not np.any(active&(orig['building']|new['building']))
    assert np.array_equal(orig['domain'][active],new['domain'][active])
    for k in new:new[k][active]=road[k][active]
    assert not np.any(new['domain']&~d['valid'])
    np.savez(dest/'ground.npz',**new)
    groupfile(s,'terrain',mesh(g,new,s.config['tile_m']));test_ground(s)
    fp=get(dest/'footprints.json');old=get(before/'footprints.json')
    assert {q['id']for q in fp}=={q['id']for q in old}
    polys=[shape(q['poly'])for q in fp]
    for q in get(dest/'vehicles.json'):
        poly=outline(q['xy'],q['yaw'],*q['size'][:2])
        assert all(poly.intersection(x).area<.025 for x in polys),q['id']
    source=Scene();source.work=V/'review'/trees
    if trees=='crownD':source.work=V/'review/roadB'
    keep={m['id']:m for m in get(V/'review/roadB/trees.json')}
    rows=[]
    for meta,v,f,p in decode(source,'trees'):
        if meta['id'] not in keep:continue
        a=keep[meta['id']]
        m=strip(meta)
        for k in ['plant_colour','plant_clear','slab']:m[k]=a[k]
        rows.append((m,v,f,p))
    assert len(keep)==len(rows)
    groupfile(s,'trees',rows)
    edits=roots(s,original=dest,save_to=dest)
    note=get(dest/'assembly-review.json');note.update(roots=edits,tree_fit=trees,masses=Path(buildings).name)
    dump(dest/'assembly-review.json',note)
    print('built',dest)
if __name__=='__main__':build(*sys.argv[1:])
