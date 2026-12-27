"""Independent tester on reopened D5 copies. Does not load apply.py."""
import bpy, sys, json, numpy as np
from pathlib import Path
from mathutils.bvhtree import BVHTree
from collections import Counter
from functools import lru_cache

L=Path(__file__).resolve().parent
root=L/sys.argv[-1]
assert root.parent==L and (root/'PASS.json').exists()


def world(x,o):
    m=np.array(o.matrix_world,dtype=float)
    return np.asarray(x)@m[:3,:3].T+m[:3,3]


def vertices(o):
    v=np.empty((len(o.data.vertices),3),'f4');o.data.vertices.foreach_get('co',v.ravel())
    return world(v,o)


def fill(f):
    ids=np.empty((len(f.data),),'i4');f.data.foreach_get('value',ids);return ids


def sample(xy):
    ok,p,n,i=ground.ray_cast((*(xy-translation[:2]),high),(0.,0.,-1.))
    return int(ok and i>=0 and radio[i]==code and evidence[i]<2 and n.z>.90)


def street(origin,direction,d):
    q=origin+direction*d
    t=np.r_[-direction[1],direction[0]]
    # Distinct off-grid offsets deliberately not in the solver stencil.
    total=sum(sample(q+t*step) for step in [-12.75,-9.25,-6.75,-3.25,-1.75,1.75,3.25,6.75,9.25,12.75])
    return dict(point=sample(q),across=total)


@lru_cache(None)
def tree(name,old):
    o=bpy.data.objects[name];me=o.data
    if old and name in changed:
        v=np.load(Path('seat_v5')/s/(name+'.npz'))['v']
    else:v=vertices(o)
    me.calc_loop_triangles()
    f=np.empty((len(me.loop_triangles),3),'i4');me.loop_triangles.foreach_get('vertices',f.ravel())
    return BVHTree.FromPolygons(v.tolist(),f.tolist(),all_triangles=True)


def overlaps(k,low,high):
    ids=np.flatnonzero(((boxes[:,0]<=high+.5)&(boxes[:,1]>=low-.5)).all(1))
    hits=[];existed=[]
    for idx in ids:
        name=names[idx]
        if name==k:continue
        if tree(k,False).overlap(tree(name,False)):
            if tree(k,True).overlap(tree(name,name in changed)):existed.append(name)
            else:hits.append(name)
    return hits,existed

allrows=[]
for path in sorted(root.glob('*/result.json')):
    s=path.parent.name;report=json.loads(path.read_text()); rows=[r for r in report['records'] if r['changed']]
    assert len(rows)==report['changed']
    if not rows:continue
    changed={e['id'] for e in rows}
    tree.cache_clear()
    bpy.ops.wm.open_mainfile(filepath=str(path.parent/'copy.blend'),load_ui=False)
    ground=bpy.data.objects['Terrain'];translation=np.array(ground.matrix_world.translation);high=ground.bound_box[1][2]+30
    header=json.loads(str(np.load(Path('ground_d/out')/s/'Terrain.npz')['header']));code=header['materials'].index('asphalt')
    radio=fill(ground.data.attributes['radio_class']);evidence=fill(ground.data.attributes['source_code'])
    names=[];boxes=[]
    for ob in bpy.context.view_layer.objects:
        if ob==ground or ob.type!='MESH':continue
        b=world(ob.bound_box,ob); boxes.append([b.min(0),b.max(0)]);names.append(ob.name)
    boxes=np.array(boxes)
    for r in rows:
        k=r['id'];v=vertices(bpy.data.objects[k]);v0=np.load(Path('seat_v5')/s/(k+'.npz'))['v'].astype(float)
        z=v0[:,2]; top=z>z.max()-.55*min(1.,np.ptp(z)/3.870435901059278)
        move=np.median(v[top,:2]-v0[top,:2],axis=0);shift=v[top,:2].mean(0)-v0[top,:2].mean(0)
        u=shift/np.linalg.norm(shift);prior=np.array(r['prior']['upstream_axis']);d=r['road']['distance']
        src=np.array(r['foot_world'][:2]);hits,existed=overlaps(k,v.min(0),v.max(0))
        # No claim that the old unconstrained axis is a true aim.
        a=dict(site=s,id=k,prior_axis=street(src,prior,d),motion=street(src,u,d),opposite=street(src,-u,d),
               overlap_new=hits,overlap_preexisting=existed,motion_m=float(np.linalg.norm(shift)),
               motion_normal_dot=float(u@r['road']['normal']))
        assert a['motion_normal_dot']>.998
        allrows.append(a)
    print('audit',s,len(rows),flush=True)
(root/'independent.json').write_text(json.dumps(allrows,allow_nan=False,indent=1))
print('paired result',len(allrows),{k:(sum(r[k]['point'] for r in allrows),sum(r[k]['across'] for r in allrows)) for k in ['prior_axis','motion','opposite']})
print('overlap',[(r['site'],r['id'],r['overlap_new'],r['overlap_preexisting']) for r in allrows if r['overlap_new'] or r['overlap_preexisting']])
assert not any(r['overlap_new'] for r in allrows)
# Old pole/canopy contact may newly reach the shifted head. Do not edit
# through an existing obstruction either. Keep it for separate review.
assert not any(r['overlap_preexisting'] for r in allrows), 'staged lamps still intersect existing obstacles'
