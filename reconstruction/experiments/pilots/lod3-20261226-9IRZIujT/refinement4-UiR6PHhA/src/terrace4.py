"""Compete inferred terrace extents using the union of every changed primary ray."""
from heat4 import *
from project4 import Sums,make,render,altered,hits,err
from deck4 import plane_parts,change
from shapely.geometry import Polygon
from scipy.sparse.csgraph import connected_components
def regularize(h,original,units,pad=0.,bridge=False):
    upper,_,higher=plane_parts(h,original['top'])
    centers=np.array([o['evidence']['axis'][:2]for o in units])
    V=np.asarray(units[0]['evidence']['facing_vector'])[:2];U=-left(V)
    basis=np.stack([U,V],1)
    pitch=float(np.median([o['evidence']['width']for o in units]))+.19
    coords=centers@basis
    dx=abs(coords[:,None,:]-coords[None,:,:]);same=(dx[:,:,1]<.49)&(dx[:,:,0]<=(3.8 if bridge else 1.88)*pitch)
    n,m=connected_components(same,directed=False)
    boxes=[]
    for j in range(n):
        group=coords[m==j]
        lo=group.min(0)-np.array([pitch*.71,.91])-pad
        hi=group.max(0)+np.array([pitch*.71,1.97])+pad
        a,b=lo;x,y=hi
        boxes.append(Polygon(np.asarray([[a,b],[x,b],[x,y],[a,y]])@basis.T))
    safe=upper.difference(higher).buffer(-.10,join_style=2)
    shape=sh.union_all(boxes).buffer(.23,join_style=2).buffer(-.23,join_style=2).intersection(safe)
    shape=sh.set_precision(shape,.001).simplify(.018,preserve_topology=True)
    shape=sh.union_all([p for p in sh.get_parts(shape)if p.area>.45])
    need(shape.is_valid and upper.contains(shape)and higher.disjoint(shape) and .9<shape.area<.73*upper.area,'unsafe boundary')
    return dict(original,cut=sh.to_geojson(shape),area=shape.area,layout='regularized strips',expansion_m=pad,bridge=bridge)
def compare(q,h,models,deck):
    candidates=[None];denied=[]
    for pad,fill in [(0.,False),(.34,False),(.74,True),(1.14,True)]:
        try:
            d=regularize(h,deck,models,pad,fill)
            corrected=change(h,d);s=Surface(corrected)
            for o in models:
                audit_contacts(o,s);need(clearance(o,s,False)>-.016,'cut intersects unit')
            candidates.append(d)
        except ValueError as e:denied.append(dict(pad=pad,reason=str(e)))
    if len(candidates)==1:candidates.append(dict(deck,layout='bounded union'))
    arrays=[make(change(h,d),models if d else [])for d in candidates]
    # Compare body-free terraces as well; body gain cannot be attributed to changing the roof.
    bare=[make(change(h,d),[])for d in candidates[1:]]
    sums=Sums(1,len(arrays)+len(bare));availability=[]
    for row,C in primary(q,False):
        z=C['z'];depth=[render(C,s)[0]for s in arrays+bare]
        m=np.logical_or.reduce([altered(depth[0],d)for d in depth[1:]])&hits(z)
        if not m.any():continue
        errors=[err(d[m],z[m])for d in depth];sums.add(np.zeros(m.sum(),int),errors)
        availability.append(dict(frame=row['i'],pixels=int(m.sum())))
    cost=sums.cost(0);selected=int(np.argmin(cost[:len(arrays)]))
    if sums.pix[0]<220 or sums.views[0]<2:selected=0
    record=dict(candidates=[None]+[{k:d[k]for k in ('layout','area','expansion_m','bridge')if k in d}for d in candidates[1:]],
                metrics=sums.measures(0),costs=cost,selected=selected,frames=availability,conflicts=denied,
                ordering='baseline, deck+heaters for each candidate, then bare terraces in the same order')
    return candidates[selected],record
def prepare(k):
    q=DATA/k
    r=Roof(q);h=base(k);rejected=[]
    models,d,s=collect(r,h,rejected)
    trial=None
    if d:
        proposed=d
        d,trial=compare(q,h,models,d)
        if not d:
            for o in models:decline(rejected,o['candidate'],'no primary gain from combined terrace + machines',o['evidence']['quality'])
            trial['unused']=proposed;models=[]
    first=dict(models=models,deck=d,comparison=trial,denied=rejected)
    if models or rejected:
        print(now(),k,len(models),len(rejected),trial['selected']if trial else'-',np.round(trial['metrics']['cost'],3)if trial and trial['metrics']['pixels']else'-')
    commit(q/'heating.json',first)
if __name__=='__main__':
    for k in (sys.argv[1:] or readlist()):prepare(k)
