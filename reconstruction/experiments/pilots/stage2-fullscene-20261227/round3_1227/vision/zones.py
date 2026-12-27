from core import *
from pathlib import Path
from collections import Counter,defaultdict
import shapely as sh
import numpy as np
from scipy.ndimage import label
X=Path(__file__).resolve().parents[1];P=X/'private';D=P/'slabs';rows=load(D/'records.json');ans=load(D/'bound.json');core=load(X/'vision/water.json')['rows'];sid='reservoir';tr=np.load('ground_d/out/reservoir/Terrain.npz');water=tr['v'][tr['f'][tr['mat']==load('assembled_d5/reservoir/rt/manifest.json')['material_names'].index('water')]];tree=sh.STRtree(sh.polygons(water[:,:,:2]));pts=defaultdict(list);labels={'leaf','tuft','plant'};group=defaultdict(list);items=[];out=[]
for z,m in zip(rows,ans,strict=True):
 assert z['id']==m['id'] and z['sha256']==sha(D/z['file']);rp=D/m['key']/'receipt.json';ticket=load(rp);j=m['row']-1;assert sha(rp)==m['receipt'] and ticket['job']['rows'][j]=={'id':z['id'],'hash':z['sha256']} and ticket['answers'][j]==m['choice'] and ticket['response']==sha(rp.parent/'answer.txt') and ticket['job']['source']==sha(D/'records.json') and ticket['exit']==0 and ticket['model_line']==ticket['job']['model']=='gpt-6.2-sol'
 a=z['images'];assert z['depth_ok']==sum(t['gap']is not None and abs(t['gap'])<.65 for t in a);assert z['valid']==(z['depth_ok']>=2 and not any(t['gap']is not None and t['gap']<=-.65 for t in a) and z['depth_count']>=2 and z['occluded']<2 and z['min_deg']>=10 and min(t['pixels']for t in a)>=8);pts[tuple(z['rc'])].append((z,m))
assert len(pts)==182
for rc,[(a,u),(b,v)] in sorted(pts.items()):
 assert a['patch']==b['patch'] and a['xyz']==b['xyz'] and (a['cohort'],b['cohort'])==('A','B');pair={q['sensor'] for q in a['images']+b['images']};assert len(pair)==6
 k=a['patch'];x,y,h=a['xyz'];box=sh.box(x-.25,y-.25,x+.25,y+.25);ix=tree.query(box,predicate='intersects');assert len(ix) and np.all(np.abs(water[ix,:,2]-h)<1e-5);covered=float(box.intersection(sh.union_all(tree.geometries[ix])).area/.25);valid=a['valid'] and b['valid'];at_center=core[k]['xyz']==a['xyz'];conflict=at_center and core[k]['decision']=='unknown';kind='inadequate' if not valid else (u['choice'] if u['choice']==v['choice'] else 'conflict');wants=kind in labels and covered>.9999 and not conflict
 it=dict(patch=k,rc=rc,xyz=a['xyz'],a=u['choice'],b=v['choice'],tickets=[u['key'],v['key']],rows=[u['row'],v['row']],center=at_center,old_conflict=conflict,valid=valid,covered=covered,out=kind,view_distinct=len(pair),rt=False,draw=False,count_support=0);items.append(it)
 if wants:group[k,kind].append(it)
# Common class and 4-connected support. A single-cell candidate stays in the ledger, never spread to neighbours.
for (k,kind),selected in group.items():
 coords=np.array([t['rc']for t in selected]);u=coords-coords.min(axis=0);mask=np.zeros(u.max(axis=0)+1,'?');mask[tuple(u.T)]=True;L,n=label(mask);i=L[tuple(u.T)]
 for j in range(1,n+1):
  seq=[t for t,q in zip(selected,i)if q==j]
  for t in seq:t['count_support']=len(seq)
  if len(seq)<2:continue
  for t in seq:t['draw']=True
  boxes=[sh.box(x-.25,y-.25,x+.25,y+.25)for x,y,_ in [t['xyz']for t in seq]];union=sh.union_all(boxes);z=union.buffer(-.17,quad_segs=6).buffer(.15,quad_segs=6).intersection(union).simplify(.012,preserve_topology=True).intersection(union);assert z.is_valid and z.area>0 and z.difference(union).area<1.e-7 and all(z.contains(b.centroid) for b in boxes)
  ts=sh.get_parts(sh.constrained_delaunay_triangles(z));ts=sh.orient_polygons(ts);assert abs(sum(sh.area(ts))-z.area)<1.e-7;tri=sh.get_coordinates(ts).reshape(-1,4,2)[:,:3,:];xy,idx=np.unique(tri.reshape(-1,2),axis=0,return_inverse=True);anchor=xy.mean(axis=0);v=(xy-anchor).astype('f4');f=idx.reshape(-1,3);area=sh.area(sh.polygons(v[f]));assert float(area.min())>1e-8
  out.append(dict(id='wzone_%03d'%len(out),patch=k,kind=kind,rc=[t['rc']for t in seq],source='inferred',rt=False,anchor=[*anchor,float(seq[0]['xyz'][2])+.005],xy=v.tolist(),tri=f.tolist(),overlay_m2=float(area.sum()),scope='schematic inset, not measured margin or species'))
q=dict(items=items,groups=out,registry=sha(D/'records.json'),bound=sha(D/'bound.json'),old=sha(X/'vision/water.json'),counts=dict(Counter(t['out']for t in items)),drawn=sum(t['draw']for t in items),script=sha(__file__),scope='selected spectral cells only. Values do not describe a census. Two photo cohorts; same model, related flight.')
print('ZONES',q['counts'],q['drawn'],[(x['kind'],len(x['rc']))for x in out],[(t['patch'],t['out'])for t in items if t['center']]);save(X/'vision/zones.json',q)
