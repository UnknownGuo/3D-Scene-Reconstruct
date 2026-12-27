from core import *
import shapely as sh
from pathlib import Path
import numpy as np,json
root=Path(__file__).resolve().parents[1];d=root/'private/initial';s=d/'survey';v=load(s/'bound.json');single={q['request']['id']:q for q in load(s/'confirmation.json')};inputs={q['id']:q for q in load(s/'records.json')};original={z['request']['id']:z['answer']for z in load(d/'bound_gpt-6.2-sol.json')}
w=Path('water/out/reservoir');prior=load(w/'audit.json')['rescanned_previous'];tr=np.load('ground_d/out/reservoir/Terrain.npz');z=np.load(w/'votes.npz');mapping={tuple(rc):i for i,rc in enumerate(z['rc'])};water=tr['v'][tr['f'][tr['mat']==load('assembled_d5/reservoir/rt/manifest.json')['material_names'].index('water')]];tree=sh.STRtree(sh.polygons(water[:,:,:2]));rows={};hist={}
for q in v:
 name=q['id'];t=inputs[name];x,y,h=t['xyz'];cell=np.array([y,x])*2;rc=np.floor(cell).astype(int);assert list(rc)in t['cells'];i=mapping[tuple(rc)];singleq=single.get(name,{});group=q['choice'];one=singleq.get('answer');nv=len(t['images']);a=dict(group=group,single=one,original=original.get(name),batch_ticket=q['key'],single_ticket=singleq.get('key'),views=nv,review='three' if nv>=3 else 'two_views_only',xyz=t['xyz'],position='wet_grid_medoid',depth=int(z['depth_ok'][i]),occluded=int(z['occluded'][i]),min_deg=t['min_deg'],inferred=True,place_layer=False,decision='unknown',rt=False);rows[name]=a
 if name.startswith('H'):
  old=prior[int(name[1:])];assert old['cells']==t['cells'] and old['wl']==h
  hist[name]={k:old[k]for k in ('peak','cloud_high','entities','keep','water_verified','dz_after_m')};
  if nv>=3 and old['water_verified'] and not old['cloud_high'] and not old['entities'] and not old['keep'] and group in ('reflection','open_water'):a['decision']='water_not_supported_pillar'
  continue
 # GPT only describes the observed centre: never extrapolate to all cells of the AQ patch.
 assert nv==3 and singleq['model_line']=='gpt-6.2-sol'
 if group!=one or group!='floating_vegetation' or a['depth']<2 or a['occluded']>=2 or any((k['depth_minus_target_m'] or 0)<-.65 for k in t['images']):continue
 patch=sh.Point(x,y).buffer(.21,quad_segs=6);ix=tree.query(patch,predicate='intersects');assert np.all(np.abs(water[ix,:,2]-h)<.00001);over=sh.union_all(tree.geometries[ix]);frac=patch.intersection(over).area/patch.area;a['wet_area_fraction']=frac
 if frac<.9999:continue
 a.update(decision='floating_vegetation',place_layer=True,scope='sample_marker_not_extent_or_species',offset=.006,radius=.21,footprint_xy=list(patch.exterior.coords)[:-1][::-1])
assert len(hist)==29 and len(rows)==35
out=dict(rows=rows,historic=hist,floor_changed=0,scope='display samples only; not species, detections, or radio',baseline=sha(w/'audit.json'),inputs={str(t.relative_to(d)):sha(t)for t in [s/'records.json',s/'bound.json',s/'confirmation.json',d/'bound_gpt-6.2-sol.json']});save(root/'vision/water.json',out);print([(k,x['decision'],x['views'],x['depth'])for k,x in rows.items()if x['decision']!='water_not_supported_pillar'])
