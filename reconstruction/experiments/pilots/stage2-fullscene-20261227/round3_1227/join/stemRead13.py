from pathlib import Path
import bpy,runpy,sys,hashlib,json,numpy as np,collections
H=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();load=lambda p:json.loads(p.read_text());X=Path(__file__).resolve().parents[1];s=bpy.context.scene;site=s['site'];args=sys.argv[sys.argv.index('--')+1:];out,terrain,mode=args[:3];d=X/out/site;p=d/'delta.json';base=Path('assembled_d5',site);md=load(base/'rt/manifest.json');vl=s.view_layers[0];bpy.context.window.view_layer=vl
for layer in s.view_layers:layer.update()
def code(name):return runpy.run_path(str(X/(name+'.py')))
A=code('arch/apply');L=code('join/roads10');G=code('green/apply');fs=A['field'];objects=s.objects

def tally(a,l,t):
 lamps=[r for r in l['records']if r['changed']];w=L['World'](site);contact=L['physical_intersections'](vl.objects,{r['id']for r in lamps}) if lamps else {};bad=0;beam=0;mixed=0
 for r in lamps:
  k=r['id'];o=objects[k];assert o.data==objects['EV_'+k].data and o.get('kind')=='lamp' and r==json.loads(o['r3_lamp'])==json.loads(objects['EV_'+k]['r3_lamp']);road=r['road'].copy();mixed+=int(r['classification']['mixed']);
  for key in ['normal','tangent']:road[key]=np.array(road[key])
  rr=L['rays'](w,np.array(r['foot_world'][:2]),road,np.asarray(r['test_origin']),k);clear=sum(x['clear'] for x in rr);beam+=clear;bad+=int(not rr[0]['clear'] or clear<4)
 for r in l['records']:
  if not r['changed']:assert 'r3_lamp'not in objects[r['id']]
 shells={o.name:o for o in vl.objects if o.get('kind')=='building'};nondefault=0;facets={};visual=0;single=0;missing=0;assigned=0;extras=0
 for key,o in shells.items():
  m=o.data;assert m==objects['EV_'+key].data;facets[key]=A['facet_sha'](m);f,idx=A['get'](m);rc=fs(m,'radio_class');nondefault+=int(np.any(rc!=md['material_names'].index('concrete')));mat=np.array([u.get('radio_material','') for u in m.materials]);assert np.all(mat[idx]==np.array(['field_'+n for n in md['material_names']])[rc]),key
  for z in json.loads(m.get('r3_continuous_finish','[]')):
   assert np.array_equal(idx[z['faces']],z['slots']);single+=int(len(z['faces'])==1);visual+=int(len(z['faces'])==1 and any(m.materials[i].name.startswith('屋面')for i in idx[z['faces']]))
 for z in a['changes']:
  m=shells[z['id']].data;assert np.all(fs(m,'radio_class')[z['faces']]==md['material_names'].index(z['material']));assigned+=len(z['faces']);assert 'r3_material_source'in m
 for z in a['extras']:
  o=objects[z['id']];assert o.parent.name==z['parent']and o.get('geom_source')=='inferred'and o.data==objects['EV_'+o.name].data;extras+=1
 crowns=[o for o in vl.objects if o.get('kind')=='canopy'];new=[o for o in crowns if o.get('r3_green')];assert len(new)==t['added'] and len(crowns)==t['total'];natural=sum(bool(o.get('display_template'))for o in crowns);assert natural==t['natural']
 for o in new:assert o['lower_clearance_m']>=2.-1e-5 and o.data==objects['EV_'+o.name].data and o['display_geometry_source']=='inferred'
 for layer in s.view_layers:
  keys=[o['stable_id']for o in layer.objects if o.type=='MESH'];assert len(set(keys))==len(keys)
  if layer==vl:orig=set(keys)
  else:assert orig==set(keys)
 return dict(tree=len(crowns),added=len(new),natural=natural,fallback=t['remaining'],lamps=l['lamps'],poles=l['poles'],changed=len(lamps),unresolved=l['unresolved'],mixed_selected=mixed,clear=beam,badbeam=bad,touch=sum(bool(v)for v in contact.values()),buildings=len(shells),nondefault=nondefault,physical_role_single=single,visual_islands=visual,contradict=missing,reassigned=assigned,new_glass=extras,ids=len(orig)),facets
assert mode=='check' and H(p)==s['parent_ledger']and s['support_plan']==H(X/'stemstudy12/fit13.json');assert Path(bpy.data.filepath)==d/'model.blend';rec=load(d/'verdict.json');assert rec['blend']==H(d/'model.blend') and rec['base']==H(X/'native11'/site/'model.blend');q=load(p);n,b=tally(q['arch'],q['lamp'],q['tree']);assert n==q['n'] and b==q['shells'];assert not (d/'verified.json').exists();(d/'verified.json').write_text(json.dumps(dict(site=site,changes=H(p),model=H(d/'model.blend'),shells=b,n=n,code=H(__file__),support=H(d/'verdict.json')),sort_keys=True));print('CHECKED SUPPORT',site,mode,n,flush=True)
