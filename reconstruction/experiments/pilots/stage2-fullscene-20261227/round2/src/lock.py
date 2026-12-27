"""Lock full input roster per site (including failed/pending evidence) and compare two fresh exports."""
from core import *
import sys,subprocess,shlex
from radio import read_patch
from aqua import bind
from isolated_ground import run as ground
R=Path(__file__).resolve().parents[1];F=R.parent

def manifest(files):
 data={}
 for p in sorted(set(files)):
  req(p.is_file(),str(p));data[str(p.resolve())]=sha(p)
 return data

def inputset(key,t,patches,source):
 files=[t/'Terrain.npz',t/'audit.json',F/'candidate_v2'/key/'model.blend',t/'review.npz',F/'terrain/out_v2'/key/'review.npz',F/'integrated'/key/'model.blend',F/'integrated'/key/'rt/manifest.json',F/'integrated'/key/'rt/faces.bin',R/'private/decisions/ledger.json',R/'audit/itu.json',R/'water/out'/key/'audit.json',R/'audit/floor'/key/'wall_contacts.npz',R/'src/libupper.so',R/'checks/cgal',P/'objects/clip.so',P/'buildings/spatial.so',P/'objects/runs/final4h/qa'/(key+'_cars.json'),P/'objects/runs/final4h/qa'/(key+'_trees.json'),P/'revision2/terrain/sample'/(key+'.npz'),P/'revision2/terrain/qa'/(key+'.json'),P/'inputs/sites.json',P/'env.sh',F/'buildings/materials_v2'/key/'receipt.json',F/'terrain/paired_v2'/key/'physics.json',F/'blender/model_contract.py',F/'terrain/fork_ground.py',F/'terrain/probes.py',F/'buildings/probe_metal.py',F/'assets/crown_proxy.py',*patches]
 for d in [R/'trees/ready',R/'library/v1',R/'private/decisions/cache',R/'arch/out'/key/'buildings',F/'candidate_v2'/key/'rt',source/'rt',F/'integrated'/key/'rt/meshes']:
  files.extend(p for p in d.rglob('*')if p.is_file()and '__pycache__'not in p.parts)
 for d in [P/'src',R/'src',R/'checks']:
  files.extend(p for p in d.glob('*') if p.is_file() and p.suffix in ('.py','.sh','.cpp'))
 for x in read_patch(key,patches)[1]:
  for k in ['mesh','rt_mesh']:
   if x.get(k):files.append(Path(x[k]))
 return manifest(files)

def freeze(lock,key,terrain,raw):
 req(key in sites and not lock.exists()and lock.is_relative_to(R),'lock not fresh');source=P/'revision2/takeover_r5/release/extracted'/key/'stage2';lock.mkdir(parents=True);temp=lock/'reference';ground(source,terrain,temp);bind(temp/'rt',lock/'water');patches=[*raw,lock/'water/patch.json'];consensus=read_patch(key,patches);req(not any('ENGINEERING CONTROL ONLY' in str(q) for q in consensus[0]),'testing materials cannot enter a lock');files=inputset(key,terrain,patches,source);record=dict(site=key,terrain=str(terrain),source=str(source),patches=list(map(str,patches)),files=files,geometry_scope='frozen proposals and Terrain.npz, committed CC0 crowns, existing source geometry and decision receipts',assignments=len(consensus[0]),extras=len(consensus[1]));save(lock/'freeze.json',record);print(key,'pinned files',len(files),'selections',record['assignments'],'extras',record['extras'],sha(lock/'freeze.json'),flush=True)

def prepare(lock,folder):
 key=folder.name;record=load(lock/'freeze.json');t=Path(record['terrain']);patches=list(map(Path,record['patches']));source=Path(record['source']);req(key==record['site'] and not folder.exists()and folder.is_relative_to(R) and not folder.is_relative_to(lock),'unsafe or nonempty target');req(record['files']==inputset(key,t,patches,source),'unfrozen input');folder.mkdir(parents=True);save(folder/'inputs.json',dict(lock=sha(lock/'freeze.json'),terrain=str(t),site=key,empty_start=True));ground(source,t,folder/'carrier')
 from radio import build
 build(folder/'carrier/rt',folder/'rt',patches)
 # An independent welded control, retaining the same fixtures and terrain. No alteration of the split package.
 merged=[]
 for x in patches:
  data=load(x);data['assignments']=[]
  if data.get('extras'):merged.extend(read_patch(key,[x])[1])
 refs=folder/'welded-input.json';save(refs,dict(site=key,extras=merged));build(folder/'carrier/rt',folder/'welded/rt',[refs]);req(record['files']==inputset(key,t,patches,source),'input drift in export')
 from uppergrid import levels
 levels(key,t/'Terrain.npz',folder)

def compare(left,right):
 req(left!=right and left.name==right.name,'independent paths required');cert=[]
 for d in (left,right):
  q=load(d/'inputs.json');req(q['empty_start'] and q['lock']==load(left/'inputs.json')['lock'],'replay identity')
  p=load(d/'proof.json');req(not p['trial']and p['sha']['blend']==sha(d/'model.blend') and p['sha']['radio']==sha(d/'rt/manifest.json'),'not cold validated')
  data={str(f.relative_to(d)):sha(f)for f in (d/'rt').rglob('*') if f.is_file()and '__pycache__' not in f.parts}
  for file in ['display.json','split.json','trees.json','load_options.json','height.json','contact.json','wall_contacts.npz','welded/rt/scene.xml','welded/rt/faces.bin','welded/rt/materials.json','welded/rt/topology/Terrain.ply']:
   data[file]=sha(d/file)
  data['cold_display_geometry_face_labels']=p['sha']['cold_scene'];cert.append(data)
 l,r=cert;changes=[k for k in sorted(set(l)|set(r))if l.get(k)!=r.get(k)];info=dict(input_verified=True,lock=q['lock'],left=str(left),right=str(right),files=len(l),changes=changes,cold_geometry_left=l['cold_display_geometry_face_labels'],cold_geometry_right=r['cold_display_geometry_face_labels'],no_model_network=True,blend_byte_equal=sha(left/'model.blend')==sha(right/'model.blend'),scope='two fresh scene exports from locked proposals; not a rerun of the photo estimator, not unseen transfer')
 save(right/'replay.json',info);print('REPRO',left.name,len(l),'changed',len(changes),changes[:10],flush=True);req(not changes,'reproducibility failed')
if __name__=='__main__':
 m=sys.argv[1];args=[Path(s).resolve()for s in sys.argv[2:]]
 if m=='freeze':freeze(args[0],sys.argv[3],args[2],args[3:])
 elif m=='prepare':prepare(*args)
 elif m=='compare':compare(*args)
 else:raise RuntimeError('unknown command')
