"""Read-only re-evaluation of the locked input roster and fresh assembly outputs. Never regenerate old receipts."""
from core import *
from collections import Counter
from pathlib import Path
import hashlib,json,subprocess
from rtmodel import FACETS,readmesh,stats_of_area
case={};issues=[];seen={};queue=load('private/decisions/ledger.json')['queue'];q=Counter(i['site']for i in queue)
for i in queue:
 req(all(sha(v['path'])==v['sha256']for v in i['photos']),'question image drift')
idx=load('checks/strict5/index.json');req(len(idx)==68 and sum(t['rc']!=0 for t in idx)==6,'test set');
for line in idx:req(sha(line['file'])==line['code'] and sha(Path('checks/strict5',line['log']))==line['sha'],'stale test')
for s in sites:
 left,right=[Path(t,s)for t in ['assembled_d5','replay_d5']];f=Path('locks/d5',s,'freeze.json');original=load(f);a=load(Path('cert5',s+'.json'));c=load(right/'replay.json');req(not a['errors'] and a['hold']and original['site']==s==a.get('site',s),'hold inputs');h=sha(f);subprocess.run(['sha256sum','--quiet','-c',str(f.parent/'upstream.sha')],check=True);req(c['lock']==h and c['input_verified'] and c['no_model_network'],'integrity');
 for name,expected in original['files'].items():
  if name not in seen:seen[name]=sha(Path(name))
  req(expected==seen[name],'drift '+name)
 def report(root):
  p=load(root/'inputs.json');req(p['empty_start']and p['lock']==h and p['site']==s,'not locked');u=load(root/'proof.json');z=load(root/'cold.json');rt=load(root/'rt_check.json');req(z['cold_errors']==0 and z['digest']==u['sha']['cold_scene'] and z['sha']==sha(root/'model.blend')==u['sha']['blend'] and z['active_terrain_unique'],'cold');req(rt['status']=='pass' and rt['all_indices_bitwise']and rt['all_positions_bitwise'] and rt['version']=='2.2.0' and not rt['merge_shapes'],'cold RT');
  data={str(k.relative_to(root)):sha(k)for k in (root/'rt').rglob('*')if k.is_file() and '__pycache__' not in k.parts};
  for v in ['display.json','split.json','trees.json','load_options.json','height.json','contact.json','wall_contacts.npz','welded/rt/scene.xml','welded/rt/faces.bin','welded/rt/materials.json','welded/rt/topology/Terrain.ply']:data[v]=sha(root/v)
  data['cold_display_geometry_face_labels']=z['digest'];return data
 l=report(left);b=report(right);diff=sorted(k for k in l.keys()|b.keys()if l.get(k)!=b.get(k));req(not diff and c['files']==len(b)==len(l) and not c['changes'] and c['blend_byte_equal']==(sha(left/'model.blend')==sha(right/'model.blend')),'mismatch')
 dig=lambda obj:hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest();p=load(Path('seat_v5',s,'patch.json'));candidate=load(Path('fixtures/out',s,'patch.json'));installed={v['id'] for v in load(left/'display.json')['extras'] if v['kind']in ('lamp','fence','pole','bench')};prior={z['id'] for z in candidate['extras']};reject={v['id']for v in p['reject']};overlap=installed & reject;req(len(installed)==len(p['extras']) and installed=={v['id']for v in p['extras']}and installed|reject==prior and not overlap,'unit join');
 def mixed(item):return len({z['k'] for z in item['evidence']['supports']})>1
 def quality(rows):
  poles=[z for z in rows if z['kind']in ('pole','lamp')];points=np.array([x['xy']for x in poles]);dist=[]
  for k,u in enumerate(points):
   for j in range(k):dist.append((float(np.linalg.norm(u-points[j])),poles[k]['id'],poles[j]['id']))
  return dict(mixed=sum(mixed(z)for z in poles),ambiguous=sum(not z['evidence']['direction_constrained'] for z in poles),closest=sorted(dist)[:3],n=len(poles))
 app={};assign=load(Path('arch5',s,'patch.json'));pre=load(Path('arch/out',s,'patch.json'));ref=Path('../integrated',s,'rt');md=load(ref/'manifest.json');bank=np.memmap(ref/'faces.bin',dtype=FACETS,mode='r');mapping={t['id']:t for t in md['objects']}
 for ident in {t['id']for t in assign['assignments'] if 'backing_vote'in t['evidence']}:
  obj=mapping[ident];v,f0=readmesh(ref/obj['mesh']);a0=stats_of_area(v,f0);role=bank[obj['face_start']:obj['face_start']+len(f0)]['role']==md['roles'].index('roof');ma=[]
  for source in (pre,assign):
   mats=np.full(len(f0),'',dtype='U24');cnt=np.zeros(len(f0),'i4')
   for x in source['assignments']:
    if x['id']==ident:mats[x['faces']]=x['material'];cnt[x['faces']]+=1
   req(np.all(cnt==1),'coverage');ma.append(mats)
  req(np.all(ma[0][~role]==ma[1][~role])and np.all(ma[1][role]=='roof_metal'),'roof leak');app[ident]=dict(area=float(a0[role].sum()),prior={str(k):float(a0[(ma[0]==k)&role].sum())for k in np.unique(ma[0][role])},revised=int(np.sum(ma[0]!=ma[1])))
 case[s]=dict(left=dig(l),right=dig(b),inputs=len(original['files']),lock=h,blend=sha(left/'model.blend'),outputs=len(l),change=diff,errors=a['errors'],decisions=q[s],candidates=len(prior),kept=len(installed),overlap_count=len(overlap),previous=quality(candidate['extras']),mounted=quality(p['extras']),roof=app,sha_qa=sha(Path('cert5',s+'.json')));issues.extend((s,k)for k in a['hold']);print(s,len(l),len(original['files']),case[s]['mounted']['mixed'],case[s]['mounted']['ambiguous'],app,flush=True)
print(len(seen),'unique locked files checked');dest=Path('audit/cross6.json');req(not dest.exists(),'do not overwrite');temp=dest.with_suffix('.tmp');save(temp,dict(code=sha(__file__),frozen=True,results=case,unique=len(seen),issues=issues));temp.replace(dest)
