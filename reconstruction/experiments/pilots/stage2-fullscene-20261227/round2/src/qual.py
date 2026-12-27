"""No fuzzy model resolution, no coordinates. Only locally registered development crops."""
import collections,sys,subprocess,json,os,hashlib
from pathlib import Path
from core import P,sites,req,save,load,sha
from observations import geometry
from crop_roofs import ModelingImages
from PIL import Image
import numpy as np
home=Path('private/decisions');cache=home/'cache';home.mkdir(exist_ok=True,parents=True);cache.mkdir(exist_ok=True)
model='gpt6.2sol';provider='openai-codex';cmd=[os.environ.get('PI_NODE','node'),os.environ['PI_EXACT']]
opts=['--no-tools','--no-mcp','--no-extensions','--no-skills','--no-prompt-templates','--no-context-files','--no-session']
def cli(args,timeout=35):return subprocess.run(cmd+([] if args[0]=="auth" else opts)+args,text=True,capture_output=True,timeout=timeout)
register=home/'availability.json'
if '--online' in sys.argv:
 res=cli(['--list-models',model]);check=cli(['auth','check','--provider',provider,'--model',model,'--no-refresh','--json'])
 matches=[s.split()for s in res.stdout.splitlines() if s.split()[:2]==[provider,model]]
 status=json.loads(check.stdout) if check.stdout.lstrip().startswith('{')else {'status':'unknown'}
 save(register,dict(exact_image_model=any(m[-1]=='yes'for m in matches),provider=provider,status=status.get('status'),reason=status.get('reason'),requested=model,cli_version=cli(['--version']).stdout.strip()))
ready=load(register); queue=[];counts={s:dict(triggers=0,api_calls=0,hits=0,not_ready=0) for s in sites}
def ask(site,obj,reason,paths,choices):
 stats=counts[site];stats['triggers']+=1
 photos=[dict(path=str(p),sha256=sha(p))for p in paths];req(2<=len(photos)<=4,'qualitative crop count')
 prompt='只判定各图中心同一目标的可见主类别。若有遮挡、多个解释或证据不足，选 unknown。仅返回一个下列英文枚举值，不要几何或坐标：'+' / '.join(choices)
 row=dict(site=site,id=obj,model=model,provider=provider,reason=reason,photos=photos,choices=choices,prompt=prompt)
 key=hashlib.sha256(json.dumps(row,ensure_ascii=False,sort_keys=True).encode()).hexdigest();p=cache/(key+'.json');row.update(key=key);queue.append(row)
 if p.exists():stats['hits']+=1
 elif not ready['exact_image_model'] or ready['status']!='ready':
  row['state']='pending_exact_model';stats['not_ready']+=1;return
 elif '--online' in sys.argv:
  stats['api_calls']+=1
  result=cli(['--model',provider+'/'+model,'-p',*['@'+str(q.resolve())for q in paths],prompt],150)
  req(result.returncode==0 and result.stdout.strip() in choices,'untrusted single choice or model failure')
  save(p,dict(request=row,raw=result.stdout,key=key))
 else:raise RuntimeError('locked offline cache miss '+key)
 receipt=load(p);ans=receipt['raw'].strip();req(receipt['request']==row and ans in choices and receipt['key']==key,'stale response');row.update(state='decision',answer=ans,receipt_sha256=sha(p))
for s,rows in load('../buildings/observations.json').items():
 views={v['id']:v for v in load('../buildings/crops/'+s+'/review.json')['rows']}
 for tag,obs in rows.items():
  if obs['disposition']!='visual_only' or obs.get('category')=='photovoltaic_occlusion':continue
  sources=views[tag]['views'];photos=[]
  for i in obs['views']:
   im=sources[i-1];path=Path('../buildings')/im['crop'];req(im['role']=='modeling' and im['crop_sha256']==sha(path),'invalid view');photos.append(path)
  ask(s,tag,'material',photos,['roof_metal','tile','glass','concrete','polymer','unknown'])
for s in sites:
 patches=load(Path('water/out')/s/'audit.json')['patches']
 if not patches:continue
 cams=geometry(s);images=ModelingImages()
 for p in patches:
  photos=[]
  for fr in p['frames'][:3]:
   c=cams[fr['sequence']];path,img,hash1=images.get(c);req(hash1==fr['sha256'],'image drift'); q=c['K']@c['R']@(np.r_[p['xy'],p['water_z']]-c['C']); u,v=np.rint(q[:2]/q[2]).astype(int)
   f=home/(s+'_'+p['id']+'_'+str(fr['sequence'])+'.png');Image.fromarray(img).crop((u-180,v-155,u+180,v+155)).save(f);photos.append(f)
  ask(s,p['id'],'surface',photos,['reflection','floating_vegetation','shoal','open_water','solid','unknown'])
ledger=dict(required_model=model,provider=provider,availability=ready,sites=counts,queue=queue)
if '--online' in sys.argv:save(home/'ledger.json',ledger)
else:req(load(home/'ledger.json')['queue']==queue,'cache replay differs')
print(ready,collections.Counter(q['state'] for q in queue),flush=True)
