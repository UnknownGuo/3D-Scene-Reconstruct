"""Immutable V3 inputs and per-view primary observations for local V4 refinement."""
from survey import setup, views, registered, require_manifest
from foundation import *
from collections import Counter,defaultdict
import datetime, re, cv2, sys
SOURCE=Path(__file__).resolve().parents[1]
A=SOURCE.parent
D=Path(os.environ.get('V4_WORK',SOURCE)).resolve()
if D!=SOURCE:need(D.parent==SOURCE/'work','invalid isolated directory')
DATA=D/'cases'
R=D/'inventory'
def now():
    return datetime.datetime.now().isoformat(timespec='seconds')
def commit(f,d):
    tmp=f.with_name(f.name+str(os.getpid())+'.tmp')
    f.parent.mkdir(parents=True,exist_ok=True)
    save(tmp,d);tmp.replace(f)
def check_key(key):
    need(re.fullmatch(r'[A-Za-z0-9_]+/B[0-9]+',key),'expected SITE/Bnnn')
    return key.split('/')
def readlist():
    return load(R/'cohort.json')['rows']
def freeze():
    prior={s.split()[1]:s.split()[0] for s in (A/'freeze/output.sha256').read_text().splitlines() if s.endswith('/delivery.json')}
    wide=Path(os.environ['W'])
    verified=load(wide/'verified-batch.json')
    records={}
    for path,h in prior.items():
        k='/'.join(Path(path).parts[-3:-1]);records[k]=('v3',h)
    for entry in load(wide/'manifest.json')['rows']:
        k=entry['key'];need(k not in records,'overlap')
        records[k]=(wide.name,verified[k])
    need(len(prior)==9 and len(records)==180,'expected original delivery denominators')
    sites={};rows={}
    for loc in sorted((ROOT/'batch').glob('*/inventory.json')):
        site=loc.parent.name;os.chdir(loc.parent)
        job=load('job.json');binding=load('scene.json')
        require_manifest(site,job,load('binding.json'),binding)
        sites[site]=dict(inventory=digest(loc),blend=digest('model.blend'),mesh=digest('readback.npz'),job=digest('job.json'))
        for bid,rec in load(loc).items():
            if rec['category']!='building':continue
            key=site+'/'+bid;check_key(key)
            tag,h=records[key]
            rows[key]=dict(key=key,tag=tag,delivery=h,status=rec['status'],clipped=rec['clipped'],area=rec['area'])
    need(rows.keys()==records.keys(),'coverage')
    need(not (R/'cohort.json').exists(),'immutable cohort')
    commit(R/'cohort.json',dict(sites=sites,rows=rows,created=now(),formal=False,modeling_only=True))
    print(now(),'locked',len(rows),Counter(k.split('/')[0] for k in rows))
def host(site):
    os.chdir(ROOT/'batch'/site)
    j=load('job.json');s=load('scene.json')
    require_manifest(site,j,load('binding.json'),s)
    hs=load(R/'cohort.json')['sites'][site]
    for k,name in [('inventory','inventory.json'),('blend','model.blend'),('mesh','readback.npz'),('job','job.json')]:
        need(digest(name)==hs[k],k+' drift')
    return registered.Cameras()
def source_inputs(key,rec,cam):
    scene,bid=check_key(key)
    fresh=rec.get('primary_survey',False)
    q=D/'survey'/key if fresh else A/'jobs'/rec['tag']/key;dest=DATA/key
    header=q/('survey_receipt.json' if fresh else 'delivery.json')
    need(digest(header)==rec['delivery'],'source delivery')
    ps=load(header)
    need(ps['modeling_only'] and not ps['formal'] and ps['target']==bid and ps['scene']==scene,'unexpected source')
    dest.mkdir(exist_ok=True,parents=True)
    # Deliberately exclude the V3 review images, decisions and review scores.
    names=['source.json','roof.png','relief.png','surface.npz','roof.json','fit3.json','peaks.json','bands.json','side_sources.json','second.json','facades.json']
    names+=[n for n in ps['outputs'] if n in ('unmatched.json','walls.json','walls.png','rescan_inputs.json','findings.json','closeup.png') or re.fullmatch(r'side[0-9]+\.(png|npz)',n)]
    seals={}
    for n in names:
        expect=ps['outputs'][n]
        if not (dest/n).exists() or digest(dest/n)!=expect:
            need(digest(q/n)==expect,'corrupt: '+key+'/'+n)
            tmp=dest/(n+'.new');shutil.copyfile(q/n,tmp);tmp.replace(dest/n)
        need(digest(dest/n)==expect,'failed to stage')
        seals[n]=expect
    s=load(dest/'source.json');hs=load(R/'cohort.json')['sites'][scene]
    need(s['role']=='modeling' and s['binding']['modeling_only'] and s['site']==scene and s['bid']==bid,'identity')
    need(all(s[h]==hs[h] for h in ['blend','job','mesh']),'wrong source geometry')
    names={f['name'] for f in s['framebook']}
    need(len(names)==len(s['framebook']),'overlapping roles')
    for f in s['framebook']:
        need(f['role']==views.get_role(f['name']) and cam.index[f['name']]==f['i'],'camera role')
    refs={f['name'] for f in s['framebook'] if f['role']=='primary'}
    need(refs==set(s['receipts']) and refs,'invalid primary receipts')
    for n in ['side_sources.json','rescan_inputs.json']:
        if n not in seals:continue
        for name,c in load(dest/n).items():
            need(name in cam.index and views.get_role(name)=='primary','non-primary fitting evidence')
            if 'image' in c:need(cam.hash[name]==c['image'],'source image drift')
            if 'depth' in c:need(cam.j['files'][cam.j['frames'][cam.index[name]]['depth']]==c['depth'],'source depth drift')
    commit(dest/'input_lock.json',dict(key=key,original=rec['delivery'],files=seals))
    return s
def make_crops(site,items):
    cam=host(site)
    table=defaultdict(list)
    allrows={};logs={}
    for k,row in items.items():
        meta=source_inputs(k,row,cam)
        for r in meta['framebook']:
            if r['role']=='primary':table[r['name']].append((k,r,meta['receipts'][r['name']]))
        allrows[k]=meta;logs[k]=[]
    print(now(),site,'staged',len(items),'primary cameras',len(table),flush=True)
    for j,(n,lst) in enumerate(sorted(table.items(),key=lambda x:cam.index[x[0]])):
        need(views.get_role(n)=='primary','review barred')
        image=cam.image(n);depth=cam.depth(n);C=cam.cams[n]
        for k,r,receipt in lst:
            need(receipt==cam.receipts[n],'source hash changed')
            x,y,b,t=r['crop'];H,W=C['shape']
            need(0<=x<b<=W and 0<=y<t<=H,'crop')
            dest=DATA/k/'primary';dest.mkdir(exist_ok=True)
            p=dest/('%05d.npz'%r['i'])
            K=C['K'].copy();K[:2,2]-=[x,y]
            with p.with_suffix('.new').open('wb') as f:
                np.savez(f,rgb=image[y:t,x:b],z=depth[y:t,x:b],C=C['C'],t=C['t'],K=K,R=C['R'],shape=[t-y,b-x])
            p.with_suffix('.new').replace(p)
            logs[k].append(dict(i=r['i'],name=n,source=receipt,dir=r['dir'],crop=r['crop'],sha=digest(p),file=p.name))
        if (j+1)%50==0:print(now(),site,j+1,'/',len(table),flush=True)
    for k in items:
        need(len(logs[k])==len(allrows[k]['receipts']),'missing camera')
        need(len(set(v['file'] for v in logs[k]))==len(logs[k]),'duplicate frame')
        commit(DATA/k/'primary.json',dict(key=k,rows=sorted(logs[k],key=lambda v:v['i']),source=digest(DATA/k/'input_lock.json')))
    print(now(),site,'ready',len(items),flush=True)
def primary(q,check=True):
    book=load(q/'primary.json')
    need(book['key']==str(q.relative_to(DATA)) and book['source']==digest(q/'input_lock.json'),'crop lineage')
    if check:
        for n,h in load(q/'input_lock.json')['files'].items():need(digest(q/n)==h,n)
    byname=load(q/'source.json')
    for row in book['rows']:
        p=q/'primary'/row['file']
        need(row['name'] in byname['receipts'] and row['source']==byname['receipts'][row['name']] and views.get_role(row['name'])=='primary','forbidden')
        if check:need(digest(p)==row['sha'],'crop drift')
        with np.load(p) as f:yield row,dict(f)
if __name__=='__main__':
    if sys.argv[1]=='lock':freeze()
    if sys.argv[1]=='crops':
        sites=sys.argv[2:] or sorted({k.split('/')[0]for k in readlist()})
        for site in sites:
            rows={k:v for k,v in readlist().items() if check_key(k)[0]==site}
            need(rows,'empty site')
            make_crops(site,rows)
            registered.Cameras.image.cache_clear();registered.Cameras.depth.cache_clear()
