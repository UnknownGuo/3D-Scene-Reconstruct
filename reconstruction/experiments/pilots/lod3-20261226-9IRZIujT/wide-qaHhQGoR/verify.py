"""Validate output identity, disjoint camera roles and source lineage. Each audit is reusable by delivery hash."""
import json,hashlib,sys,os,time,subprocess,datetime
from pathlib import Path
from collections import Counter
W=Path(__file__).resolve().parent;A=W.parent;B=A/'jobs'/W.name;L=Path(os.environ['L']);D=W/'checks';D.mkdir(exist_ok=True)
def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check(q,site,k,job,blend):
    get=lambda name:read(q/(name+'.json'))
    rec=get('delivery');s=get('source');m=get('metrics');t=get('visible_score')
    assert s['bid']==k==rec['target'] and s['site']==site==rec['scene']
    assert not rec['formal'] and rec['modeling_only'] and not t['formal'] and not m['independent_acceptance']
    assert s['blend']==blend==m['source_hash'] and s['job']==sites[site]['job']
    assert s['role']=='modeling' and s['binding']['modeling_only']
    assert all(sha(q/n)==h for n,h in rec['outputs'].items())
    for f in ('Building.blend','Context.blend','assembly.json','visible_score.json','metrics.json','photo.jpg','before.png','aligned.png','visible_overlay.png','detail.png','overview.png'):
        assert f in rec['outputs']
    pri={r['name'] for r in s['framebook'] if r['role']=='primary'}
    review={r['name'] for r in s['framebook'] if r['role']=='review'}
    assert not pri&review and len(pri|review)==len(s['framebook'])
    assert pri==set(s['receipts'])==set(get('fit_depth_sources'))
    assert review==set(get('review_sources'))
    assert (not review)==bool(m.get('unscored'))
    assert {r['i'] for r in t['frames']}=={r['i'] for r in s['framebook'] if r['role']=='review'}
    assert sum(r['pixels'] for r in t['frames'])==t['score']['pixels']
    assert sum(r['visible_pixels'] for r in t['frames'])==t['active_only']['pixels']
    assert (not t['score']['pixels']) or review
    assert m['scores']['retained']['pixels']==m['scores']['review']['pixels']
    refs=pri|review
    for stage in ('side_sources','rescan_inputs'):
        if (q/(stage+'.json')).is_file():
            more=set(get(stage));assert not more&review;refs|=more
    allowed={r['name']for r in job['frames']if r['role']=='modeling'}
    assert refs<=allowed and len(refs)==rec['evidence_frames']
    assert all(len(n)>0 and Path(n).name==n for n in refs)
    for f in ('roof','walls','rescan'):
        info=q/'vision'/f/'request.json'
        if not info.exists():continue
        u=read(info)
        assert u['model']=='gpt-6-luna'
        assert all(n in ('roof.png','walls.png','closeup.png')and rec['outputs'][n]==h for n,h in u['images'])
        receipt=hashlib.sha256(json.dumps(u,sort_keys=True).encode()).hexdigest()
        assert read(info.with_name(receipt+'.json'))['key']==receipt
    if not (q/'mode.json').exists():assert(q/'vision/roof/request.json').is_file()
    obs=get('assembly')['objects'];kept=[o for o in obs if o['active']]
    assert m['all_objects']==len({o['id']for o in obs})==len(obs)
    assert m['kept']==len(kept) and m['parts']==sum(len(o['parts'])for o in kept)
    assert Counter(o['kind'] for o in kept)==m['kinds']
    for o in obs:
        assert all(p['source']=='inferred' and p['basis'] in ('image_fit','prior') and min(p['size'])>0 for p in o['parts'])
        for a,b in o['contacts']:
            assert b[2]-a[2]>=-.012001 and max(abs(b[i]-a[i])for i in (0,1))<.0001
        if o['kind']=='pv_array':assert sum(p['name']=='module_rim'for p in o['parts'])==o['evidence']['modules']
    verified=get('verified')
    for name in ('Context.blend','Building.blend'):
        z=verified[name]
        assert rec['outputs'][name]==z['sha'] and z['toggle'] and z['external_layers_unchanged']
        assert z['additional_visible']==m['parts'] and z['verified_objects']==sum(len(o['parts']) for o in obs)
    return sha(q/'delivery.json')
manifest=read(W/'manifest.json');sites=manifest['sites'];keys=[r['key'] for r in manifest['rows']]
def run():
    for label in ('frozen','manifest','fallback'):
        subprocess.run(['sha256sum','--quiet','-c',str(W/(label+'.sha256'))],cwd=A,check=True)
    inventory=set();jobs={};blends={}
    for s,x in sites.items():
        root=L/'batch'/s
        assert sha(root/'inventory.json')==x['inventory'] and sha(root/'job.json')==x['job']
        jobs[s]=read(root/'job.json');blends[s]=sha(root/'model.blend')
        assert all(r['role']=='modeling' for r in jobs[s]['frames'])
        inventory.update(s+'/'+k for k,t in read(root/'inventory.json').items()if t['category']=='building')
    previous={q.parent.parent.name+'/'+q.parent.name for q in (A/'jobs/v3').glob('*/*/delivery.json')}
    assert set(keys)==inventory-previous and len(keys)==len(set(keys))==171 and len(previous)==9
    batch=[];digests={};results=[]
    def flush():
        if not batch:return
        label=datetime.datetime.now().strftime('%H%M%S%f')
        log=D/(label+'.log')
        with log.open('w') as fd:
            subprocess.run([os.environ['BL'],'--background','--factory-startup','--disable-autoexec','-t','2','--python-exit-code','7','--python',A/'tests/blender_dimensions.py','--',*batch],stdout=fd,stderr=subprocess.STDOUT,check=True)
        lines=log.read_text().splitlines()
        assert 'OK '+str(2*len(batch)) in lines and len([a for a in lines if a.startswith('MEASURED ')])==2*len(batch)
        for p in batch:
            record={'hash':digests[p],'key':str(p.relative_to(B)),'readback':log.name}
            tmp=D/(digests[p]+'.new');tmp.write_text(json.dumps(record));tmp.replace(D/(digests[p]+'.json'))
        print(datetime.datetime.now().isoformat(),len(batch),'checked',len(results),'cumulative',flush=True);batch.clear()
    for root in (B,B/'offline'):
        for k in keys:
            p=root/k
            if not (p/'delivery.json').is_file():continue
            f=sha(p/'delivery.json');doc=D/(f+'.json')
            if not doc.is_file() or '--fresh' in sys.argv:
                site,bid=k.split('/')
                digests[p]=check(p,site,bid,jobs[site],blends[site]);batch.append(p)
            else:assert read(doc)['key']==str(p.relative_to(B))
            results.append((str(p.relative_to(B)),f))
            if len(batch)>=8:flush()
    flush()
    if '--final' in sys.argv:assert all((B/k/'delivery.json').is_file() or (B/'offline'/k/'delivery.json').is_file() for k in keys)
    (W/'verified-batch.json').write_text(json.dumps(dict(results),indent=1))
    print(datetime.datetime.now().isoformat(),len(results),'verified, including comparisons',flush=True)
if __name__=='__main__':run()
