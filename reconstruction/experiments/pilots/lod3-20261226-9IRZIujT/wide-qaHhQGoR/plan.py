from pathlib import Path
import json, os, collections,hashlib,random
W=Path(__file__).resolve().parent;A=W.parent;L=Path(os.environ['L'])
previous={(p.parent.name,p.name) for p in (A/'jobs/v3').glob('*/*')if(p/'delivery.json').exists()}
assert len(previous)==9
groups={};excluded=[];sites={}
for inv in sorted((L/'batch').glob('*/inventory.json')):
    s=inv.parent.name
    read=lambda name:json.loads(inv.with_name(name+'.json').read_text())
    job=read('job');scene=read('scene')
    assert scene['binding']['modeling_only'] and all(f['role']=='modeling' for f in job['frames'])
    sites[s]=dict(inventory=hashlib.sha256(inv.read_bytes()).hexdigest(),job=hashlib.sha256(inv.with_name('job.json').read_bytes()).hexdigest(),n=len(job['frames']))
    rows=[]
    for k,x in read('inventory').items():
        key=s+'/'+k
        why='existing' if (s,k) in previous else (x['category'] if x['category']!='building' else '')
        if why:excluded.append([key,why]);continue
        assert s==x['site'] and k==x['target']
        rows.append(dict(key=key,area=x['area'],clipped=x['clipped'],status=x['status'],covered=x['covered']))
    # Start in all scenes; interleave varying degrees of coverage. No row is dropped.
    random.Random('lod3/'+s).shuffle(rows)
    rows.sort(key=lambda x: (x['clipped'],x['area']<50,-x['covered']))
    if rows:groups[s]=rows
out=[]
while any(groups.values()):
    for s in ['village_farm','plymouth','industrial','b_block','vineyard','plymouth','village_farm','plymouth']:
        if groups[s]:out.append(groups[s].pop(0))
assert len({r['key'] for r in out})==len(out)==171
with (W/'manifest.json').open('x')as f:json.dump(dict(rows=out,excluded=excluded,sites=sites),f,indent=1)
print(collections.Counter(r['key'].split('/')[0] for r in out),collections.Counter(r['status'] for r in out),len(excluded));print([r['key']for r in out[:13]])
