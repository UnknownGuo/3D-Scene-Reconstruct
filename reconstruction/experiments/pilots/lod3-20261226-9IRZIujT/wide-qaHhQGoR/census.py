"""Account for every building, construction and report asset, including null comparisons."""
from collect import read, W, R, B, item
from collections import Counter
from statistics import median
import json,sys,hashlib
data=read(W/'summary.json')
keys=[r['key']for r in read(W/'manifest.json')['rows']]
assert [x['key']for x in data]==keys and len(set(keys))==171
allvalid=[x for x in data if x['done']]
alt=[str(t.parent.relative_to(B/'offline')) for t in sorted((B/'offline').glob('*/*/delivery.json'))]
readings=read(W/'reading.json')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def stats(ds):
    adds=[x for x in ds if x['kept']]
    scored=[x for x in adds if x['score']['pixels']]
    def diff(t):
        s=t['score']
        return (s['after30']-s['before30'])*100
    bins=Counter(x['rating'] for x in ds)
    ks=sum((Counter(x['kinds'])for x in ds),Counter())
    fit=sum(g[4]for x in ds for g in x['groups'] if g[3])
    prior=sum(g[5]for x in ds for g in x['groups'] if g[3])
    assert sum(ks.values())==sum(x['kept'] for x in adds)
    assert fit+prior==sum(x['n']for x in adds)
    blank=[x for x in ds if not x['kept']]
    return dict(n=len(ds),added=len(adds),scored=len(scored),bins=bins,kinds=ks,groups=sum(ks.values()),parts=fit+prior,fit=fit,prior=prior,
     old=Counter(x['oldrating']for x in ds),changed=sum(x['oldrating']!=x['rating']for x in ds),
     median_pp=round(median(map(diff,scored)),3)if scored else None,
     small=sum(t['score']['pixels']<100 or t['score']['views']<2 for t in scored),
     hidden=sum(t['count']-t['kept']for t in ds),blank_reason=Counter('all_hidden' if t['count'] else 'rejected' if t['proposals']else 'none' for t in blank))
z=stats(allvalid)
print(z)
for site in sorted(set(x['site']for x in data)):
    a=stats([x for x in allvalid if x['site']==site]);print(site,a['n'],a['bins'],a['groups'],a['parts'])
z['thermal']=Counter(readings.get(t['key'],['','','','','unseen'])[4] for t in allvalid if t['kinds'].get('solar_thermal'))
z['no_depth']=[t['key']for t in allvalid if t['rating']=='na']
z['no_review']=[t['key']for t in allvalid if t['mode']]
z['pv']={t['key']:sum(g[8] for g in t['groups'] if g[1]=='pv_array' and g[3]) for t in allvalid if t['kinds'].get('pv_array')}
print(z['thermal'],z['no_depth'],z['no_review'],z['pv'])
if '--final' not in sys.argv:sys.exit()
assert len(allvalid)==171 and not z['thermal']['unseen']
assert set(alt)=={'plymouth/B093','plymouth/B111','village_farm/B033','village_farm/B069'}
assert all(not read(B/'offline'/k/'metrics.json')['kept']for k in alt)
assert set(readings)<=set(keys)
v=read(W/'verified-batch.json')
assert set(v)==set(keys)|{'offline/'+i for i in alt}
assert all(digest(B/k/'delivery.json')==h for k,h in v.items())
assert all(read(B/k/'vision'/'roof'/'request.json')['model']=='gpt-6-luna' and not (B/k/'mode.json').exists()for k in keys)
expected=set()
for row,x in zip(read(W/'manifest.json')['rows'],data):
    y=item(row,False)
    assert all(x[k]==value for k,value in y.items() if k!='images')
    key=x['key'];imgs=x['images']
    assert all(i.startswith(key+'/') for i in imgs.values())
    assert all(s in imgs for s in ('photo','detail','aligned','before','overview','roof'))
    if key in readings:assert all(s in imgs for s in readings[key][2:4])
    expected.update(imgs.values());expected.add(key+'/thumb.webp')
assert expected=={str(p.relative_to(R))for p in R.rglob('*.webp')}
html=(R/'index.html').read_text()
assert json.JSONDecoder().raw_decode(html.split('const D=')[1])[0]==data
assert json.JSONDecoder().raw_decode(html.split('const readings=')[1])[0]==readings
z['readbacks']=len(v)*2
z['images']=len(expected)
z['html_sha256']=digest(R/'index.html')
z['manifest_sha256']=digest(W/'manifest.json')
z['site']={s:stats([x for x in data if x['site']==s])for s in sorted(set(x['site']for x in data))}
(W/'totals.json').write_text(json.dumps(z,indent=2,ensure_ascii=False))
print('verified',len(allvalid),'primary cases',len(alt),'companion cases',z['images'],'images')
