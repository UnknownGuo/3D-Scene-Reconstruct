"""Read-only collection of the batch. Only derived HTML and display assets leave the lab."""
from pathlib import Path
import os,json,sys,datetime,collections,hashlib,subprocess
from PIL import Image
W=Path(__file__).resolve().parent;A=W.parent;B=A/'jobs'/W.name;R=W/'report'
R.mkdir(exist_ok=True)
def read(p):return json.loads(p.read_text())
def save(p,d):
    tmp=p.with_suffix('.new');tmp.write_text(json.dumps(d,ensure_ascii=False));tmp.replace(p)
def make_asset(p,o,size):
    if o.exists() and o.stat().st_mtime>=p.stat().st_mtime:return
    t=o.with_suffix('.part.webp')
    subprocess.run(['convert','-limit','thread','1',str(p),'-thumbnail',str(size)+'x'+str(size)+'>','-strip','-quality','90',str(t)],check=True)
    with Image.open(t) as im:im.verify()
    t.replace(o)
def item(row,assets=True):
    k=row['key'];q=B/k;site,bid=k.split('/');s=W/'states'/(site+'-'+bid+'.json')
    stage=read(s)['stage'] if s.is_file() else 'pending'
    d=dict(key=k,site=site,id=bid,status=row['status'],area=round(row['area'],1),clip=row['clipped'],stage=stage,done=False)
    if not (q/'delivery.json').is_file():return d
    m=read(q/'metrics.json');rec=read(q/'delivery.json');vis=read(q/'visible_score.json')
    parts=read(q/'assembly.json');ver=read(q/'verified.json')
    assert rec['modeling_only'] and not rec['formal'] and rec['target']==bid and rec['scene']==site
    assert all(v['toggle'] and v['external_layers_unchanged'] and v['additional_visible']==m['parts'] for v in ver.values())
    real=vis['score'];base=m['scores']['retained'];act=vis['active_only']
    def status(sc):
        if not m['kept']:return 'empty'
        if not sc['pixels']:return 'na'
        return 'up' if sc['after30']>sc['before30'] else 'down' if sc['after30']<sc['before30'] else 'same'
    groups=[];weak=0;no_vis=0
    for o in parts['objects']:
        ev=o['evidence'];prior=sum(t['basis']=='prior' for t in o['parts'])
        if o['active']:
            weak+=int(o['primary']['views']<2 or o['primary']['pixels']<100)
            no_vis+=int(o['review']['pixels']==0)
        groups.append([o['id'],o['kind'],ev['phase'],o['active'],len(o['parts'])-prior,prior,
                       o['primary']['views'],o['primary']['pixels'],ev.get('modules',ev.get('tubes_inferred',None))])
    rejects=collections.Counter(r['reason'] for r in parts['rejected'])
    images={}
    if assets:
        folder=R/site/bid;folder.mkdir(parents=True,exist_ok=True)
        for img,z in [('photo.jpg',1170),('before.png',1100),('aligned.png',1100),('visible_overlay.png',1170),('detail.png',910),('overview.png',910),('roof.png',1100),('walls.png',1260),('closeup.png',1650)]:
            if not (q/img).exists():continue
            name=Path(img).stem;dst=folder/(name+'.webp')
            make_asset(q/img,dst,z);images[name]=str(dst.relative_to(R))
        assert len(images)>=7
        make_asset(q/('overview.png'if m['kept']else 'roof.png'),folder/'thumb.webp',380)
    d.update(done=True,kept=m['kept'],n=m['parts'],kinds=m['kinds'],count=m['all_objects'],score=real,
             rating=status(real),base=base,oldrating=status(base),only=act,groups=groups,weak=weak,hidden=no_vis,
             reject=rejects,proposals=m['deferred'],views=rec['evidence_frames'],mode=m.get('unscored',False),
             images=images,review=len(vis['frames']))
    return d
def report(data):
    html=(W/'catalog.html').read_text().replace('___READINGS___',json.dumps(read(W/'reading.json'),ensure_ascii=False))
    return html.replace('___INTERACTION___',(W/'catalog.js').read_text()).replace('___BATCH___',W.name).replace('___TIME___',datetime.datetime.now().strftime('%m.%d %H:%M')).replace('___DATA___',json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c'))
if __name__=='__main__':
    data=[]
    for x in read(W/'manifest.json')['rows']:
        s=item(x);data.append(s)
    if '--final' in sys.argv:
        assert len(data)==171 and all(x['done']or x['stage'].endswith('_failed')for x in data)
    save(W/'summary.json',data)
    if (W/'catalog.html').exists():
        (R/'index.tmp').write_text(report(data));(R/'index.tmp').replace(R/'index.html')
    print(datetime.datetime.now().isoformat(),collections.Counter(x.get('rating',x['stage'])for x in data),flush=True)
