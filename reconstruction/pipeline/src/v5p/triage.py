"""Filter centre, scale and cross-frame support. Keep every diagnostic even on rejection."""
from basis import *
from PIL import ImageDraw
def matches(row):
    options=[]
    for b in row['boxes']:
        ll=b['label'].split()
        if not set(ll).intersection({'car','van','bus','truck','passenger'}):continue
        if set(ll).intersection({'roof','building','dumpster','shipping','tricycle'}):continue
        lo,hi=np.array(b['b']).reshape(2,2)
        diff=(lo+hi)*.5-168
        # central 1.28m, object must also contain the actual projected centre
        ok=np.all(lo<167)&np.all(hi>169)&(np.linalg.norm(diff)<48)
        span=hi-lo
        if not ok or span.min()<36 or span.max()<66 or span.max()>306:continue
        options.append(dict(**b,offset=diff/37.333))
    if options:return max(options,key=lambda b:b['score'])
def score(s):
    root=target(s);rd=load(root/'near.json')['data']
    meta={q['file']:q for q in load(root/'clip.json')['data']};sets=defaultdict(list)
    for row in rd:
        prob=meta[row['file']]
        assert row['frame']==prob['frame']
        logits=np.asarray(prob['score'])
        b=matches(row)
        sets[row['id']].append(dict(file=row['file'],name=row['frame'],source=row['source'],car=b,top=int(np.argmax(logits)),gap=float(logits[:4].max()-logits[4:].max()),rank=row['rank']))
    out={}
    for key,items in sorted(sets.items()):
        hits=[r for r in items if r['car'] and r['car']['score']>=.32]
        val=np.array([r['gap'] for r in items])
        out[key]=dict(n=len(items),pos=len(hits),extra=sum(not r['source'] for r in hits),votes=int((val>0).sum()),median=float(np.median(val)),maxdet=max([r['car']['score'] for r in hits] or [0]),top=Counter(r['top'] for r in items),frames=hits,all=items)
    return out

def mosaic(root,items,ncol=6,w=154):
    k=len(items);full=Image.new('RGB',(ncol*w,((k+ncol-1)//ncol)*w),'#152334');d=ImageDraw.Draw(full)
    for i,(key,it,r) in enumerate(items):
        off=(i%ncol*w,i//ncol*w)
        img=Image.open(root/'cars'/r['file']).resize((w,w))
        full.paste(img,off)
        if r['car']:
            xy=np.array(r['car']['b']).reshape(2,2)/336*w+off
            d.rectangle(tuple(xy.ravel()),outline='#77ffbb')
        x,y=off;d.text((x+3,y+3),f"{key} {it['pos']} {it['median']:.1f}",fill='white',stroke_width=1,stroke_fill='black')
    return full
def run(s):
    root=target(s);out=score(s);save(root/'triage.json',out)
    priors={q['id']:q for q in load(root/'vehicles.pose.json')}
    clearance={q['id']:q for q in load(root/'clearance.json')}
    group=[]
    for key,v in out.items():
        old=priors.get(key)
        if old:
            if v['pos']>=4 and old['status']!='candidate' and v['median']>.5 and old['views']>=4:continue
            q=clearance[key]
            flag='C' if old['status']=='candidate' else 'V'
            print(key,flag,old['views'],len(q['positive']),len(q['open']),old['raised'],v['pos'],v['extra'],round(v['median'],1),round(v['maxdet'],2))
        elif v['pos']<2:continue
        r=max(v['all'],key=lambda q:q['car']['score'] if q['car'] else -q['rank'])
        group.append((key,v,r))
    if group:mosaic(root,group).save(root/'inspect.webp',quality=92)
    print(s,len(group),'extras',[key for key in out if key[0]=='E' and out[key]['pos']>=2])
if __name__=='__main__':
    for s in get_sites():run(s)
