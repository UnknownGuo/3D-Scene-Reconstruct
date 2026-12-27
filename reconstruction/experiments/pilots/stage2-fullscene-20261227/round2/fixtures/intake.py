"""Join full-name registered modeling images. Never traverse image roots."""
from pathlib import Path
from PIL import Image
from core import req,sha,save,sites
from observations import geometry


def frame(site,c):
    req(c['role']=='modeling','non-modeling')
    req(site in sites and Path(c['name']).name==c['name'],'unregistered source')
    photos=[p/'images'/c['name'] for p in Path(c['path']).parents[1:3]]
    paths=[p.resolve(strict=True) for p in photos if p.is_file()]
    req(len(paths)==1 and paths[0].name==c['name'],'missing or aliased')
    photo=paths[0]
    with Image.open(photo) as im: req(tuple(c['shape'])==im.size[::-1],'shape mismatch')
    return dict(site=site,key=f"{site}_{c['sequence']:05d}.jpg",name=c['name'],role=c['role'],
                shape=list(c['shape']),photo=str(photo),sha256=sha(photo),sequence=c['sequence'])


def stage(folder,rows,name):
    import tarfile,io,json,hashlib
    req(rows and all(r['role']=='modeling' for r in rows) and len({r['key'] for r in rows})==len(rows),'invalid batch')
    def member(key,data):
        h=tarfile.TarInfo(key);h.size=len(data);tar.addfile(h,io.BytesIO(data))
    target=folder/(name+'.tar')
    items=[]
    with tarfile.open(target.with_suffix('.part'),'w') as tar:
        for row in rows:
            b=io.BytesIO()
            with Image.open(row['photo']) as im: im.convert('RGB').save(b,'JPEG',quality=94,subsampling=0)
            raw=b.getvalue();item=dict(row);del item['photo']
            item['input_sha']=hashlib.sha256(raw).hexdigest();items.append(item)
            member(row['key'],raw)
        member(name+'.json',json.dumps(items,ensure_ascii=True).encode())
    target.with_suffix('.part').replace(target)
    return target


def pack(cameras,folder,count):
    folder.mkdir(exist_ok=True)
    out=[]
    for n in range(count):
        batch=[frame(s,c) for s,cs in cameras.items() for c in cs[n::count]]
        p=stage(folder,batch,'part%02d'%n)
        receipt=dict(archive=p.name,sha256=sha(p),frames=len(batch),size=p.stat().st_size)
        save(p.with_suffix('.receipt'),receipt);out.append(receipt)
    save(folder/'pack.json',out)
    return out

if __name__=='__main__':
    pack({s:geometry(s) for s in sites},Path('inputs'),12)


def supplement(count):
    available=[n for n in range(count) if n%12>=4]
    extra=min(len(available),max(4,72-(count-len(available))))
    return [available[(2*n+1)*len(available)//(2*extra)] for n in range(extra)]


def enrich(cameras,folder):
    batch=[frame(s,cs[n]) for s,cs in cameras.items() for n in supplement(len(cs))]
    p=stage(folder,batch,'part12')
    receipt=dict(archive=p.name,sha256=sha(p),frames=len(batch),size=p.stat().st_size)
    save(p.with_suffix('.receipt'),receipt)
    return receipt
