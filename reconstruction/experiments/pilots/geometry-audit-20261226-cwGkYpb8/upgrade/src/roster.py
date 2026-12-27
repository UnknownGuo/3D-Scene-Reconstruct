"""Select a track-balanced development-independent tile by metadata only.
No label file, second flight or evaluation image contributes to the three-dimensional model.
"""
from flight_index import *
from collections import Counter
import itertools
P=Path(os.environ['UPSTREAM']);base=W/'incoming/zenodo-7360996'
def catalog():
    # Deterministic byte range as an availability frame: the same JPEG roster
    # whether the remaining pieces have arrived or not. Central record and
    # per-file checksums must agree. Recheck selected bytes against the final archive.
    b=8388608;S=1767782983;lim=b*120
    tail=(files/('%012d.bin'%((S//b)*b))).read_bytes()
    off=S-len(tail)
    z=zipfile.ZipFile(io.BytesIO(tail))
    src=base/'first120';src.mkdir(exist_ok=True)
    inventory=[];lib=[]
    def span(a,n):
        data=bytearray()
        while n>0:
            start=a//b*b
            m=min(n,b-(a-start))
            with open(files/('%012d.bin'%start),'rb')as fi:fi.seek(a-start);data.extend(fi.read(m))
            a+=m;n-=m
        return bytes(data)
    for i in z.infolist():
        if not re.fullmatch('Flug_100/RGB/DJI_[0-9]+.jpg',i.filename,re.I):continue
        lib.append(i.filename)
        pos=i.header_offset+off
        if pos>=lim:continue
        sig=struct.unpack('<4s5H3I2H',span(pos,30));size=30+sum(sig[-2:])
        if pos+size+i.compress_size>lim:continue
        assert sig[0]==b'PK\x03\x04' and sig[3]==8 and span(pos+30,sig[-2])==i.filename.encode() and sig[6]==i.CRC
        data=zlib.decompress(span(pos+size,i.compress_size),-15)
        assert len(data)==i.file_size and zlib.crc32(data)==i.CRC
        r=meta(data[:160000]);digest=hashlib.sha256(data).hexdigest()
        target=src/Path(i.filename).name
        if not target.exists():target.write_bytes(data);target.chmod(0o400)
        assert sha(target)==digest
        inventory.append(dict(r,zipname=i.filename,rel_path=target.name,sha256=digest,crc=i.CRC,offset=pos))
    inventory.sort(key=lambda r:r['rel_path'])
    assert len(set(lib))==len(lib) and len(inventory)>180
    assert all(r['w']==4000 and r['h']==3000 and r['focal']>0 and abs(r['pitch']+45)<5 and r['z']>30 for r in inventory)
    assert len(set(r['sha256'] for r in inventory))==len(inventory)
    byleg=[]
    for sign,run in itertools.groupby(inventory,lambda r:np.sign(np.cos(np.radians(r['yaw'])))):
        group=list(run)
        if len(group)>=9:byleg.append(group)
    y0=np.median([r['lat'] for r in inventory]);x0=np.median([r['lon']for r in inventory])
    assert len(byleg)>=7
    known_hash=set();known_dist={}
    for path in (P/'outdoor/jobs').glob('*/first/source.json'):
        m=json.loads(path.read_text());f=m['files']
        known_hash.update(r['sha256']for r in f if r.get('sha256'))
        d=[np.hypot((r['lat']-y0)*111000,(r['lon']-x0)*73000) for r in f if r.get('lat') and r.get('lon')]
        if d:known_dist[path.parent.parent.name]=min(d)
    assert known_dist and min(known_dist.values())>1000 and not known_hash.intersection(r['sha256']for r in inventory)
    allrows=[];sel=[]
    for idx,leg in enumerate(byleg):
        role='check' if idx==len(byleg)//3 else 'reserve' if idx==2*len(byleg)//3 else 'model'
        for r in leg:
            theta=np.radians(r['yaw']);d=(r['z']-10)/np.tan(-np.radians(r['pitch']))
            r.update(px=(r['lon']-x0)*73000,py=(r['lat']-y0)*111000,flight_group=idx)
            r.update(x_aim=r['px']+d*np.sin(theta),y_aim=r['py']+d*np.cos(theta))
        group=[]
        for y in np.linspace(-41,41,9):
            cand=min(leg,key=lambda v:abs(y-v['y_aim']))
            if abs(y-cand['y_aim'])>10 or cand in group or abs(np.sin(np.radians(cand['yaw'])))>.38:continue
            if any(np.hypot(t['px']-cand['px'],t['py']-cand['py'])<3 for t in group):continue
            group.append(cand)
        for r in group:r['role']=role;sel.append(r)
    # Exclude any training frame with a nearly coincident audit exposure.
    def near(r,t):return np.hypot(r['px']-t['px'],r['py']-t['py'])<4.0 and np.cos(np.radians(r['yaw']-t['yaw']))>.98
    for r in inventory:
        if r.get('role')=='model' and any(near(r,t) for t in sel if t['role']in ('check','reserve')):r['role']='too_close'
        allrows.append({k:r.get(k) for k in ['rel_path','sha256','flight_group','dt','role','crc','zipname']})
    for r in allrows:
        if not r['role']:r['role']='unused'
    groups=Counter(r['role']for r in allrows)
    assert groups['model']>=36 and groups['check']>=4 and groups['reserve']>=4
    receipt=dict(total_rgb=len(lib),candidate_count=len(inventory),examined_bytes=lim,range_unit=b,
        source=(base/'SOURCE_URL').read_text().strip(),central_sha256=hashlib.sha256(tail[z.start_dir:]).hexdigest(),
        distance_to_registered_jobs_m=known_dist,group_counts=groups,legs=len(byleg),held_out_by='whole flight leg',selection='nine target strips / leg centered at median GPS, 10m proxy height. No pixel screening.',
        overlap='same area by design, near pairs <4m and yaw cosine>0.98 removed from model. No independent geometry truth.',
        authority='zip central records + local headers + crc32 each entry + site SHA256, archive receipt checked separately')
    proof=D/'public_preflight.json';proof.write_text(json.dumps(receipt,indent=1))
    cat=dict(rows=allrows,root=str(src.resolve()),authorization=[str(proof)],source_digests=[sha(proof)],source_type='Zenodo 7360996 v1.1 Flug_100 RGB, fixed subset')
    c=D/'public.catalog.json';c.write_text(json.dumps(cat,indent=1))
    (D/'public.json').write_text(json.dumps(dict(scope='unseen',key='karlsruhe100',run='v1',catalog=c.name,catalog_sha256=sha(c),require_raw=True),indent=1))
    print(receipt)
def archive():
    assert file.stat().st_size==1767782983
    with file.open('rb') as raw:assert hashlib.file_digest(raw,'md5').hexdigest()=='5a55796695963914702d3c9298f3bea7'
    cat=json.loads((D/'public.catalog.json').read_text())
    with zipfile.ZipFile(file) as z:
        for r in cat['rows']:assert hashlib.sha256(z.read(r['zipname'])).hexdigest()==r['sha256']==sha(Path(cat['root'])/r['rel_path'])
    proof=dict(md5='5a55796695963914702d3c9298f3bea7',archive=sha(file),verified=len(cat['rows']))
    (W/'upgrade/results/archive.json').write_text(json.dumps(proof));print(proof)
if __name__=='__main__':
    import sys
    if sys.argv[1]=='verify':archive()
    else:
        assert not (D/'public.lock.json').exists()
        catalog()
