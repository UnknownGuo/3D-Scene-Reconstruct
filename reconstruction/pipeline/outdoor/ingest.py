"""Index original frames without pixel decoding. A separate working set excludes every holdout."""
from coreio import *
from PIL import Image
from collections import Counter,defaultdict
import concurrent.futures
sys.path.append(str(P/'src'))
import dji_meta

def num(v):
    try:v=float(v);return v if np.isfinite(v) else None
    except (TypeError,ValueError,ZeroDivisionError):return None
def dms(v, sign, refs='NSWE'):
    if isinstance(sign, bytes):
        sign = sign.decode('ascii', 'replace')
    if not isinstance(sign, str) or len(sign) != 1 or sign not in refs:
        return None
    if not isinstance(v, (tuple, list)) or len(v) != 3:
        return None
    d, m, s = map(num, v)
    if None in (d, m, s) or d < 0 or not (0 <= m < 60 and 0 <= s < 60):
        return None
    return (-1. if sign in 'SW' else 1.) * (d + m / 60 + s / 3600)


def index_one(p,root):
    t=dji_meta.parse_one(p,root)
    with Image.open(p) as f:
        w,h=f.size;ex=f.getexif()
        t['model']=t['model'] or ex.get(272)
        t['make']=t['make'] or ex.get(271)
        gps=ex.get_ifd(34853) if 34853 in ex else {}
        sub=ex.get_ifd(34665) if 34665 in ex else {}
        t['f35']=t['f35'] or num(sub.get(41989))
        require(int(ex.get(274,1))==1,'rotate EXIF orientation explicitly first')
    t['old_ok'] = t.pop('ok')
    if t['old_ok']:
        t['method'] = 'XMP'
    else:
        lat = dms(gps.get(2), gps.get(1), 'NS')
        lon = dms(gps.get(4), gps.get(3), 'EW')
        if dji_meta.valid_position(lat, lon):
            t.update(lat=lat, lon=lon, method='EXIF')
        else:
            t.update(lat=None, lon=None, method='missing')
    for k in ('rtk_flag','rel_alt','abs_alt','gimbal_pitch','gimbal_yaw','gimbal_roll','flight_yaw'):t[k]=num(t.get(k))
    if t['abs_alt'] is None and num(gps.get(6)) is not None:
        t['abs_alt']=(-1 if gps.get(5) in [1,b'\1'] else 1)*float(gps[6])
    original = sub.get(36867)
    # Keep the old split key exactly, including missing or malformed EXIF.
    t["split_dt"] = str(original or t.get("exif_dt") or "")
    t["original_dt"] = original if isinstance(original, str) else t.get("original_dt")
    for tag, field in dji_meta.TIME_TAGS.items():
        if tag in sub:
            t[field] = sub[tag]
    t.update(dji_meta.frame_time(t))
    t.update(w=w,h=h,sha256=sha(p),bytes=p.stat().st_size,focal=num(sub.get(37386)))
    t['group']=str((t['model'],w,h,round(t['focal'] or 0,2),t['f35']))
    return t
def split(rows):
    groups=defaultdict(list);seen={}
    for i,t in enumerate(rows):
        t['name']='F%06d.JPG'%i
        if t['sha256'] in seen:
            t['role']='duplicate';t['duplicate_of']=seen[t['sha256']];continue
        seen[t['sha256']]=t['name'];groups[t['group']].append(t)
    for gi,seq in enumerate(groups.values()):
        for f in seq:f['role']='model';f['camera']=gi
        for ids in np.array_split(np.arange(len(seq)),max(1,round(len(seq)/50))):
            if len(ids)<16:continue
            count=max(1,round(len(ids)*.06));mid=len(ids)//2-count//2
            for j in ids[mid:mid+count]:seq[j]['role']='check'
    return rows

def chronological_split(rows):
    """Freeze legacy names, duplicate links and check roles before time ordering."""
    rows.sort(key=lambda t: (t["split_dt"], t["rel_path"]))
    split(rows)
    # Compare offsets in UTC only when all dated modeling frames are zoned. For mixed
    # clocks use local clock readings and retain each frame's explicit basis.
    mixed = len({r["dt_basis"] for r in rows if r["role"] == "model" and r["dt"]}) > 1

    def order(row):
        value = row["dt_sort"]
        if mixed and row["dt_basis"] == "UTC":
            value = dji_meta.capture_time(None, None, re.sub(r"(?:Z|[+-]\d\d:?\d\d)$", "", row["dt"]))["dt_sort"]
        return value, row["rel_path"]

    rows.sort(key=order)
    return rows


def localize(rows):
    valid=[t for t in rows if t['role']=='model' and t['lat']!=None and t['lon']!=None and -90<t['lat']<90 and -180<=t['lon']<=180 and (abs(t['lat'])+abs(t['lon']))>0]
    require(len(valid)>=6,'Not enough geotags for metric orienting. Supply positions or ground control.')
    lat0,lon0=np.median([[f['lat'],f['lon']] for f in valid],0)
    require(np.ptp([q['lat'] for q in valid])<.5 and np.ptp([q['lon'] for q in valid])<.8,'separate disconnected geographies before reconstruction')
    k='rel_alt' if sum(t['rel_alt'] is not None for t in valid)>=.9*len(valid) else 'abs_alt'
    require(sum(t[k] is not None for t in valid)>=6,'missing camera elevation')
    zshift=0. if k=='rel_alt' else np.median([t[k] for t in valid if t[k]!=None])
    phi=np.radians(lat0);b=1-.00669437999*np.sin(phi)**2
    xk=6378137*np.cos(phi)/np.sqrt(b)*np.pi/180.;yk=6378137*(1-.00669437999)/b**1.5*np.pi/180
    for t in valid:
        if t[k]==None:continue
        t.update(x=(t['lon']-lon0)*xk,y=(t['lat']-lat0)*yk,z=t[k]-zshift)
    return dict(latlon=[lat0,lon0],xy_per_degree=[xk,yk],alt=k,z_offset=zshift,source='RTK' if all(t.get('rtk_flag')==50 for t in valid) else 'GNSS',anchor_frames=len(valid))
def stage(task,raw,root):
    raw=raw.resolve();require(raw.is_dir(),'missing original images')
    require(not raw.is_relative_to(P/'runs') and not raw.is_relative_to(P.parent/'coarse'),'protected datasets')
    if raw.is_relative_to(U):
        require(raw.parent.parent==U and raw.name=='images','use verified image folder')
        checked=load(raw.parent/'verified.json');whitelist={r['file']:r['sha256'] for r in checked['files']}
    else:whitelist=None
    paths=sorted(p for p in raw.rglob('*') if p.suffix.lower() in ('.jpg','.jpeg') and p.is_file())
    require(all(p.resolve()==p for p in paths) and len(paths)>5,'linked or insufficient images')
    if whitelist is not None:require(set(str(p.relative_to(raw)) for p in paths)==set(whitelist),'source inventory changed')
    with concurrent.futures.ThreadPoolExecutor(5) as pool:rows=list(pool.map(lambda p:index_one(p,raw),paths))
    if whitelist:require(all(t['sha256']==whitelist[t['rel_path']] for t in rows),'source mismatch')
    chronological_split(rows)
    origin=localize(rows)
    rec=dict(key=task,root=raw,files=rows,origin=origin,counts=dict(Counter(t['role'] for t in rows)),resolutions=dict(Counter(f"{t['w']}x{t['h']}" for t in rows)),sources=dict(Counter(t['method'] for t in rows)),cameras=dict(Counter(t['group'] for t in rows)),legacy_missing_gps=sum(not t['old_ok'] for t in rows),digest=fingerprint(rows))
    if (root/'source.json').exists():require(load(root/'source.json')['digest']==rec['digest'] and load(root/'source.json')['root']==str(raw),'input changed; select new run')
    else:save(root/'source.json',rec)
    models=[t for t in rows if t['role']=='model'];require(len(models)>=6,'not enough independent photos')
    target=root/'photos';target.mkdir(exist_ok=True)
    for t in models:
        p=target/t['name'];orig=raw/t['rel_path']
        if not p.is_symlink():p.symlink_to(orig)
        require(p.resolve()==orig,'invalid frame target')
    require(set(p.name for p in target.iterdir())==set(t['name'] for t in models),'frame isolation')
    log('indexed',task,rec['counts'],rec['resolutions'],rec['cameras'],origin['source'])
    return rec

def verified(root):
    r=load(root/'source.json');require(fingerprint(r['files'])==r['digest'],'index changed')
    sel=[t for t in r['files'] if t['role']=='model']
    d=root/'photos'
    require(set(x.name for x in d.iterdir())=={f['name'] for f in sel},'train/check leak')
    for t in sel:
        p=d/t['name']
        require(p.resolve()==Path(r['root'])/t['rel_path'] and sha(p)==t['sha256'],'image modified')
    return r,sel
