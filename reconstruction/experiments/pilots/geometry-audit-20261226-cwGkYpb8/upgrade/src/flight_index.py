"""Read central directory and per-frame EXIF. Never decode reserved RGB for modeling."""
from pathlib import Path
import numpy as np,zipfile,zlib,struct,os,io,re,hashlib,json
from PIL import Image
W=Path(os.environ['W']);file=W/'incoming/zenodo-7360996/Flug_100.zip';files=file.with_name(file.name+'.pieces')
D=W/'meta/stage3'
def sha(p):
    with open(p,'rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def meta(h):
    with Image.open(io.BytesIO(h)) as im:
        ex=im.getexif();gps=ex.get_ifd(34853);sub=ex.get_ifd(34665);w,h0=im.size
        def read(k):
            m=re.search(rb'<drone-dji:'+k+rb'>([-+.0-9]+)</',h)
            return float(m[1])if m else None
        coord=lambda i:sum(float(v)/60**j for j,v in enumerate(gps[i]))
        return dict(w=w,h=h0,camera=ex.get(272,'').strip('\0 '),focal=float(sub.get(37386,0)),dt=sub.get(36867),lat=coord(2),lon=coord(4),
            z=read(b'RelativeAltitude'),yaw=read(b'GimbalYawDegree'),pitch=read(b'GimbalPitchDegree'))
def probe():
    # The local parts are metadata-only, never used in a model before complete archive verification.
    b=8388608;S=1767782983;tail=(files/('%012d.bin'%((S//b)*b))).read_bytes()
    f=io.BytesIO(tail);z=zipfile.ZipFile(f)
    out=[];by={};tt=0
    for i in z.infolist():
        if not re.fullmatch('Flug_100/RGB/DJI_[0-9]+.jpg',i.filename,re.I):continue
        tt+=1
        p=i.header_offset+S-len(tail);a=p//b*b
        part=files/('%012d.bin'%a)
        if not part.is_file() or p-a+90000>b:continue
        with open(part,'rb') as g:g.seek(p-a);raw=g.read(90000)
        header=struct.unpack('<4s5H3I2H',raw[:30]);start=30+sum(header[-2:])
        assert header[0]==b'PK\x03\x04'and raw[30:30+header[-2]].decode()==i.filename
        buf=zlib.decompressobj(-15).decompress(raw[start:],120000)
        r=meta(buf);r['name']=i.filename;out.append(r)
    out.sort(key=lambda x:x['name'])
    path=W/'upgrade/results/flight_metadata_probe.json';path.write_text(json.dumps(out))
    print('catalog',tt,len(out),'pitch',np.unique(np.round([t['pitch']for t in out]),return_counts=True))
    for t in out[::18]:print(t['name'][-8:],t['dt'][-8:],*[round(t[k],5) for k in ['lat','lon','z','yaw','pitch']])
if __name__=='__main__':probe()
