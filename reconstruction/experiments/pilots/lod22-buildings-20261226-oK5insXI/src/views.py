"""Development view registration. Whitelist the modeling rows before any picture or depth is opened."""
from foundation import *
from PIL import Image
import cv2
cv2.setNumThreads(1)
def project(cam,pts):
    h=(pts@np.asarray(cam['R']).T+cam['t'])@np.asarray(cam['K']).T
    return h[:,:2]/np.maximum(h[:,2:],.01)-.5,h[:,2]
def get_role(name):
    return 'review' if hashlib.sha256(('cover-v1|'+name).encode()).digest()[0]<64 else 'primary'
def auto_pick(case,cams,enabled):
    # Greedy coverage per development split; no ranking based on the output model.
    P=sh.from_geojson(case['roof']);a,b,A,B=P.bounds
    x,y=np.mgrid[a:A:.65,b:B:.65];k=sh.contains_xy(P,x,y)
    Q=np.c_[x[k],y[k],np.full(k.sum(),case['z0'])]
    rows={r:[] for r in ['primary','review']}
    for n,c in cams.items():
        if n not in enabled:continue
        uv,z=project(c,Q);h,w=c['shape'];keep=(z>1)&(uv[:,0]>4)&(uv[:,1]>4)&(uv[:,0]<w-5)&(uv[:,1]<h-5)
        if keep.sum()<max(.042*len(Q),4):continue
        ctr=np.mean(Q,0);dp=c['C']-ctr; az=dp/np.linalg.norm(dp)
        crop=np.r_[np.maximum(0,np.floor(uv[keep].min(0))-180),np.minimum([w,h],np.ceil(uv[keep].max(0))+180)].astype(int)
        scale=float(c['K'][0,0]/np.median(z[keep]))
        rows[get_role(n)].append((n,crop,keep,scale,az))
    out={}
    for r,items in rows.items():
        chosen=[];hits=np.zeros(len(Q));angs=[]
        for _ in range(min(len(items),14 if r=='primary' else 5)):
            def merit(it):
                n,box,vis,s,ang=it
                dist=min([float(np.linalg.norm(ang-b)) for b in angs] or [1])
                return np.mean(vis/(.45+hits))**.7*min(80,s)**.6*(.25+min(1.,dist*3.))
            i=max(range(len(items)),key=lambda u:merit(items[u]))
            n,box,vis,s,angle=items.pop(i);chosen.append(dict(name=n,crop=box))
            hits+=vis;angs.append(angle)
        out[r]=chosen
    return out
def read_depth(src):
    with open(src,'rb') as f:
        hdr=f.read(128).split(b'&',3);w,h,ch=map(int,hdr[:3]);f.seek(128-len(hdr[3]))
        need(ch==1,'depth dimension')
        return np.fromfile(f,'<f4').reshape(h,w)
def bind():
    case,j,A=runtime()
    by={r['name']:r for r in j['frames'] if r['role']=='modeling'}
    fs=load(src(j['geometry']))['frames']
    need(set(by)=={f['name'] for f in fs},'unexpected geometry row')
    first=src(case['frames'])
    if case.get('split'):
        token=digest(src(case['split']))
        need(j['files'][case['split']]==token,'changed split manifest')
        allow={e['rel_path'].replace('/','__')for e in load(src(case['split']))['photos'] if e['group']=='modeling'}
        dev=load(first/'dev_input.json')
        need(dev['batch']=='development_only' and dev['split']==digest(first/'split.json'),'development binding')
        hashes=dev['dense']
        need(set(by)==set(hashes) and set(by)<=allow,'role mismatch')
        dh={n:j['files'][e['depth']]for n,e in by.items()}
        image_root=src(case['image_root'])
    else:
        image_root=first/'mvs/images'
        source=load(first/'source.json')
        hashes=load(first/'undistorted.json')['images'];dh={r['name']:r['z_sha'] for r in load(first/'depth.json')['frames']}
        allow={f['name'] for f in source['files'] if f['role']=='model'}
        token=hashlib.sha256(json.dumps(source['files'],sort_keys=True).encode()).hexdigest()
        need(source['digest']==token and set(by)<=allow,'development source mismatch')
    cams={}
    for f in fs:
        R=np.array(f['R']);K=np.array(f['K']);C=np.array(f['center'])-j['offset'];t=np.array(f['t'])+R@j['offset']
        need(np.max(abs(R@C+t))<1e-4,'camera offset')
        cams[f['name']]=dict(C=C,R=R,t=t,K=K,shape=f['shape'])
    v=auto_pick(case,cams,allow) if not case.get('reference') else load(src(case['reference'])/'views.json')
    # The pre-tile selector (evidence_tools.select_views) holds ranks 1,4,8,13,20
    # as development feedback. It predates the cover-v1 hash selector. Bind its exact ordered receipt.
    ranked=case.get('selection')=='legacy_ranked'
    if ranked:
        ref=src(case['reference'])
        need(digest(ref/'views.json')==case['views_sha'] and 'union' not in v,'ranked selection changed')
        need(load(ref/'input.json')['source']==token,'ranked source')
        ordered={p['name']:role for role in ('primary','review')for p in v[role]}
        need(len(ordered)==len(v['primary'])+len(v['review']) and set(ordered)<=allow,'ranked membership')
    seen=set();rows=[]
    for r in ('primary','review'):
        for row in v[r]:
            n=row['name'];need(n==Path(n).name and n in by and n in allow and n not in seen and (ordered[n] if ranked else get_role(n))==r,'forbidden frame')
            f=by[n];cam=cams[n];seen.add(n);h,w=cam['shape']
            df=src(f['depth']);pic=image_root/n
            need(digest(df)==j['files'][f['depth']]==dh[n] and digest(pic)==hashes[n],'changed frame '+n)
            x,y,X,Y=map(int,row['crop']);need(0<=x<X<=w and 0<=y<Y<=h,'crop')
            cam['K'][:2,2]-=[x,y];cam['shape']=[Y-y,X-x]
            d=read_depth(df);need(d.shape==(h,w),'depth')
            stem=Path(n).stem;folder=Path('frames')/r;folder.mkdir(exist_ok=True,parents=True)
            with Image.open(pic) as img:
                need(img.size==(w,h),'resolution')
                img.convert('RGB').crop((x,y,X,Y)).save(folder/(stem+'.png'),compress_level=1)
            np.savez_compressed(folder/(stem+'.npz'),z=d[y:Y,x:X],**cam)
            rows.append(dict(id=stem,role=r,raw=n,crop=row['crop'],sha=hashes[n],depth=dh[n],index=list(by).index(n)))
    save('frames.json',dict(split='modeling data only; both sets participated in upstream MVS',source=token,frames=rows))
    print('frames',len(rows),'primary',len(v['primary']),'review',len(v['review']))
def read(r):
    if callable(r.get('_reader')):return r['_reader'](r)
    root=Path('frames')/r['role']/r['id']
    im=cv2.imread(str(root)+'.png')
    return dict(np.load(str(root)+'.npz')),im
if __name__=='__main__':bind()
