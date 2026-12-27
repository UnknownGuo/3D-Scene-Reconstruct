"""Per-component contact sheets. Chosen on model footprint and camera angle alone.
An exact mesh rendering and up to three traces on primary images. No synthesis."""
from draw4 import *
import traceback
cv2.setNumThreads(1)
W,H=310,236
def boxphoto(im,box):
    a=np.asarray(box,dtype=float)
    center=(a[:2]+a[2:])*.5
    scale=min((W-12)/max(22.,a[2]-a[0]),(H-12)/max(18.,a[3]-a[1]))/1.46
    origin=np.array([W,H])*.5-center*scale
    X=np.array([[scale,0.,origin[0]],[0.,scale,origin[1]]],dtype='f')
    r=cv2.warpAffine(im,X,(W,H),flags=cv2.INTER_CUBIC,borderValue=(48,48,48))
    c0,c1=np.rint(a.reshape(2,2)*scale+origin).astype(int)
    for i in range(2):
        for j in range(2):
            pt=np.array([(c0,c1)[i][0],(c0,c1)[j][1]])
            for vec in [((1-i*2)*11,0),(0,(1-j*2)*11)]:
                cv2.line(r,pt,pt+vec,(16,22,22),3,cv2.LINE_AA);cv2.line(r,pt,pt+vec,(35,229,255),1,cv2.LINE_AA)
    return r
def packing(g,o):
    sc=isolated([o],[o['id']]);xyz=sc[0][np.unique(sc[1])]
    _,_,_,eye,_=frames(g,[o])
    if o['kind']=='roof_beam':
        u=unit(xyz[np.argmax(np.linalg.norm(xyz-xyz[0],axis=1))]-xyz[0])
        eye=unit(np.r_[-u[1],u[0],.54])
    try:
        im,_=draw(sc,xyz,eye,W,H,1.18,aa=1.72)
    except ValueError:
        # Very long, low beams can occupy fewer than 0.3% of an overview.
        cam=camera(xyz,eye,W*2,H*2,1.10);dep,idx=cast(*sc[:2],cam,W*2,H*2)
        need((idx>=0).sum()>35,'empty part')
        im=np.full((*idx.shape,3),0,'u1');im[:]=bgr('eef1ef');im[idx>=0]=sc[3][idx[idx>=0]].clip(0,255).astype('u1')
        im=cv2.resize(im,(W,H),interpolation=cv2.INTER_AREA)
    return xyz,im
def examples(k,dest,g,objs,stamp):
    dest.mkdir(parents=True,exist_ok=True)
    f=dest/'units.json'
    if f.exists():
        t=load(f)
        if t['assembly']==stamp and all((dest/n).is_file()and digest(dest/n)==s for n,s in t['files'].items()):return
    q=DATA/k;units=[];media={};seen=[]
    if objs:
        scene4=make(g,objs);sides={}
        pool=[]
        for o in objs:
            xyz,im=packing(g,o)
            row=dict(xyz=xyz,center=(xyz.min(0)+xyz.max(0))*.5,first=im,faces=[],projections=[],known=set(o['evidence']['frame_ids']))
            e=o['evidence']
            if o['kind']in WALL and 'rect'in e and 'side'in e:
                side=e['side']
                if side not in sides:
                    file=q/('side%d.png'%side)
                    need(load(q/'input_lock.json')['files'][file.name]==digest(file),'wrong face')
                    sides[side]=cv2.imread(str(file))
                row['faces'].append((boxphoto(sides[side],rect_xywh(o)),dict(side=side)))
            pool.append(row)
        for entry,C in primary(q):
            z,ids=render(C,scene4)
            indx,npx=np.unique(ids[ids>=0],return_counts=True)
            for i,n in zip(indx,npx):
                if n<5:continue
                item=pool[i];xyz=item['xyz'];uv,dep=views.project(C,xyz)
                if min(dep)<.1 or not np.isfinite(uv).all():continue
                a,b=uv.min(0),uv.max(0);w,h=b-a
                if min(w,h)<2.1 or max(w,h)<6.:continue
                full=float(n/max(1.,w*h));visible=1. if entry['i']in item['known']else .84
                v=unit(C['C']-item['center'])
                signal=visible*n**.38*max(.08,min(full,.7))**.33
                if len(item['projections'])>3 and signal<max(it[0]for it in item['projections'])*.21:continue
                crop=boxphoto(C['rgb'],np.r_[a,b])
                item['projections'].append((signal,v,crop,dict(i=entry['i'],pixels=int(n),cited=entry['i']in item['known'])))
        for o,item in zip(objs,pool):
            pictures=[item['first']];labels=[]
            for img,ref in item['faces']:pictures.append(img);labels.append(ref)
            candidates=item['projections'];selected=[]
            while candidates and len(pictures)<4:
                def score(v):
                    angular=min([np.linalg.norm(v[1]-n)for n in selected]or[1.])
                    return v[0]*(.34+min(.75,angular))
                ix=max(range(len(candidates)),key=lambda i:score(candidates[i]))
                _,v,image,ref=candidates.pop(ix)
                selected.append(v);pictures.append(image);labels.append(ref)
            while len(pictures)<4:
                img=np.full((H,W,3),0,'u1');img[:]=bgr('e6ece8')
                cv2.line(img,(W//2-15,H//2),(W//2+15,H//2),bgr('9baba7'),2,cv2.LINE_AA);pictures.append(img)
            filename=o['id']+'.webp'
            webp(dest/filename,np.hstack(pictures));media[filename]=digest(dest/filename)
            units.append(dict(id=o['id'],photos=labels))
    write(f,dict(assembly=stamp,key=k,files=media,rows=units,cell=[W,H]))
    print(now(),k,'components',len(units),'photo panels',sum(len(t['photos'])for t in units),flush=True)
def run(label,subset):
    out,seal=read_release(label)
    failures=[]
    for k in subset or seal['keys']:
        a,g,obs=read_assembly(out,seal,k)
        try:
            dst=asset(k)/'units' if label=='physical'else D/'docs/units'/k
            examples(k,dst,g,obs,seal['keys'][k]['assembly'])
        except Exception as e:
            print('FAILED',k,str(e),traceback.format_exc());failures.append(k)
    need(not failures,failures)
    print('DONE',len(subset or seal['keys']))
if __name__=='__main__':run(sys.argv[1],sys.argv[2:])
