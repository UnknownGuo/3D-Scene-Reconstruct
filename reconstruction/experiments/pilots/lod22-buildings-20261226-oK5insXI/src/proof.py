"""Reproject the *saved* scene objects against the same approved development cameras.
The figure is a geometric diagnostic of the target alone. No optical texture synthesis.
"""
from foundation import *
from registered import Cameras,fuse,collapse,measures,render,rays
from views import project
from audit import part,bundles
from PIL import Image
import cv2
def parts(db,k,layer):
    names=[u for u in db[2][layer] if db[0][u]['parent_id']==k and db[0][u]['cls']=='building']
    need(names,'target absent '+k)
    return [(db[0][u]['role'],*part(db,u))for u in names]
def merged(g):return fuse([(v,f)for s,v,f in g])
def shaded(cam,items,target=False):
    # Fixed world illumination and camera across all figures. No texture or image
    # is used to modify geometry, lighting, identity or camera pose.
    colours=[]
    for key,v,f in items:
        a,b,c=v[f].astype(float).transpose(1,0,2)
        n=np.cross(b-a,c-a);n=n/np.maximum(np.linalg.norm(n,axis=1),1.e-16)[:,None]
        light=np.array([-.55,-.48,.67])
        power=np.clip(.66+.47*(n@light)+.065*n[:,2],.27,1.22)
        paint=([238,163,68] if target else [86,159,173]) if key=='roof' else [198,190,171]
        colours.append(np.clip(power[:,None]*paint,0,255).astype('uint8'))
    H,W=cam['shape'];s=min(1.65,1050/max(H,W))
    newH,newW=max(3,round(H*s)),max(3,round(W*s))
    virtual=dict(cam,shape=(newH,newW),K=np.diag([newW/W,newH/H,1])@cam['K'])
    dep,ix=render(virtual,*merged(items))
    pos=ix>=0;image=np.full((*ix.shape,3),[236,241,241],dtype=np.uint8)
    image[pos]=np.vstack(colours)[ix[pos]]
    # Thin occlusion outlines expose steps while leaving the interior facets intact.
    z=np.where(pos,dep,0.).astype('f')
    jump=(cv2.dilate(z,np.ones((3,3),'uint8'))-cv2.erode(z,np.ones((3,3),'uint8'))>.42)
    image[jump&pos]=(image[jump&pos]*.62).astype('uint8')
    return Image.fromarray(image)
def proof(cams,old,new,scene,c,r,gate,recover,store):
    k=c['target'];a=Path('objects')/k
    models={'frozen':parts(old,k,0),'actual':parts(new,k,0)}
    changed=gate['main']or gate['alt']
    if gate['alt']:models['enabled']=parts(new,k,7)
    rows=cams.rows(c);views=[]
    if not rows:return dict(has_frames=False,figure=False)
    original=load(a/'views.json')
    ref={frame['name']:frame for frame in original['frames']}
    need(set(ref)=={s['raw'] for s in rows},'different camera list')
    # Use the fixed roof at the frozen nominal height. Prefer complete coverage,
    # then development review views, then registered resolution. No predicted
    # elevations or model scores enter this display-only choice.
    ring=sh.get_coordinates(sh.segmentize(sh.from_geojson(c['roof']),.55))
    xyz=np.c_[ring,np.full(len(ring),c['z0'])]
    def priority(s):
        xy,z=project(cams.cams[s['raw']],xyz);x,y,u,v=s['crop']
        good=(z>0)&(xy[:,0]>=x+2)&(xy[:,0]<u-2)&(xy[:,1]>=y+2)&(xy[:,1]<v-2)
        rate=float(good.mean());n=ref[s['raw']]['n']
        return (n>0,rate>=.94,s['role']=='review',rate+.035*np.log1p(n),-s['index'])
    choice=max(rows,key=priority);frames=[]
    for row in rows:
        full=row==choice
        cams.need_rgb=full
        cam,img=cams.read(row)
        y,x,z,core=rays(c,cam)
        need(len(y)==ref[row['raw']]['n'],'ray mask changed')
        score={}
        for key,unit in models.items():
            if key=='actual' and not gate['main']:
                score[key]=score['frozen'];continue
            image,idx=render(cam,*merged(unit));score[key]=measures(abs(image[y,x]-z))
        frames.append(dict(role=row['role'],name=row['raw'],n=len(z),scores=score))
        if full:
            # The report crop is a nested subwindow of the signed modeling crop.
            # All numerical comparisons above use every ray in the original window.
            h,w=cam['shape'];p,z=project(cam,xyz)
            lo=p[z>0].min(0);hi=p[z>0].max(0)
            margin=np.maximum(.12*(hi-lo),20)
            x0,y0=np.maximum(0,np.floor(lo-margin).astype(int))
            x1,y1=np.minimum([w,h],np.ceil(hi+margin).astype(int))
            if x1-x0<24 or y1-y0<24:x0,y0,x1,y1=0,0,w,h
            mat=cam['K'].copy();mat[:2,2]-=[x0,y0]
            cam=dict(cam,K=mat,shape=(y1-y0,x1-x0));img=img[y0:y1,x0:x1]
            candidates=dict(models)
            candidates['rgb']=None
            if not changed:
                # Never designate the rejected trial as an installed alternative.
                trial=a/('adaptive/geometry.npz' if recover and 'proposed'in recover else 'geometry.npz')
                if trial.exists():
                    m=np.load(trial)
                    candidates['diagnostic']=[(w,m[w+'_v'],m[w+'_f'])for w in ('roof','wall')]
            for tag,unit in candidates.items():
                if tag=='actual' and not gate['main']:continue
                view=Image.fromarray(img[:,:,::-1])if tag=='rgb' else shaded(cam,unit,tag=='enabled')
                view.thumbnail((680,520),Image.Resampling.LANCZOS)
                file=store/(scene+'-'+k+'-'+tag+'.jpg')
                view.save(file,quality=90,subsampling=0,optimize=True)
                views.append(tag)
    data=collapse(frames)
    for role,res in data.items():
        if not res:continue
        need(len({v['n']for v in res.values()})==1 and res['frozen']['n']==original['summary'][role]['coarse']['n'],'denominator drift')
        need(all(v['n']==v['hits']+v['missing'] for v in res.values()),'misses excluded')
    save(a/'display_check.json',dict(frames=frames,summary=data,scope='Target only. Real saved wall and roof on layers 01 and 08, not the EM core. All misses are failures.'))
    return dict(has_frames=True,figure=views,frame=choice['id'],role=choice['role'],index=choice['index'],summary=data)
def main(reuse):
    c=load('scene.json');s=c['site'];v=load('verified.json')
    need(v['blender']['sha256']==digest('model.blend'),'unverified scene')
    db=bundles('.');old=bundles(src(c['coarse']));cams=Cameras()
    store=ROOT/'docs/assets/cases';store.mkdir(parents=True,exist_ok=True)
    inv=load('inventory.json');review=load('review.json');join=load('join.json');adj=load('adaptive.json')
    book={};path=Path('display_book.json')
    if reuse and path.exists():
        prev=load(path)
        if prev['binding']==v['blender']['sha256']:book=prev['entries']
    for k,r in inv.items():
        if k in book or r['category']!='building':continue
        book[k]=proof(cams,old,db,s,r,review[k],join[k],adj.get(k),store)
        if len(book)%10==0:print(s,'checked',len(book),flush=True)
    save(path,dict(site=s,binding=v['blender']['sha256'],entries=book))
    signed=load('consumed.json')
    for name,record in cams.receipts.items():signed.setdefault(name,{}).update(record)
    save('consumed.json',signed)
    drops=[]
    for k,b in book.items():
        if not b['has_frames']:continue
        for role,t in b['summary'].items():
            for key in ('actual','enabled'):
                if key in t and t[key]['within30']<t['frozen']['within30']:
                    drops.append((k,key,role,t[key]['pct30']-t['frozen']['pct30']))
    print('ON DISK',s,len(book),'comparisons, 30 cm regressions',drops,flush=True)
if __name__=='__main__':main('--reuse'in sys.argv)
