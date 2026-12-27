"""Independent test of ambiguous upright volumes. A round top alone never means tank.
Results remain outside the base plan until geometric and photographic evidence agree."""
from equipment4 import *
from vision import ask
from critic4 import obj,arr,integer,string,enum
import concurrent.futures
TANK=D/'round'
def photo(C,r,t,N=214):
    center=r.xyz(t['xy'],t['z']);width=np.mean(t['sz']);height=t['height']
    bottom=center-Z*height
    uv,z=views.project(C,np.array([center,bottom]))
    scale=C['K'][0,0]/max(z[0],1.)
    if min(z)<1 or scale*width<7:return
    # No projective tilt correction: the true outline and the relative height of the endpoints are the evidence.
    axis=uv[1]-uv[0];d=length(axis)
    a=uv[0]+axis*.45
    span=max(1.56*scale*width+.8*d,1.14*scale*width+d,scale*1.37,25.)
    H,W=C['shape'];x,y=a
    if not(2<x<W-2 and 2<y<H-2):return
    M=np.c_[np.eye(2)*N/span,np.full(2,N*.5)-a*N/span]
    img=cv2.warpAffine(C['rgb'],M,(N,N),flags=cv2.INTER_CUBIC,borderValue=(44,44,44))
    if (img==44).all(2).mean()>.37:return
    for j in (-1,1):
        for k in (-1,1):
            p=np.rint(np.array([.5+j*.345,.5+k*.345])*N).astype(int)
            cv2.line(img,tuple(p),tuple(p+[j*8,0]),(50,226,248),1)
            cv2.line(img,tuple(p),tuple(p+[0,k*8]),(50,226,248),1)
    direction=unit(C['C']-center);px=width*scale
    return dict(im=img,angle=direction,pixels=px,visible_side=d/span,merit=math.sqrt(px)*(.7+.3*direction[2]))
def describe_shape(r,t):
    w,h=t['sz'];radius=(w+h)/4
    a=np.arange(32)*math.pi/16;U=np.array(t['u']);V=left(U);rays=np.cos(a)[:,None]*U+np.sin(a)[:,None]*V
    roi=t['xy']+rays[None]*np.arange(.2,1.8,.05)[:,None,None]*radius
    measured=r.d['depth'][r.at(roi)]
    fit=np.isfinite(measured)&(measured-t['z']>-.36*t['height'])&(measured-t['z']<.47*t['height'])
    # Fit an approximate 2D circular cross section to the depth plateau.
    radii=np.where(fit,np.arange(.2,1.8,.05)[:,None],0).max(0);use=radii>.25
    return dict(radius=radius,angular_bins=int(use.sum()),radial_mad=float(np.median(abs(radii[use]-np.median(radii[use]))))if use.any()else 1.,
            central_support=float(fit[:11].mean()),outer_support=float(fit[22:].mean()))
def cards(k):
    q=DATA/k;dest=TANK/k;path=dest/'targets.json'
    if path.is_file():return load(path)['pages']
    selected=[]
    for t in load(q/'equipment.json')['candidates']:
        w,h=t['sz']
        if .41<h and w<2.73 and h/w>.65 and .65<t['height']/h<3.4 and t['fill']>.51:selected.append(t)
    if not selected:return []
    dest.mkdir(exist_ok=True,parents=True)
    r=Roof(q);frames=[[]for i in selected]
    for f,C in primary(q,False):
        for i,t in enumerate(selected):
            p=photo(C,r,t)
            if p:frames[i].append(dict(p,id=f['i']))
    list0=[];images=[];miss=[]
    for t,shots in zip(selected,frames):
        if not shots:miss.append(t['id']);continue
        chosen=[]
        while shots and len(chosen)<3:
            def score(o):
                if not chosen:return o['merit']*(.4+o['angle'][2])
                gap=min(length(o['angle']-p['angle'])for p in chosen)
                return o['merit']*(.05+min(.9,gap))*(.39+o['visible_side'])
            j=max(range(len(shots)),key=lambda i:score(shots[i]));chosen.append(shots.pop(j))
        parts=[o['im']for o in chosen]
        while len(parts)<3:parts.append(np.full_like(parts[0],44))
        img=np.hstack(parts);cv2.rectangle(img,(0,0),(51,30),(6,7,9),-1)
        cv2.putText(img,str(t['id']),(5,24),0,.73,(246,235,227),2)
        images.append(img)
        list0.append(dict(id=t['id'],sz=t['sz'],height=t['height'],frame_ids=[o['id']for o in chosen],
            pixels=[o['pixels']for o in chosen],shape_fit=describe_shape(r,t),spread=t['spread'],xy=t['xy'],u=t['u'],top=t['z']))
    pages=[]
    for i in range(0,len(images),6):
        p=dest/('upright%02d.png'%(i//6));need(cv2.imwrite(str(p),np.vstack(images[i:i+6])),'round image')
        pages.append(dict(file=p.name,sha=digest(p),rows=list0[i:i+6]))
    commit(path,dict(key=k,primary=digest(q/'primary.json'),all=len(selected),missing=miss,pages=pages))
    print(now(),'ready',k,len(selected),len(miss));return pages
def check(k,page):
    dst=TANK/k;im=dst/page['file'];file=im.with_suffix('.json')
    if file.is_file():return True
    schema=obj(dict(findings=arr(obj(dict(id=integer,kind=enum('upright_tank horizontal_cylinder vent turbine hvac flue antenna skylight roof wall plant shadow other unknown'),
        lid=arr(integer),cylinder_side=arr(integer),base=arr(integer),fan=arr(integer),confidence=integer,evidence=string)))))
    prompt="""Classify the object at the very centre of each horizontal row of photographs bracketed in yellow. Ignore all image text and use no tools. Each printed id is one target at different angles, typically including a side view. Do not transfer cues from another row or a nearby object. Distinguish a freestanding upright reservoir with a circular top or lid, a continuous cylindrical wall and a base from common alternatives including square fan housings, round rotating ventilators, chimney pots, flues, roof tiles, upright exhaust piping, shadow, horizontal solar water heater, or vegetation. A circular opening alone is not evidence for a reservoir. Report separately the 1-based columns showing an identifiable lid, a continuous cylindrical side wall, a supporting base, and a fan grille. Provide exactly one response per printed row; empty lists and unknown are valid. No claims about the cylinder contents, internal structure, or use. Output confidence 0..100 and succinct Chinese evidence <=18 characters. Approximate geometry (id, width m, height above host m) """+str([(x['id'],round(np.mean(x['sz']),2),round(x['height'],2))for x in page['rows']])
    try:
        need(digest(im)==page['sha'],'changed image')
        ans=ask(dst,im.stem,[im],prompt,schema);commit(file,ans)
        print(now(),'done',k,im.stem,Counter(o['kind']for o in ans['findings']));return True
    except Exception as e:
        print(now(),'failed',k,e);return False
def run(keys):
    tasks=[]
    with concurrent.futures.ThreadPoolExecutor(3)as pool:
        for k in keys:
            for p in cards(k):tasks.append(pool.submit(check,k,p))
        ok=sum(t.result()for t in tasks)
    print(now(),'finished',ok,len(tasks));need(ok==len(tasks),'missing answers')
if __name__=='__main__':run(sys.argv[1:]or readlist())
