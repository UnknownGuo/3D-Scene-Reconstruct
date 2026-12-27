"""Search for unaccounted height residuals. Reinspect local projected crops before adding anything."""
from survey import *
from vision import obj,arr,ask,string,integer
def peaks(d):
    step=float(d['step']);z=d['depth']-d['Z']
    fg=((z>.58)&(z<4.5)&(d['counts']>=2)).astype('u1')
    fg=cv2.morphologyEx(fg,cv2.MORPH_OPEN,np.ones((3,3),'u1'))
    n,l,st,_=cv2.connectedComponentsWithStats(fg)
    result=[]
    for k in range(1,n):
        x,y,w,h,a=map(int,st[k])
        if not (.18<a*step**2<17 and .28<min(w,h)*step and max(w,h)*step<8 and a/(w*h)>.38):continue
        Y,X=np.where(l==k)
        result.append(dict(box=[x,y,x+w,y+h],height=np.percentile(z[Y,X],85),top=np.percentile(d['depth'][Y,X],90),area=a*step**2))
    return sorted(result,key=lambda r:-r['area'])
def run(dst):
    meta=load(dst/'source.json');c,cam=setup(meta['site'],meta['bid'])
    d=dict(np.load(dst/'surface.npz'));H,W=d['Z'].shape;scale=np.array([W,H,W,H])/1000
    primary=load(dst/'roof.json')['objects'];bands=load(dst/'bands.json')
    missing=[]
    def covered(u,v):
        for o in primary:
            if len(o['box'])!=4 or o['confidence']<70:continue
            x,y,b,r=np.array(o['box'])*scale
            if x-4<u<b+4 and y-4<v<r+4:return True
        for b in bands:
            mid=((np.array(b['p'])+b['q'])/2)[:2]
            if np.linalg.norm(((np.array([u,v])*d['step']+d['lo'])@d['R'].T)-mid)<3.7:return True
        return False
    ps=peaks(d);save(dst/'peaks.json',ps)
    for p in ps:
        x,y,b,r=p['box'];u,v=(x+b)/2,(y+r)/2
        if not covered(u,v):missing.append(p)
    save(dst/'unmatched.json',missing)
    if not missing:save(dst/'second.json',dict(objects=[]));return
    from functools import lru_cache
    get=lru_cache(6)(cam.image)
    tiles=[]
    for k,p in enumerate(missing[:16]):
        x,y,b,r=p['box'];u,v=(x+b)/2,(y+r)/2
        xyz=np.r_[(np.array([u,v])*d['step']+d['lo'])@d['R'].T,p['top']-.18]
        choices=[]
        for t in meta['framebook']:
            if t['role']!='primary':continue
            C=cam.cams[t['name']];uv,z=views.project(C,xyz[None]);cx,cy=uv[0].round().astype(int);hh,ww=C['shape']
            extent=max(2.3,max(b-x,r-y)*d['step']*1.35)
            a=round(extent*C['K'][0,0]/max(z[0],1.))
            if a>10 and min(cx,cy,ww-cx,hh-cy)>.78*a:choices.append((a,t['i'],t['name'],cx,cy,t['dir']))
        choices.sort(reverse=True);sel=[];imgs=[]
        for item in choices:
            a,i,name,cx,cy,di=item
            if sel and min(np.linalg.norm(np.array(di)-s) for s in sel)<.18:continue
            im=get(name);h,w=im.shape[:2];a=min(a,cx,cy,w-cx,h-cy)
            imgs.append(cv2.resize(im[cy-a:cy+a,cx-a:cx+a],(248,248),interpolation=cv2.INTER_CUBIC))
            sel.append(np.array(di));p.setdefault('views',[]).append(i)
            if len(sel)==3:break
        if not imgs:continue
        while len(imgs)<3:imgs.append(np.full((248,248,3),48,'u1'))
        tile=np.hstack(imgs);cv2.rectangle(tile,(0,0),(37,27),(0,0,0),-1);cv2.putText(tile,str(k),(5,22),cv2.FONT_HERSHEY_SIMPLEX,.71,(255,255,255),2)
        tiles.append(tile)
    save(dst/'unmatched.json',missing);save(dst/'rescan_inputs.json',cam.receipts)
    if not tiles:save(dst/'second.json',dict(objects=[]));return
    cv2.imwrite(str(dst/'closeup.png'),np.vstack(tiles))
    shape=obj(dict(findings=arr(obj(dict(index=integer,kind=string,confidence=integer,evidence=string)))))
    prompt="""Inspect the supplied multi-view contact sheet only. Never call tools. Each numbered ROW shows the SAME central rooftop anomaly from several angles. Identify the object at the centre, not nearby equipment. Use one of solar_thermal (barrel with tilted tube rack), tank, hvac, vent, chimney, skylight, duct, wall, tree, none, unknown. Distinguish roof ridges, walls, tree crowns, seams, roof steps and shadows from real accessories. Report each numbered index with visual confidence 0..100 and short Chinese evidence."""
    answer=ask(dst,'rescan',[dst/'closeup.png'],prompt,shape);save(dst/'findings.json',answer)
    result=[]
    for s in answer['findings']:
        k=s['index']
        if not(0<=k<min(len(missing),16)) or len(missing[k].get('views',[]))<2 or s['kind'] not in ('solar_thermal','tank','hvac','vent','chimney','skylight','duct') or s['confidence']<65:continue
        p=missing[k];x,y,b,r=p['box']
        if s['kind']=='solar_thermal':
            z=d['depth'][y:r,x:b];mid=max(1,len(z)//2)
            if np.nanmedian(z[:mid])>=np.nanmedian(z[mid:]):r=max(r,y+1.19*(b-x));edge='top'
            else:y=min(y,r-1.19*(b-x));edge='bottom'
        else:edge=''
        result.append(dict(**s,box=np.rint(np.clip([x,y,b,r]/scale,0,1000)).astype(int),edge=edge,cols=0,rows=0,views=p.get('views',[])))
    save(dst/'second.json',dict(objects=result))
if __name__=='__main__':run(Path(sys.argv[1]).resolve())
