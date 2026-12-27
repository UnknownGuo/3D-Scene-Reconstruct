"""Multi-scale roof islands. Each island competes as one body, several units or no equipment.
Only primary depth and descriptions available in the first stage are used."""
from scene_prior4 import *
from physical4 import *
from scipy.ndimage import label,find_objects
from scipy.spatial import cKDTree
import math
KINDS=('hvac','vent','chimney','tank','duct','skylight','solar_thermal')
def hints(r):
    out=[]
    for name in ('roof','discover','second'):
        for i,o in enumerate(load(r.q/(name+'.json'))['objects']):
            if len(o.get('box',[]))!=4 or o['kind'] not in (*KINDS,'other') or o['confidence']<46:continue
            a,b,c,d=r.denorm(o['box'])
            if a>=c or b>=d:continue
            out.append(dict(src=name+str(i),kind=o['kind'],rect=np.array([a,b,c,d]),confidence=o['confidence'],cue=o['evidence'],count=o.get('count',1)))
    for a in v3(r.q):
        if a['kind']not in KINDS:continue
        p=a['parts'][0];x=r.local(p['pos']);w,h=p['size'][:2]
        if a['kind']=='solar_thermal':w=h=p['size'][2]
        out.append(dict(src='old'+a['id'],kind=a['kind'],rect=np.r_[x-[w*.5,h*.5],x+[w*.5,h*.5]],confidence=a['evidence']['proposal']['confidence'],cue='previous shape hypothesis',count=1))
    for name,o in critiques(r.q).items():
        if o['kind']not in KINDS or o['confidence']<55:continue
        t=load(r.q/'probes.json')['rows'][o['index']]
        xy=np.array(t['xy']);w=min(1.25,t['w']*.48)
        out.append(dict(src='probe_'+name,kind=o['kind'],rect=np.r_[xy-w,xy+w],confidence=o['confidence'],cue=o['evidence'],count=1))
    return out
def overlap_fraction(a,b):
    q=np.maximum(np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2]),0.)
    return float(np.prod(q)/max(.00001,min(np.prod(a[2:]-a[:2]),np.prod(b[2:]-b[:2]))))
def detect(r,hypotheses):
    s=r.s;z=r.dz;counts=r.d['counts'];H,W=z.shape
    usable=np.isfinite(z)&(counts>=2)
    # Fit even shallow units. Low objects require more image support.
    result=[]
    kernel=np.ones((3,3),'u1')
    for low in (.162,.295,.475,.69,1.01,1.53):
        fg=((z>low)&(z<4.8)&usable).astype('u1')
        fg=cv2.morphologyEx(fg,cv2.MORPH_CLOSE,kernel)
        fg=cv2.morphologyEx(fg,cv2.MORPH_OPEN,kernel)
        n,ids,st,_=cv2.connectedComponentsWithStats(fg)
        for i in range(1,n):
            x,y,w,l,num=map(int,st[i])
            a,b=max(w,l)*s,min(w,l)*s
            area=num*s*s
            if not(.155<b<4.6 and .235<a<7.5 and .044<area<21 and num/(w*l)>.22):continue
            y0,x0=np.where((ids[y:y+l,x:x+w]==i)&usable[y:y+l,x:x+w]&(z[y:y+l,x:x+w]>low))
            x0=x0+x;y0=y0+y
            if len(x0)<max(num*.49,8):continue
            loc=np.c_[x0,y0]*s
            center,(A,B),deg=cv2.minAreaRect(loc.astype('f'));xy=np.array(center)
            if B>A:A,B=B,A;deg+=90
            A+=s;B+=s
            if B<.15 or A>8. or A/B>9:continue
            U=canonical(np.array([math.cos(math.radians(deg)),math.sin(math.radians(deg))]))
            fill=min(1.,len(x0)*s*s/(A*B))
            if fill<.40 or r.distance(xy)>.034:continue
            rect=np.array([x,y,x+w,y+l])*s
            links=[]
            for o in hypotheses:
                bb=o['rect'];dist=length(.5*(bb[:2]+bb[2:])-xy)
                ratio=math.sqrt(A*B/max(.012,np.prod(bb[2:]-bb[:2])))
                if .19<=ratio<=4.6 and (overlap_fraction(bb,rect)>.21 or dist<.36+.12*A):
                    links.append(o['src'])
            zz=r.d['depth'][y0,x0];rr=z[y0,x0]
            height=np.percentile(rr,82);top=np.percentile(zz,84)
            spread=np.percentile(zz,88)-np.percentile(zz,27)
            if height<.19 or height>4.35 or np.median(rr)<.19:continue
            if not links and (height<.34 or area<.135 or fill<.59 or spread>1.36):continue
            quality=fill*1.4+.65*min(1.,np.mean(counts[y0,x0])/3.2)+min(.6,.26*height)+min(.44,area*.25)-min(1.,spread/max(.26,height))*.55
            quality+=.36*min(3,len(links))
            size=np.array([A,B])
            result.append(dict(xy=xy,sz=size,u=U,z=top,height=height,level=low,area=area,fill=fill,rect=rect,spread=spread,
                primary_cells=len(x0),nmedian=np.median(counts[y0,x0]),links=links,score=quality))
    return result
def resolve(r):
    hints0=hints(r);props=detect(r,hints0)
    chosen=[]
    for h in sorted(props,key=lambda a:-a['score']):
        duplicate=False
        for kept in chosen:
            ratio=math.sqrt(h['area']/kept['area'])
            if overlap_fraction(h['rect'],kept['rect'])<.43 and length(h['xy']-kept['xy'])>.205:continue
            if ratio<.48 and length(h['xy']-kept['xy'])>.28*kept['sz'][0] and h['level']>kept['level']+.25:continue
            duplicate=True
            kept['other_levels'].append(h)
            break
        if duplicate:continue
        chosen.append(dict(h,other_levels=[]))
    add=0
    for i,t in enumerate(chosen):
        t['id']=i
        direct=[k for k in hints0 if k['src']in t['links']]
        t['hints']=direct
        drop=False;site_rows=result(r.q)
        if site_rows['machines']:
            if any(length(t['xy']-np.array(x['xy']))<1.42 for x in site_rows['machines']):drop=True
        if t['score']<1.81 or (t['height']<.29 and len(direct)<2):drop=True
        if not direct and (t['score']<2.22 or t['area']<.19 or t['height']<.42 or t['spread']>.95):drop=True
        # Direct ties get priority, with a bounded independent residual search on each building.
        if not direct:
            if add>=6:drop=True
            if not drop:add+=1
        t['ask']=not drop
    return dict(key=r.key,primary=digest(r.q/'primary.json'),candidates=chosen,hints=hints0)
def run(keys):
    stats=defaultdict(Counter)
    for key in keys:
        q=DATA/key;f=q/'equipment.json'
        if not f.is_file():commit(f,resolve(Roof(q)))
        z=load(f);c=z['candidates'];g=[o for o in c if o['ask']]
        stats[q.parent.name].update(dict(houses=1,proposed=len(c),checked=len(g),with_hints=sum(bool(a['links'])for a in g),pages=math.ceil(len(g)/6)))
        if g:print(key,'equipment',len(g),len(c))
    for site,st in stats.items():print(site,st)
if __name__=='__main__':run(sys.argv[1:]or readlist())
