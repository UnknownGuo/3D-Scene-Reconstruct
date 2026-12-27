"""Geometry-only roof crest census, followed by rectification of primary-only texture strips.
No hardcoded building IDs or reference to review results."""
from registry4 import *
from physical4 import Surface,vertices
from ownership4 import read_release,read_assembly,write
from rays4 import unit,left,length
import cv2,numpy as np
import shapely as sh
cv2.setNumThreads(1)
def ridges(g):
    t=g['v'][g['f'][int(g['wall_count']):]];n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
    mag=length(n)
    good=(mag>.0005)&(n[:,2]>.5*mag)
    t=t[good];n=n[good]/n[good,2:]
    gradients=-n[:,:2]
    edges=defaultdict(list)
    for i,tri in enumerate(t):
        if length(gradients[i])<.115 or length(gradients[i])>1.48:continue
        for j in range(3):
            a,b,u=tri[j],tri[(j+1)%3],tri[(j+2)%3]
            if length(a-b)<.15:continue
            if tuple(a)>tuple(b):a,b=b,a
            slope=abs((a-b)[2])/max(1e-9,length((a-b)[:2]))
            if slope>.125:continue
            across=left(unit(b[:2]-a[:2]))
            side=1 if across@(u-a)[:2]>0 else -1
            fall=-float(across@gradients[i])*side
            if fall>.115:edges[tuple(np.round(np.r_[a,b],4))].append((side,fall,i,a,b))
    segments=[]
    for edge,dual in edges.items():
        if len(dual)!=2 or dual[0][0]==dual[1][0]:continue
        dual=sorted(dual,key=lambda r:r[0])
        a,b=dual[0][-2:];neg=dual[0][1];pos=dual[1][1]
        segments.append([a,b,neg,pos])
    # Merge unbroken lines across triangulation vertices with the same pitch.
    more=True
    while more:
        more=False
        for i,(a,b,u,v) in enumerate(segments):
            for j,(c,d,x,y) in enumerate(segments):
                if i==j or max(abs(u-x),abs(v-y))>.003 or length(b-c)>.003:continue
                if unit(b-a)@unit(d-c)<.999999:continue
                segments[i]=[a,d,u,v];segments.pop(j);more=True;break
            if more:break
    ans=[]
    floor=Surface(g)
    for a,b,u,v in segments:
        L=float(length((b-a)[:2]))
        if L<1.8:continue
        normals=left(unit((b-a)[:2]))
        stations=a[None]+(b-a)[None]*np.linspace(.2/L,1-.2/L,max(8,int(L/.125)))[:,None]
        ok=np.ones(len(stations),bool)
        for d in [-.16,-.048,0,.048,.16]:
            h,_=floor.sample(stations[:,:2]+d*normals)
            ok &= np.abs(h-stations[:,2]+abs(d)*(u if d<0 else v))<.012
        if ok.mean()<.67:continue
        ans.append(dict(a=a,b=b,slopes=[u,v],length=L,supported=float(ok.mean())))
    return ans
def rect(q,seg):
    rec=load(q/'ortho.json')
    need(rec['primary']==digest(q/'primary.json'),'stale photo')
    for k,sha in rec['products'].items():need(digest(q/k)==sha,'ortho drift')
    with np.load(q/'surface.npz') as s:R=s['R'];lo=s['lo'];step=float(s['step'])
    a=np.array(seg['a']);b=np.array(seg['b'])
    t=np.linspace(0.,1.,max(65,round(seg['length']*48)))
    p=a[:2]+t[:,None]*(b-a)[:2]
    m=np.linspace(-1,1,97)
    xy=(p[None,:,:]+left(unit((b-a)[:2]))[None,None,:]*m[:,None,None])
    xy=(((xy@R)-lo)/step).astype('f')
    images=[]
    for name in ('survey','parallax'):
        raw=cv2.imread(str(q/(name+'.png')))
        images.append(cv2.remap(raw,xy,None,cv2.INTER_LINEAR))
    return images,xy
def census(label):
    out,seal=read_release(label);summary=Counter();records={}
    dst=D/'crest'/label;dst.mkdir(exist_ok=True,parents=True)
    strips=[]
    for idx,k in enumerate(seal['keys']):
        a,h,parts=read_assembly(out,seal,k)
        segs=ridges(h);records[k]=segs
        if segs:
            if not parts:summary['new']+=1
            summary['keys']+=1;summary['segments']+=len(segs)
            summary[k.split('/')[0]]+=1
            for j,seg in enumerate(segs):
                l=seg['length'];p=np.array(seg['a']);q=np.array(seg['b']);N=left(unit((q-p)[:2]))
                rect0=sh.LineString([p[:2],q[:2]]).buffer(.23,cap_style='flat')
                block=[]
                for o in parts:
                    pts=np.vstack([vertices(pt)for pt in o['parts']])
                    if sh.intersects(rect0,sh.convex_hull(sh.multipoints(pts[:,:2]))):block.append(o['id'])
                seg['block']=block
                if block:summary['blocked']+=1
                if not parts:seg['first']=True
                images,_=rect(DATA/k,seg)
                pic=np.vstack(images)
                pic=cv2.resize(pic,(472,122),interpolation=cv2.INTER_AREA)
                pic=cv2.copyMakeBorder(pic,0,22,6,6,cv2.BORDER_CONSTANT,value=(45,45,45))
                for y in [30,91]:
                    for x in [0,478]:cv2.line(pic,(x,y),(x+5,y),(0,218,244),1)
                caption=f"{k[:2]}/{k[-4:]} {j}   {l:.1f}m   "+('held 'if block else 'clear ')+('host-only'if not parts else '')
                cv2.putText(pic,caption,(4,139),cv2.FONT_HERSHEY_SIMPLEX,.52,(235,240,240),1,cv2.LINE_AA);strips.append(pic)
        if (idx+1)%30==0:print(now(),idx+1,summary,flush=True)
    for i in range(0,len(strips),18):
        chunk=strips[i:i+18]
        while len(chunk)%3:chunk.append(np.zeros_like(strips[0]))
        pic=np.vstack([np.hstack(chunk[j:j+3])for j in range(0,len(chunk),3)])
        need(cv2.imwrite(str(dst/f'montage{i//18}.jpg'),pic),'census display')
    write(dst/'census.json',dict(release=digest(out/'locked.json'),summary=summary,rows=records))
    print(summary)
if __name__=='__main__':census(sys.argv[1])
