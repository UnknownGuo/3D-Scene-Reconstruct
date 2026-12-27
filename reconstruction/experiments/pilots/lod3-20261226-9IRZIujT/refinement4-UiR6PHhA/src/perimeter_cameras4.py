"""Registered multi-view strips of the upper edge, with local MVS points per camera.
The reference plane is only a chart. Candidate band elevations are optimized in metres.
"""
from parapet4 import *
from chips4 import choose,extract
def relevant(r):
    q=r['crest']
    return r['proposed'] and .11<q[1]<1.49 and r['delta'][1]>.119 and q[2]-q[0]<.91 and r['support']>.475 and r['persistent']>.40 and r['extent'][1]>-1.
def chart(r):
    a,u=np.asarray(r['a']),np.asarray(r['u']);t=left(u)
    L=r['length'];h=r['z']+r['crest'][1]
    s=np.linspace(-.64,L+.64,min(750,1+int((L+1.28)/.038)))
    y=np.arange(-.85,1.701,.025)
    points=a+np.outer(s,u)[None]+np.outer(y,t)[:,None]
    xyz=np.dstack([points,np.full(points.shape[:2],h)])
    return xyz,[s[0],y[0]],[(s[1]-s[0]),y[1]-y[0]]
def measure(C,r,grid):
    a,u=np.asarray(r['a']),np.asarray(r['u']);axes=np.stack([u,left(u)]).T
    z0=r['z'];h=r['crest'][1];L=r['length']
    eye=np.r_[(C['C'][:2]-a)@axes,C['C'][2]-z0]
    pixels,ok=extract(C,grid)
    bound=np.stack([np.r_[a+u*x+left(u)*t,z0+z]for x in (-.46,L+.46)for t in (-1.,1.95)for z in (-.94,h+.74)])
    uv,depth=views.project(C,bound);H,W=C['shape']
    x0,y0=np.maximum([0,0],np.floor(uv.min(0)).astype(int)-2);x1,y1=np.minimum([W,H],np.ceil(uv.max(0)).astype(int)+3)
    if min(depth)<1. or x0>=x1 or y0>=y1:return eye,pixels,ok,np.zeros((0,3),'f')
    z=C['z'][y0:y1,x0:x1]
    y,x=np.where(np.isfinite(z)&(z>0))
    p=(np.c_[x+x0+.5,y+y0+.5,np.ones(len(y))]@np.linalg.inv(C['K']).T*z[y,x,None])@C['R']+C['C']
    local=np.c_[(p[:,:2]-a)@axes,p[:,2]-z0]
    use=np.logical_and((local>[-.35,-.82,-.91]).all(1),(local<[L+.35,1.90,h+.7]).all(1))
    cloud=local[use]
    return eye,pixels,ok,cloud[::max(1,int(np.ceil(len(cloud)/38000)))].astype('f')
def pack(path,records):
    eye,pixels,ok,pts=zip(*records)
    pts=np.vstack([np.c_[p,np.full(len(p),i,dtype='f')]for i,p in enumerate(pts)])
    saved=dict(eye=np.stack(eye),pixels=np.stack(pixels),valid=np.stack(ok),points=pts)
    tmp=path.with_suffix('.pending')
    with tmp.open('wb')as f:np.savez_compressed(f,**saved)
    tmp.replace(path);return digest(path)
def capture(label):
    root=D/'perimeter'/label;survey=load(root/'survey.json');src,seal=read_release(label)
    need(survey['source']==digest(src/'locked.json') and survey['code']==digest(SOURCE/'src/parapet4.py')and set(survey['rows'])==set(seal['keys']),'registered edge survey')
    output={};stats=Counter();code=digest(Path(__file__))
    for k,ref in seal['keys'].items():
        f=root/k;source=f/'scan.json';meta=load(source)
        need(digest(source)==survey['rows'][k] and ref['assembly']==meta['assembly'],'scan drift')
        candidates=[r for r in meta['rows']if relevant(r)]
        manifest=f/'strips.json'
        if not candidates:continue
        if manifest.exists():
            obj=load(manifest);need(obj['code']==code and obj['source']==survey['rows'][k]and obj['views'],'old strips')
        else:
            grids=[chart(r)for r in candidates];obs=[[]for r in candidates];frames=[]
            m,g,objects=read_assembly(src,seal,k)
            for row,C in choose(DATA/k,k,m,n=9):
                frames.append(dict(i=row['i'],sha=row['sha'],dir=row['dir']))
                for j,r in enumerate(candidates):obs[j].append(measure(C,r,grids[j][0]))
            obj=dict(key=k,code=code,source=survey['rows'][k],views=frames,records=[])
            for i,r in enumerate(candidates):
                uid='strip_%03d.npz'%r['seq'];grid,offset,step=grids[i]
                obj['records'].append(dict(seq=r['seq'],offset=offset,step=step,file=uid,sha=pack(f/uid,obs[i])))
            write(manifest,obj)
        output[k]=digest(manifest)
        stats.update(buildings=1,rails=len(candidates),frames=len(obj['views']),before_empty=int(not meta['prior']))
        print(now(),stats['buildings'],k,len(candidates),len(obj['views']),flush=True)
    write(root/'strips_index.json',dict(code=code,source=digest(root/'survey.json'),rows=output,stats=stats))
    print('EDGE STRIPS',stats)
if __name__=='__main__':capture(sys.argv[1])
