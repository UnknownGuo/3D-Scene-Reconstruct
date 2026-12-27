"""Full-size comparisons on identical, valid, development-only depth samples. No test imagery."""
from foundation import *
import ctypes as ct
import views,cv2
from geomcheck import verify
cv2.setNumThreads(1)
raster=ct.CDLL(str(ROOT/'depth.so')).raster
raster.argtypes=[ct.c_int]*3+[ct.c_void_p]*4
raster.restype=None
def render(cam,v,f):
    h,w=cam['shape'];uv,dist=views.project(cam,v)
    pt=np.ascontiguousarray(np.c_[uv,dist],dtype='d')
    F=np.ascontiguousarray(f,'i');out=np.full((h,w),np.inf,dtype='f');ids=np.full((h,w),-1,dtype='i')
    raster(w,h,len(f),*[ct.c_void_p(d.ctypes.data) for d in [pt,F,out,ids]])
    return out,ids
def model(folder,case,extra=False,preview=False):
    folder=Path(folder);db=load(folder/'readback.json');A=np.load(folder/'readback.npz')
    k=case['target'];sel=[k+('.wall' if preview else '.core'),k+'.roof']
    if extra and k+'.outline.roof' in db:sel=[k+'.outline.wall',k+'.outline.roof']
    elif extra:sel.extend([o for o,d in db.items() if o.startswith(k+'.hypothesis.')])
    v=[];f=[];col=[];tag=[];n=0
    for key in sel:
        u=world(A[key+'_v'],db[key]['M']);g=A[key+'_f'];v.append(u);f.append(g+n);n+=len(u)
        col.append(A[key+'_mat']);tag.append(A.get(key+'_segment',np.full(len(g),-1)))
    return np.vstack(v),np.vstack(f),np.concatenate(col),np.concatenate(tag)
def set_models(c):
    if Path('legacy.npz').is_file():
        A=np.load('legacy.npz')
        old=(A['v'],A['f'],np.zeros(len(A['f']),'i'),np.zeros(len(A['f']),'i'))
    else:old=None
    models={'coarse':model(src(c['coarse']),c)}
    if old:models['facets']=old
    models['main']=model('.',c)
    if load('fit.json').get('optional'):models['enabled']=model('.',c,True)
    if load('fit.json').get('boundary_alternative'):models['boundary']=model('.',c,True)
    return models
def rays(c,cam):
    # Fixed samples, independent of all candidate elevations and ray hits. Report misses in denominator.
    P=sh.from_geojson(c['roof']);h,w=cam['shape'];Z=cam['z']
    y,x=np.nonzero((Z>0)&np.isfinite(Z))
    z=Z[y,x]
    xyz=(np.c_[x+.5,y+.5,np.ones(len(x))]@np.linalg.inv(cam['K']).T*z[:,None])@cam['R']+cam['C']
    m=sh.contains_xy(P,xyz[:,0],xyz[:,1])&(xyz[:,2]>c['base']+1.65)
    inner=sh.contains_xy(P.buffer(-.25),xyz[:,0],xyz[:,1])&m
    return y[m],x[m],z[m],inner[m]
def measures(err):
    ok=np.isfinite(err);n=len(err);valid=int(ok.sum())
    return dict(n=n,hits=valid,missing=n-valid,within30=int((err<=.3).sum()),within50=int((err<=.5).sum()),within80=int((err<=.8).sum()),
        hit_median=np.median(err[ok]) if valid else None,hit_p90=np.percentile(err[ok],90) if valid else None)
def main():
    c,j,A=runtime();models=set_models(c);output=[]
    for frame in load('frames.json')['frames']:
        cam,_=views.read(frame);y,x,z,inside=rays(c,cam);row=dict(name=frame['id'],role=frame['role'],n=len(x),scores={})
        for name,(v,f,col,tag) in models.items():
            depth,ids=render(cam,v,f)
            e=abs(depth[y,x]-z)
            row['scores'][name]=dict(**measures(e),inner=measures(e[inside]))
        output.append(row)
    summary={}
    for role in ['primary','review']:
        summary[role]={}
        for key in models:
            sub=[r['scores'][key] for r in output if r['role']==role]
            if not sub:continue
            q={t:sum(v[t] for v in sub) for t in ('n','hits','missing','within30','within50','within80')}
            q['nframes']=len(sub)
            for a in [30,50,80]:q['pct'+str(a)]=100*q['within'+str(a)]/max(1,q['n'])
            summary[role][key]=q
            print(role,key,q['n'],'missing',q['missing'],'within30/50/80',[round(q['pct'+str(a)],2) for a in [30,50,80]])
    save('depth.json',dict(summary=summary,frames=output,definition='frozen MVS Z at every pixel whose backprojection is inside the original roof footprint and above nominal base+1.65m. First hit of target only. Missing is failure in all threshold ratios. Upstream MVS includes both splits.'))
if __name__=='__main__':main()
