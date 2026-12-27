"""Modeling-only scan of exposed top perimeter. Estimate repeated MVS height profiles.
No selected photo, score or measurement from the comparison pass is used.
"""
from ownership4 import read_release,read_assembly,write
from registry4 import *
from physical4 import Surface,vertices
from rays4 import length,unit,left,corners
import shapely as sh
from shapely.geometry.polygon import orient
import warnings
import numpy as np
import cv2
cv2.setNumThreads(1)
def top(g):
    polygons=sh.polygons(g.host['v'][g.host['f']][:,:,:2])
    tri=g.host['v'][g.host['f']]
    n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    return sh.union_all(polygons[n[:,2]>1e-7],grid_size=.0001)
def edges(g):
    footprint=top(g)
    for poly in sh.get_parts(footprint):
        if poly.geom_type!='Polygon' or poly.area<8:continue
        bound=np.array(orient(poly.simplify(.065),sign=1.).exterior.coords)
        for a,b in zip(bound,bound[1:]):
            L=length(b-a)
            if L<3.05:continue
            yield a,unit(b-a),float(L)
def intervals(valid):
    return np.where(np.diff(np.r_[False,valid,False]))[0].reshape(-1,2)
def whole_height(trail,raw_height):
    t=trail[:,None]
    within=np.isfinite(raw_height)
    dz=raw_height-t
    ok=within&(np.abs(dz)<.085)
    return ok.mean(1)
def flat_rails(g):
    for a,u,L in edges(g):
        # Sample the top, not a roof bounding box. Split profiles at real steps or gaps.
        n=left(u);x=np.linspace(.145,L-.145,1+int(L/.125))
        y=np.array([.061,.11,.18,.28,.38,.52,.72,1.,1.17])
        p=a+u*x[:,None,None]+n*y[:,None]
        hz,idx=g.sample(p.reshape(-1,2));h=hz.reshape(p.shape[:2])
        flat=np.zeros_like(idx,dtype=bool);ix=idx>=0
        flat[ix]=g.n[idx[ix],2]>.9973
        ok=(flat.reshape(h.shape)[:,:7].sum(1)>=6)&np.isfinite(h[:,2])
        states=np.round(h[:,2],3)
        # Gaps and changes in height must start a new segment.
        cuts=np.where((abs(np.diff(states))>.06)|np.diff(ok))[0]+1
        for xx in np.split(np.arange(len(x)),cuts):
            if not ok[xx[0]]or len(xx)<19:continue
            sub=h[xx]
            if np.ptp(sub[:,2])>.145:continue
            if np.mean(whole_height(sub[:,2],sub))<.80:continue
            A=a+u*x[xx[0]];span=x[xx[-1]]-x[xx[0]];z=float(np.median(sub[:,2]))
            if span<2.72:continue
            yield dict(a=A,u=u,length=span,z=z)
def content(q,a):
    track=load(q/'input_lock.json')
    need(a['inputs']['input_lock.json']==digest(q/'input_lock.json'),'source list')
    for name in ['surface.npz','roof.png','source.json']:
        need(track['files'][name]==digest(q/name),'changed orthomosaic')
    source=load(q/'source.json')
    need(source['role']=='modeling'and source['binding']['modeling_only'],'modeling inputs only')
    ids={f['i']for f in source['framebook']if f['role']=='primary'and views.get_role(f['name'])=='primary'and f['name']in source['receipts']}
    with np.load(q/'surface.npz')as f:obs={k:f[k]for k in ['step','R','lo','Z','depth','counts','chosen']}
    need(set(np.unique(obs['chosen']))<=ids|{-1},'orthomosaic frame not primary')
    obs['gray']=cv2.imread(str(q/'roof.png'),0)
    return obs
def profiles(rail,d):
    a,u,z,L=rail['a'],rail['u'],rail['z'],rail['length'];v=left(u)
    s=np.arange(.055,L-.036,max(.065,L/650))
    t=np.arange(0,1.99,.04)
    p=a+np.outer(s,u)[:,None]+np.outer(t,v)[None,:]
    xy=np.rint((p@d['R']-d['lo'])/d['step']).astype(int)
    x,y=xy.transpose(2,0,1);h,w=d['Z'].shape
    valid=(x>=0)&(x<w)&(y>=0)&(y<h)
    x=x.clip(0,w-1);y=y.clip(0,h-1)
    valid &= d['counts'][y,x]>=2
    raw=np.where(valid,d['depth'][y,x]-z,np.nan)
    raw[(raw>2.)|(raw< -1.6)]=np.nan
    grey=np.where(d['chosen'][y,x]>=0,d['gray'][y,x],np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        core=np.nanmedian(raw[:,26:],axis=1)
        level=np.nanmedian(raw,axis=0)
        inner=np.nanmedian(raw[:,25:])
        colors=np.nanmedian(grey,axis=0)
        highs=np.nanmax(raw[:,1:16],axis=1)
        crest=np.nanpercentile(highs,[20,50,80])
        delta=np.nanpercentile(highs-core,[25,50,75])
        line=np.nanmax(level[:17])
        change=np.nanmax(abs(colors[:17]-np.nanmedian(colors[26:])))
        best=np.argmax(np.nan_to_num(level[:17],nan=-9))
    def encode(v):return np.round(np.where(np.isfinite(v),v,-9.),3).tolist()
    support=np.isfinite(highs)&np.isfinite(core)
    stable=support&(highs-core>.105)&(highs>.073)
    # Broad scouting threshold only. Final geometry requires multi-view alignment.
    proposed=bool(np.mean(stable)>.24 and np.sum(stable)*s[0]*1.15>1.19 and line>.045 and line-inner>.05)
    return dict(proposed=proposed,extent=encode([line,inner,change,t[best]]),support=float(np.mean(support)),persistent=float(np.mean(stable)),
            crest=encode(crest),delta=encode(delta),profile=encode(level),tones=encode(colors))
def scan(label):
    src,seal=read_release(label);d=D/'perimeter'/label;d.mkdir(exist_ok=True,parents=True)
    ident=digest(src/'locked.json')
    ready=load(src/'verified.json');need(ready['lock']==ident,'require verified input')
    rows={};counts=Counter();code=digest(Path(__file__))
    for i,(key,entry)in enumerate(seal['keys'].items()):
        path=d/key/'scan.json'
        if path.is_file():
            data=load(path);need(data['assembly']==entry['assembly']and data['code']==code,'old scan')
        else:
            m,h,objects=read_assembly(src,seal,key);g=Surface(h)
            segs=list(flat_rails(g));obj=content(DATA/key,m)if segs else None
            for j,b in enumerate(segs):b.update(seq=j,**profiles(b,obj))
            data=dict(assembly=entry['assembly'],key=key,code=code,prior=len(objects),rows=segs)
            write(path,data)
        rows[key]=digest(path)
        proposed=sum(r['proposed'] for r in data['rows'])
        counts.update(anchors=len(data['rows']),eligible=int(len(data['rows'])>0),suggested=proposed,buildings=int(proposed>0),
                prior_empty=int(not data['prior'] and proposed>0))
        if (i+1)%20==0 or proposed:print(now(),i+1,key,len(data['rows']),proposed,flush=True)
    report=dict(source=ident,rows=rows,counts=counts,code=code)
    write(d/'survey.json',report);print('PERIMETER SURVEY',counts,flush=True)
if __name__=='__main__':scan(sys.argv[1])
