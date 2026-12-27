"""Calibrated multi-view support only. Proposals are not annotations or survey truth."""
import json,hashlib,zlib,base64,math
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import cv2
from core import load,save,sites,P,sha,req
from observations import geometry,depth
from rtmodel import readmesh
from scipy.spatial import cKDTree
cv2.setNumThreads(1)
F=Path(__file__).resolve().parent
ST=F.parents[1]

class Scene:
    def __init__(self,site):
        req(site in sites,'unknown site');self.site=site
        self.rt=ST/'integrated'/site/'rt';self.m=load(self.rt/'manifest.json')
        req(self.m['site']==site,'rt site mismatch')
        src=ST/'terrain/out_v2'/site;expected=load(src/'audit.json')['source_sha256']
        self.bound=False
        for folder in [P/'terrain/final4h',P/'revision2/terrain']:
            p=folder/'sample'/(site+'.npz')
            if not p.exists():continue
            with np.load(p,allow_pickle=False) as a:
                if str(a['terrain_sha'])!=expected:continue
                req(a['step']==.5,'incorrect resolution')
                self.bound=True;self.origin=a['bounds'][:2];self.z=a['corners'].mean(axis=2)
                self.src=a['e'];self.ground_sha=expected
                self.mat=a['m'];self.materials=a['materials'].tolist();break
        req(self.bound,'unbound support grid')
        self.h,self.w=self.z.shape
        self.blocked=np.zeros((self.h*2,self.w*2),np.uint8)
        for o in self.m['objects']:
            if o['kind'] in ('terrain','canopy','shrub'):continue
            if o['kind']=='building':
                v,f=readmesh(self.rt/o['mesh']);xy=np.rint((v[:,:2]-self.origin)*4).astype('i4')
                for tri in xy[f]:cv2.fillConvexPoly(self.blocked,tri,1)
            else:
                b=np.asarray(o['bbox_m'])[:,:2]
                lo,hi=np.rint((b-self.origin)*4).astype('i4');cv2.rectangle(self.blocked,lo,hi,1,-1)
        self.blocked=cv2.dilate(self.blocked,np.ones((3,3),np.uint8))

    def ground(self,xy):
        i=(2*(np.asarray(xy)-self.origin)).astype(int)
        return self.z[np.clip(i[...,1],0,self.h-1),np.clip(i[...,0],0,self.w-1)]

    def valid(self,xy):
        ix,iy=(np.asarray(xy)-self.origin)*2
        if not (0<=ix<self.w and 0<=iy<self.h):return False
        x,y=int(ix),int(iy)
        return bool(self.src[y,x]<2 and self.materials[self.mat[y,x]]!='water' and not self.blocked[int(2*iy),int(2*ix)])


def rays(c,uv):
    return np.column_stack([uv,np.ones(len(uv))])@np.linalg.inv(c['K']).T@c['R']

def pole(c,uv,ground):
    d=rays(c,uv);center=c['C']
    if len(d)<12 or d[:,2].max()>-.15:return None
    slopes=d[:,:2]/(-d[:,2:]);radius=np.linalg.norm(slopes,axis=1)
    near,far=np.quantile(radius,[.012,.988]);spread=far-near
    if near<.18 or spread<.008:return None
    q=(radius-near)/spread
    lower=(q<.67)&(q>=0)
    if lower.sum()<6 or len(np.unique(np.floor(q[(q>=0)&(q<1)]*9)))<8:return None
    axis=np.median(slopes[lower],axis=0);axis/=np.linalg.norm(axis)
    across=np.array([-axis[1],axis[0]])
    g=float(ground(center[:2]))
    for _ in range(3):
        xy=center[:2]+(center[2]-g)*near*axis;g=float(ground(xy))
    hh=center[2]-g;length=hh*spread;h=length/far
    lateral=(slopes@across)*hh
    width=np.quantile(abs(lateral[lower]),.85)*2
    if not 2.25<h<17.5 or width>.85 or width>length*.29:return None
    top_shift=float(np.median(lateral[q>.86]))
    return dict(xy=xy,height=float(h),width=float(width),perp=across,top_shift=top_shift,
                view=(center-np.r_[xy,g])/np.linalg.norm(center-np.r_[xy,g]))


# physical support envelopes, not class labels: require elevated depth inside a mask.
ENVELOPES={2:(2.8,55,.55,3.1,.8),3:(1.3,10,1.05,4.8,1.25),4:(.83,2.8,.32,1.28,1.01),5:(1.1,3.15,.35,1.45,2.2)}
def low(c,uv,dz,ground,k):
    lo,hi,minh,maxh,maxw=ENVELOPES[k]
    pts=rays(c,uv)*dz[:,None]+c['C']
    valid=np.isfinite(pts).all(axis=1)&(dz>1)
    if valid.sum()<18:return None
    pts=pts[valid];h=pts[:,2]-ground(pts[:,:2]);ok=(h>.23)&(h<maxh+.3)
    if ok.sum()<max(14,len(pts)*.18) or (h>maxh+.3).mean()>.12:return None
    xy=pts[ok,:2];height=float(np.quantile(h[ok],.933))
    if not minh<=height<=maxh:return None
    axis=np.linalg.eigh(np.cov(xy.T))[1][:,1]
    if axis[np.argmax(abs(axis))]<0:axis=-axis
    perp=np.array([-axis[1],axis[0]])
    u=xy@axis;v=xy@perp;v0=float(np.median(v))
    width=float(np.quantile(abs(v-v0),.85)*2)
    u0,u1=np.quantile(u,[.018,.982]);length=float(u1-u0)
    if not lo<length<hi or width>maxw or (k==2 and width>length*.22):return None
    bins=np.unique(np.floor((u-u0)*9/length));coverage=int(((bins>=0)&(bins<9)).sum())
    if coverage<7:return None
    center=axis*(u0+u1)/2+perp*v0;vec=c['C']-np.r_[center,ground(center)]
    return dict(xy=center,axis=axis,height=height,length=length,width=width,depth_points=int(ok.sum()),
                vertical_spread=float(np.ptp(np.quantile(h[ok],[.12,.925]))),view=vec/np.linalg.norm(vec))


def pixels(m):
    x,y,X,Y=m['bounds'];n=int((X-x)*(Y-y))
    raw=np.frombuffer(zlib.decompress(base64.b64decode(m['bits'])),'u1')
    mask=np.unpackbits(raw,count=n).reshape(Y-y,X-x)
    req(mask.sum()==m['pixels'],'invalid mask')
    jj,ii=np.nonzero(mask);step=max(1,len(ii)//3000)
    return np.c_[ii[::step]+x,jj[::step]+y]


def proposals(c,frame,ground,D):
    req(frame['role']==c['role']=='modeling' and all(frame[k]==c[k] for k in ['name','shape','sequence']),'camera mismatch')
    ledger=[];kept=[]
    for ix,m in sorted(enumerate(frame['instances']),key=lambda kv:-kv[1]['score']):
        k=m['k'];x,y,X,Y=m['bounds'];l,t,r,b=frame['tiles'][m['tid']]
        info=dict(index=ix,k=k,score=m['score'],name=c['name'],sequence=c['sequence'],tid=m['tid'],bounds=m['bounds'])
        ledger.append(info)
        if min(x-l,y-t,r-X,b-Y)<2 and k!=2:
            info['reason']='crop_edge';continue
        if m['score']<(.23 if k<2 else .27):info['reason']='low_confidence';continue
        uv=pixels(m)
        if k<2:
            p=pole(c,uv+.5,ground)
        else:
            p=low(c,uv+.5,np.asarray(D[uv[:,1],uv[:,0]],float),ground,k)
        if p is None:info['reason']='unresolved_vertical' if k<2 else 'insufficient_compact_elevated_depth';continue
        duplicate=next((v for v in kept if (v['k']==k or max(v['k'],k)<2) and np.linalg.norm(v['xy']-p['xy'])<(.52 if k<2 else .6)),None)
        if duplicate is not None:
            info.update(reason='duplicate_view_detection',winner=duplicate['index']);continue
        kept.append(dict(p,**info,source_sha=frame['sha256']))
        info['reason']='proposal'
    return kept,ledger


KINDS=['lamp','pole','fence','gate','bench','picnic_table']

def compatible(a,b):
    k=a['k']; delta=b['xy']-a['xy']
    if b['k']!=k and max(b['k'],k)>1:return False
    if abs(a['height']-b['height'])>max(.28,.37*max(a['height'],b['height'])):return False
    if k<2:return np.linalg.norm(delta)<.83
    if abs(a['axis']@b['axis'])<(.987 if k==2 else .91):return False
    if k==2:
        axis=a['axis']
        return abs(delta@axis)<.5*(a['length']+b['length'])-2.2 and abs(delta@[-axis[1],axis[0]])<.4
    return np.linalg.norm(delta)<(.74 if k==3 else .46) and abs(a['length']-b['length'])<.38*max(a['length'],b['length'])


def consensus(supports):
    scores=[p['score'] for p in supports];n=len(supports)
    if n<2:return None,'single_view'
    views=np.array([p['view'] for p in supports]);separation=float(np.rad2deg(np.arccos(np.clip(np.min(views@views.T),-1.,1.))))
    if separation<6:return None,'parallel_views'
    votes=Counter()
    for p in supports:votes[p['k']]+=p['score']
    k=max(votes,key=votes.get)
    if max(scores)<(.37 if k<2 else .42) or (n==2 and (np.mean(scores)<(.405 if k<2 else .5) or separation<9)):
        return None,'confidence_or_baseline'
    if k>=3 and (n<3 or max(scores)<.54):return None,'needs_stronger_furniture_or_gate'
    coords=np.array([p['xy'] for p in supports]);xy=np.median(coords,axis=0);h=float(np.median([p['height'] for p in supports]))
    item=dict(k=k,kind=KINDS[k],height=h,supports=supports,angle_deg=separation)
    if k>=2:
        axes=np.array([p['axis'] for p in supports]);axis=np.linalg.eigh(axes.T@axes)[1][:,1]
        normal=np.array([-axis[1],axis[0]])
        lengths=np.array([p['length'] for p in supports]);length=float(np.median(lengths))
        if k==2:
            lo=np.max(coords@axis-lengths/2);hi=np.min(coords@axis+lengths/2)
            if hi-lo<2.4:return None,'short_overlap'
            length=float(hi-lo);xy=xy+axis*((lo+hi)/2-xy@axis)
            if max(p['vertical_spread'] for p in supports)<.16:return None,'flat_line'
        item.update(length=length,axis=axis,width=float(np.median([p['width'] for p in supports])))
    else:
        # A branch direction is only identifiable if multiple camera normals constrain it.
        normals=np.array([p['perp'] for p in supports]);offsets=np.array([p['top_shift'] for p in supports])
        arm=np.linalg.lstsq(normals,offsets,rcond=.12)[0];ln=np.linalg.norm(arm)
        item.update(axis=arm/ln if ln>.15 else normals[0],direction_constrained=bool(ln>.15 and np.linalg.matrix_rank(normals)==2))
    distances=abs((coords-xy)@normal) if k==2 else np.linalg.norm(coords-xy,axis=1)
    residual=float(np.sqrt(np.mean(distances**2)))
    if residual>(.34 if k<2 else .26):return None,'xy_spread'
    item.update(xy=xy,residual_m=residual,peak_score=max(scores))
    return item,None


def fuse(rows):
    if not rows:return [],[]
    rows=sorted(rows,key=lambda a:(-a['score'],a['sequence'],a['index']))
    tree=cKDTree([p['xy'] for p in rows]);used=set();passed=[];bad=[]
    for i,p in enumerate(rows):
        if i in used:continue
        origins={p['name']};ids=[i]
        for j in sorted(tree.query_ball_point(p['xy'],.5*p['length']+12 if p['k']==2 else .86)):
            q=rows[j]
            if j in used or q['name'] in origins or not compatible(p,q):continue
            origins.add(q['name']);ids.append(j)
        item,reason=consensus([rows[j] for j in ids])
        if item:
            used.update(ids);passed.append(item)
        else:
            bad.append(dict(name=p['name'],index=p['index'],k=p['k'],reason=reason,xy=p['xy']))
            used.add(i)
    return passed,bad


def ingest(src,out,allow_probe=False):
    from intake import frame
    from detect import WEIGHT,PROMPTS
    meta=load(src.with_suffix('.ok'));incoming=load(F/'inputs'/(src.stem+'.receipt'))
    req(meta['input']==incoming and sha(src)==meta['sha256'] and meta['weights']==WEIGHT and meta['prompts']==PROMPTS,'unbound masks')
    if not allow_probe:
        req(meta['frames']==incoming['frames'] and meta['code']==sha(F/'detect.py'),'partial or stale batch')
    rows=[json.loads(t) for t in src.read_bytes().splitlines()]
    req(len(rows)==meta['frames']==len({r['key'] for r in rows}) and all(r['site'] in sites and r['role']=='modeling' for r in rows),'invalid roster')
    summary={}
    for site in sites:
        subset=[r for r in rows if r['site']==site]
        if not subset:continue
        sc=Scene(site);cams=geometry(site);accepted=[];all_rows=[]
        for raw in subset:
            c=cams[raw['sequence']];source=frame(site,c)
            req(all(source[k]==raw[k] for k in source if k!='photo'),'wrong registered image')
            D=depth(c) if any(m['k']>=2 for m in raw['instances']) else None
            pts,ledger=proposals(c,raw,sc.ground,D)
            for p in pts:
                if sc.valid(p['xy']):accepted.append(p)
                else:next(m for m in ledger if m['index']==p['index'])['reason']='outside_water_or_occupied'
            all_rows.extend(ledger)
        metrics=dict(frames=len(subset),masks=len(all_rows),candidates=len(accepted),classes=Counter(KINDS[r['k']] for r in accepted),
                     reasons=Counter(r['reason'] for r in all_rows),mask_sha=meta['sha256'],ground_sha=sc.ground_sha,code=sha(__file__))
        save(out/site/'ledger.json',dict(stats=metrics,ledger=all_rows,candidates=accepted));summary[site]=metrics
        print(site,metrics['frames'],metrics['masks'],dict(metrics['classes']),flush=True)
    save(out/'totals.json',summary)
    return summary

if __name__=='__main__':
    import sys
    for part in sys.argv[1:]:ingest(F/'pred'/(part+'.jsonl'),F/'estimates'/part)
