"""Hash-bound registered views, on demand. Each camera contributes its original z samples and misses."""
from foundation import *
from functools import lru_cache
from PIL import Image
import views,cv2
from pixelcheck import render,rays,measures
from collections import Counter
class Cameras:
    def __init__(self):
        self.j=load('job.json');self.s=self.j['id'];self.index={q['name']:i for i,q in enumerate(self.j['frames'])}
        geom=load(src(self.j['geometry']))['frames']
        self.cams={}
        for f in geom:
            R=np.array(f['R']);K=np.array(f['K']);C=np.array(f['center'])-self.j['offset'];t=np.array(f['t'])+R@self.j['offset']
            need(np.max(abs(R@C+t))<1.e-4,'extrinsic mismatch')
            self.cams[f['name']]=dict(C=C,R=R,t=t,K=K,shape=f['shape'])
        need(set(self.index)==set(self.cams) and len(geom)==len(self.index),'frame mapping')
        b=P/'runs'/self.s
        if (b/'rc5-dev'/'dev_input.json').is_file():
            self.rgb=b/'t06_r1'/('from5090' if (b/'t06_r1/from5090/images').exists()else 'dense')/'images'
            self.hash=load(b/'rc5-dev/dev_input.json')['dense']
        else:
            b=P/'outdoor/jobs'/self.s/'first';self.rgb=b/'mvs/images'
            self.hash=load(b/'undistorted.json')['images']
        need(load('scene.json')['binding']['modeling_only'],'registered modeling split')
        self.receipts={}
    @lru_cache(maxsize=24)
    def depth(self,n):
        from scene import depth
        q=self.j['frames'][self.index[n]];need(q['role']=='modeling' and q['name']==n,'invalid access')
        path=src(q['depth']);sha=self.j['files'][q['depth']];need(digest(path)==sha,'depth checksum '+n)
        z=depth(path);need(tuple(z.shape)==tuple(self.cams[n]['shape']),'depth resolution')
        self.receipts.setdefault(n,{})['depth']=sha
        return z
    @lru_cache(maxsize=12)
    def image(self,n):
        q=self.j['frames'][self.index[n]]
        need(q['role']=='modeling' and q['name']==n and n==Path(n).name,'unlisted image')
        path=self.rgb/n
        need(n in self.hash and digest(path)==self.hash[n],'unregistered image '+n)
        self.receipts.setdefault(n,{})['image']=self.hash[n]
        with Image.open(path)as im:arr=np.asarray(im.convert('RGB'))[:,:,::-1].copy()
        need(arr.shape[:2]==tuple(self.cams[n]['shape']),'image resolution')
        return arr
    def read(self,r):
        x,y,X,Y=r['crop'];n=r['raw']
        h,w=self.cams[n]['shape'];need(0<=x<X<=w and 0<=y<Y<=h,'invalid crop')
        a=self.cams[n].copy();a['K']=a['K'].copy();a['K'][:2,2]-=[x,y]
        a.update(shape=(Y-y,X-x),z=self.depth(n)[y:Y,x:X])
        return a,self.image(n)[y:Y,x:X] if self.need_rgb else None
    def rows(self,c):
        self.need_rgb=False
        if c.get('pilot'):
            ref=ROOT/'runs'/c['pilot']
            rows=load(ref/'frames.json')['frames']
            need(load(ref/'case.json')['job_lock']==self.j['lock_sha256'],'pilot job lock')
            for r in rows:
                n=r['raw'];need(r['index']==self.index[n] and self.hash[n]==r['sha']and r['depth']==self.j['files'][self.j['frames'][r['index']]['depth']],'registered reference')
        else:
            picked=views.auto_pick(c,self.cams,self.index)
            rows=[dict(raw=q['name'],id=Path(q['name']).stem,crop=clean(q['crop']),role=role,index=self.index[q['name']])for role,v in picked.items()for q in v]
        need(len(rows)==len(set(r['raw']for r in rows)),'duplicate image')
        return [dict(r,_reader=self.read)for r in rows]
def collapse(items):
    result={}
    for role in ('primary','review'):
        group=[r for r in items if r['role']==role];result[role]={}
        if not group:continue
        for key in group[0]['scores']:
            q={x:sum(r['scores'][key][x]for r in group)for x in ('n','hits','missing','within30','within50','within80')}
            q.update(nframes=len(group),nonempty=sum(r['n']>0 for r in group))
            for h in [30,50,80]:
                q['pct'+str(h)]=100*q['within'+str(h)]/max(1,q['n'])
            result[role][key]=q
    return result
def sample_views(c,models,rows,folder):
    reports=[]
    for r in rows:
        cam,_=views.read(r)
        y,x,z,inner=rays(c,cam)
        scores={}
        for key,(v,f) in models.items():
            dist,ids=render(cam,v,f);err=abs(dist[y,x]-z)
            scores[key]=measures(err)
        reports.append(dict(name=r['raw'],role=r['role'],index=r['index'],crop=r['crop'],n=len(z),scores=scores))
    out=collapse(reports)
    save(folder/'views.json',dict(frames=reports,summary=out,scope='Same candidate-independent original XY roof region, base + 1.65m, all valid depths. Misses count against every threshold. Development only.'))
    return out
def fuse(parts):
    v=[];f=[];n=0
    for x,y in parts:v.append(x);f.append(y+n);n+=len(x)
    return np.vstack(v),np.vstack(f)
def old_parts(old,k):
    from audit import part
    return fuse([part(old,k+suffix)for suffix in ('.core','.roof')])
def trial_parts(a,body='core'):
    return fuse([(a[u+'_v'],a[u+'_f'])for u in (body,'roof')])
