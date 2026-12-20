"""Candidate selection and same-camera comparisons. Only registered development pictures are available."""
from observation import *
from roof_tools import Body,orient,box,sh,data_subset,toolset,split_lines,solid
from view import *
from functools import lru_cache
def crop_camera(cam,x0,y0,x1,y1):
    R,t,C,K,w,h=cam
    J=K.copy();J[:2,2]-=[x0,y0]
    return R,t,C,J,x1-x0,y1-y0
def local(cam,o):
    R,t,C,K,w,h=cam
    delta=np.r_[o,0.]
    return R,t+R@delta,C-delta,K,w,h
def recover(q,rec):
    key=rec['mesh'];s=np.load(q.root/'assembly/solids.npz')
    offset=np.r_[rec['center'],rec['bottom']]
    return Body(s[key+'v'].astype(float)+offset,s[key+'f'].copy(),'initial',dict(ring=rec['polygon'],base=rec['bottom'],id=rec['id'],source='coarse'))
def potential(q,rec):
    p=sh.from_geojson(rec['polygon'])
    c,R,h=orient(p);top,lo=rec['top'],rec['bottom']
    roof=sh.get_coordinates(p)[:,:2]
    if len(roof)>60:roof=roof[::max(1,len(roof)//40)]
    if len(roof)<3 or np.min(h)<1.25 or p.area<11.5 or top-lo<1.9:return []
    coords=np.vstack([roof,c]);xyz=np.concatenate([np.c_[coords,np.full(len(coords),z)] for z in [top,lo]])
    opt=[]
    for n,cam in q.fs.items():
        f=local(cam,q.o);w,h0=f[-2:]
        mid=xyz[len(coords)-1]
        if f[2][2]<=top+1:continue
        u=camera_xyz(xyz,f)
        u0=u[:len(coords)]
        good=(u0[:,0]>4)&(u0[:,0]<w-4)&(u0[:,1]>4)&(u0[:,1]<h0-4)&(u0[:,2]>.2)
        if not good[-1] or good.mean()<.66:continue
        lo0,hi0=np.min(u[:,:2],0),np.max(u[:,:2],0)
        span=hi0-lo0
        if min(span)<25 or max(span)>1.8*max(w,h0):continue
        up=norm(f[2]-mid);cos=up[2]
        if cos<.28:continue
        pad=max(18,max(span)*.13)
        bounds=np.r_[np.maximum(0,np.floor(lo0-pad)),np.minimum([w,h0],np.ceil(hi0+pad))].astype(int)
        if min(bounds[2:]-bounds[:2])<24:continue
        sr=np.clip(p.area*(f[3][0,0]/u0[-1,2])**2*cos,0,w*h0)
        weight=np.sqrt(sr)*good.mean()**3*(1+.33*(1-cos))*(1 if n in rec.get('frames',[]) else .75)
        opt.append(dict(name=n,score=weight,orientation=up,crop=bounds,roof_in_frame=good.mean(),px=sr))
    return sorted(opt,key=lambda r:(-r['score'],r['name']))
def candidates(q,key=None,limit=6):
    data=load(q.root/'assembly/inventory.json')
    choices=[]
    for r in data:
        if r['cls']!='building' or (key and r['id']!=key):continue
        p=sh.from_geojson(r['polygon']);frac=p.area/p.minimum_rotated_rectangle.area
        score=.8*min(1.,float(r.get('score',.5)))+.7*min(1.,len(r['frames'])/9.)+frac*.85
        score*=np.clip(np.sqrt(p.area)/7.,.65,1.)*min(1,30/np.sqrt(p.area))
        if r.get('clipped'):score*=.3
        if r['status']=='candidate':score*=.47
        if p.area>20000:score*=.3
        choices.append((score,r))
    result=[]
    for score,r in sorted(choices,key=lambda el:-el[0])[:max(18,limit*4)]:
        cameras=potential(q,r)
        if len(cameras)<4:continue
        score*=min(1.,len(cameras)/8)*np.clip(np.sqrt(cameras[0]['px'])/140.,.6,1.2)
        result.append((score,r,cameras))
    result.sort(key=lambda x:(-x[0],x[1]['id']))
    return result[:limit]
def select_views(cams,maximum=24):
    remain=cams.copy();out=[]
    while remain and len(out)<maximum:
        def score(q):
            dist=min((np.linalg.norm(q['orientation']-r['orientation']) for r in out),default=0)
            return q['score']*(.35+min(1.,dist/.58))
        r=max(remain,key=score)
        remain.remove(r);out.append(r)
    # The disjoint images for internal review still contributed to SfM and fused depth.
    review={1,4,8,13,20}
    test=[r for i,r in enumerate(out) if i in review and i<len(out)-1]
    model=[r for i,r in enumerate(out) if i not in review or i>=len(out)-1]
    return model,test
def clip_image(a,size=384):
    h,w=a.shape[:2];scale=(size-6)/max(h,w)
    sw,sh0=max(1,round(w*scale)),max(1,round(h*scale));x=(size-sw)//2;y=(size-sh0)//2
    im=np.full((size,size,3),241,'u1')
    im[y:y+sh0,x:x+sw]=cv2.resize(a,(sw,sh0),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_CUBIC)
    return im
def read_input(q,n):
    path=q.pictures/n
    require(n in q.allowed and sha(path)==q.approved[n],'bad input')
    return np.asarray(Image.open(path).convert('RGB'))
class Evidence:
    def __init__(self,q,r,cams):
        self.q=q;self.rec=r;self.poly=sh.from_geojson(r['polygon'])
        self.initial=recover(q,r);self.model,self.review=select_views(cams)
        require(self.model and self.review and not {t['name'] for t in self.model}&{t['name'] for t in self.review},'missing views')
        self.views={t['name']:t for t in self.model+self.review}
        self.cameras={n:local(q.fs[n],q.o) for n in self.views}
        self.pool={n:self.probe(n) for n in self.views}
    def probe(self,n):
        x,y,X,Y=self.views[n]['crop']
        D=self.q.read_depth(n)[y:Y,x:X].copy()
        pic=read_input(self.q,n)[y:Y,x:X].copy()
        f=crop_camera(self.cameras[n],x,y,X,Y)
        R,t,C,K,w,h=f
        j,i=np.where(D>0);d=D[j,i]
        hit=C+((np.c_[i+.5,j+.5,np.ones(len(i))]@np.linalg.inv(K).T)@R)*d[:,None]
        top,base=self.rec['top'],self.rec['bottom']
        z_ok=(hit[:,2]>max(base+.47*(top-base),top-min(6,max(1.9,(top-base)*.43))))&(hit[:,2]<top+max(3,.18*(top-base)))
        inner=sh.contains_xy(self.poly.buffer(-.22),*hit[:,:2].T)
        near=sh.contains_xy(self.poly.buffer(.85),*hit[:,:2].T)
        target=np.zeros_like(D,bool);target[j[z_ok&inner],i[z_ok&inner]]=True
        other=np.zeros_like(D,bool);other[j[z_ok&near],i[z_ok&near]]=True
        return dict(D=D,pic=pic,cam=f,target=target,outer=other)
    def compare(self,body,group='review'):
        rows=[]
        for item in getattr(self,group):
            n=item['name'];probe=self.pool[n];D=probe['D'];rgb=probe['pic']
            pred,z,idx=paint(body.tri,probe['cam'],uv=body.color_uv,atlas=body.atlas)
            front=(idx>=0)&(D>0)&(D<z-.9)
            fit=probe['target']
            if fit.sum()<45:continue
            covered=idx>=0
            err=np.minimum(2.,abs(z[fit]-D[fit]))
            band=D>0
            common=band&covered&~front
            a=common&probe['outer']
            b=probe['outer']|common
            overlap=a.sum()/max(1,b.sum())
            agreement=(fit&covered&(abs(z-D)<.6)).sum()/max(1,fit.sum())
            l1=abs(pred[fit].astype(float)-rgb[fit]).mean()
            loss=err.mean()+.55*(1-agreement)+.35*(1-overlap)
            rows.append(dict(name=n,rays=fit.sum(),overlap=overlap,loss=loss,depth=stats(err),mean_depth=err.mean(),hit=agreement,mae=l1,front=front.sum()))
        require(rows,'no usable '+group+' roof evidence')
        return dict(views=len(rows),pixels=sum(r['rays'] for r in rows),**{k:float(np.mean([t[k] for t in rows])) for k in ['loss','mean_depth','overlap','hit','mae']},per_view=rows)
    def pair(self,before,after,count=2,size=384,group='review'):
        seq=[]
        for item in getattr(self,group)[:count]:
            p=self.pool[item['name']];f=p['cam']
            row=[clip_image(p['pic'],size)]
            for mesh in [before,after]:
                img,depth,index=paint(mesh.tri,f,uv=mesh.color_uv,atlas=mesh.atlas)
                row.append(clip_image(img,size))
            seq.append(np.hstack(row))
        return np.vstack(seq)
    def inputs(self,count=3,size=384):
        return np.hstack([clip_image(self.pool[x['name']]['pic'],size) for x in self.model[:count]])
def analyze(ev):
    pts=data_subset(ev.q,ev.rec)
    options,failed=toolset(pts,ev.rec)
    s=ev.compare(ev.initial);out={}
    for name,body in options.items():
        try:
            sc=ev.compare(body)
            # Loss and edit guard are independent of the VLM. Complexity surcharge favours a ruled roof if equivalent.
            cost=.032 if name=='facets' else .0
            score=sc['loss']+cost
            init=s['loss']
            accepted=(score<=init-max(.012,init*.035) and sc['hit']>=s['hit']-.04 and sc['overlap']>=s['overlap']-.06)
            out[name]=dict(metrics=sc,score=score,valid=bool(accepted),fit=body.details['fit'])
        except Exception as e:failed[name]=str(e)[:180]
    return dict(original=s,options=out,rejected=failed),options
def prep(q,out,key=None):
    out.mkdir(exist_ok=True,parents=True)
    plan=candidates(q,key)
    summary=[]
    for rank,rec,cams in plan:
        k=rec['id'];entry=dict(id=k,score=rank,area=rec['area'],views=len(cams))
        summary.append(entry)
        try:
            ev=Evidence(q,rec,cams)
            writepic(out/(k+'-input.jpg'),ev.inputs(3,270))
            report,options=analyze(ev);save(out/(k+'-score.json'),report)
            entry.update(old=report['original']['loss'],options={name:round(sc['score'],4) for name,sc in report['options'].items()})
            if entry['options']:
                name=min(entry['options'],key=entry['options'].get)
                writepic(out/(k+'-roof.jpg'),ev.pair(ev.initial,options[name],2,270))
        except Exception as exc:
            import traceback
            traceback.print_exc();entry['error']=str(exc)[:180]
        log(entry)
    save(out/'choice.json',summary)
if __name__=='__main__':
    root=path_for(*sys.argv[1:3])
    prep(Scene(root,check=False),root/'previews',sys.argv[3] if len(sys.argv)>3 else None)
