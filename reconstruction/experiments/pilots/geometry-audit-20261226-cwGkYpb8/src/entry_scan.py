"""Find column runs using calibrated facade rectification and depth visibility.
Low facade coverage alone never triggers opening or splitting."""
from topology_base import *
from facade_observations import views_of,wall_grid,stored_photo,records_of
import registered as rg,views,perimeter,cv2
from rhythm import back,local
from roofplanes import normalized
from scipy.spatial import cKDTree
from scipy.signal import find_peaks
import itertools,time,traceback

def frames(T):
    l,w=T['extent']
    q=back(T,np.array([[0.,0.],[l,0],[l,w],[0.,w]]))
    for i,(a,b)in enumerate(zip(q,np.roll(q,-1,axis=0))):
        d=(b-a)/np.linalg.norm(b-a)
        R=np.column_stack([d,[-d[1],d[0]]])
        yield dict(R=R,lo=a@R,extent=[np.linalg.norm(b-a),[w,l][i%2]])
def incidence(X,c,T,road_xy):
    w,l=T['extent']
    xy=local(T,X);u,v=xy.T;h=X[:,2]-c['base']
    face=(u>.1*w)&(u<.9*w)&(v>=-.32)&(v<=1.45)
    n=(h>.4)&(h<2.65)&face
    b=np.arange(2.35,min(5.81,c['z0']-c['base']-.52),.25)
    if len(b)<4:b=np.arange(2.35,3.51,.25)
    slab,_=np.histogram(h[face],b)
    z=(b[1:]+b[:-1])/2
    best=int(np.argmax(slab))
    close=0
    if len(road_xy):
        a,b0=local(T,road_xy).T
        close=int(((a>-.2)&(a<w+.2)&(abs(b0)<1.3)).sum())
    # Search only road-adjacent or hanging edge facades. Partial matches do
    # not constitute evidence for free space below the return.
    high=slab[best]>=max(7,.66*w)
    return dict(T=T,length=w,setback_cells=close,positive_upper=high,slab_votes=int(slab[best]),
       highest_return_m=float(z[best]),lower_points=int(n.sum()),weak_lower=n.sum()<max(w*2.8,slab[best]*1.3),
       check=bool(4.05<=w<=31 and l>=3.4 and c['z0']-c['base']>3.35 and (close or(high and n.sum()<max(w*.9,slab[best]*.5)))))
def sequences(values,x):
    # Require a stable high-contrast upright edge and at least two similar bays.
    signal=values.mean(0)
    ix,meta=find_peaks(signal,distance=23,prominence=18,width=(2,21))
    if len(ix)<3:return []
    out=[]
    for triple in itertools.combinations(range(len(ix)),3):
        j=list(triple);h=ix[j];u=x[h];d=np.diff(u);dr=np.ptp(d)/d.mean()
        if dr>.145 or d.min()<1.44 or d.max()>5.75 or np.ptp(u)<.48*np.ptp(x):continue
        widths=meta['widths'][j]*np.median(np.diff(x));con=meta['prominences'][j]
        if widths.min()<.092 or widths.max()>.69:continue
        sides=[]
        for col,width in zip(h,widths):
            off=int(round((width*.6+.135)/.035))
            left=values[:,max(0,col-off)];right=values[:,min(len(x)-1,col+off)]
            sides.append(float(np.mean(values[:,col]>.5*(left+right)+9.)))
        score=(np.median(con)+.52*np.min(con))*(1.-dr)*(.42+.58*np.mean(sides))
        if min(sides)<.32 or np.mean(sides)<.54 or score<33:continue
        out.append(dict(posts=u,bays=d,widths=widths,contrast=con,vertical_fraction=sides,relative_drift=dr,score=score))
    return out
def seek(c,T,cams,f,z):
    w=T['extent'][0];x,h=np.meshgrid(np.arange(0,w,.035),np.arange(.18,min(z,3.18),.06))
    reader=cams.cams[f['raw']];im=cams.image(f['raw']);cand=[]
    for dep in np.arange(.0,1.81,.2):
        xy=back(T,np.c_[x.ravel(),np.full(h.size,dep)])
        xy0,d=views.project(reader,np.c_[xy,h.ravel()+c['base']])
        if np.any(d<=0):continue
        coords=xy0.reshape(*x.shape,2).astype('f')
        if not np.all((coords>=1)&(coords<np.array(im.shape[1::-1])-2)):continue
        val=cv2.cvtColor(cv2.remap(im,coords,None,cv2.INTER_LINEAR),cv2.COLOR_BGR2GRAY).astype(float)
        for prop in sequences(val,x[0]):cand.append(dict(prop,inset=dep))
    for prop in cand:
        other={round(q['inset'],2)for q in cand if abs(q['inset']-prop['inset'])<.501 and np.max(abs(q['posts']-prop['posts']))<.55}
        prop.update(persistence=len(other),rank=prop['score']*min(1.,len(other)/3))
    return sorted(cand,key=lambda prop:-prop['rank'])
def test_face(c,r,cams,out):
    z=np.clip(r['highest_return_m']-.5,2.58,3.72)
    T=r['T'];a,b=back(T,np.array([[0.,0.],[T['extent'][0],0.]]))
    x,n,shape=wall_grid(a,b,c['base']+.06,c['base']+z+.54,.18)
    frames0=views_of(c,cams,x,n)
    r.update(views=records_of(cams,frames0),proposals=[])
    strong=[q for q in frames0 if q['normal_cos']>.26]
    for q in strong[:3]:
        cand=seek(c,T,cams,q,z)
        if cand:r['proposals'].append(dict(cand[0],frame=q['index'],alternates=len(cand)))
    if not r['proposals']:return
    best=max(r['proposals'],key=lambda p:p['rank'])
    # Require separated camera witnesses even if transitions persist along
    # the full height of the rectified image.
    ids={b['frame'] for b in r['proposals'] if b['persistence']>=2 and np.max(abs(b['posts']-best['posts']))<.34 and abs(b['inset']-best['inset'])<.46}
    observed=[f for f in strong if f['index']in ids]
    sep=max([np.linalg.norm(a['d']-b['d'])for a,b in itertools.combinations(observed,2)],default=0.)
    station=best['posts']
    u,h=np.meshgrid(np.arange(station[0],station[-1],.12),np.arange(.39,z-.22,.16))
    inside=np.min(abs(u.reshape(-1,1)-station),axis=1)>.47
    pts=back(T,np.c_[u.ravel(),np.full(u.size,best['inset'])])
    on=np.c_[pts,h.ravel()+c['base']][inside]
    vis=perimeter.counts(on,frames0,.26)
    rays=(vis['beyond']>=2)&(vis['yes']==0)
    prop=dict(best,height_inferred=z,depth_inferred=float(np.clip(.43*np.mean(best['bays']),1.1,2.35)),witnesses=sorted(ids),
        separation=sep,opening_samples=len(on),two_clear=int(rays.sum()),unknown=int(np.sum(vis['seen']<2)),solid=int(np.sum(vis['yes']>=2)))
    prop['strong_opening']=bool(len(ids)>=2 and sep>.12 and rays.mean()>.55 and np.mean(vis['yes']>=2)<.12 and r['positive_upper'] and r['weak_lower'])
    r.update(proposed=prop)
    if prop['rank']>38 and r['weak_lower']and r['positive_upper']:
        out.mkdir(exist_ok=True,parents=True)
        q=next(q for q in frames0 if q['index']==best['frame'])
        stored_photo(cams,q,out/('face-%d.jpg'%r['side']))
        r['trial']=bool(best['persistence']>=2 and np.min(best['contrast'])>26.)
def run():
    import scene
    site=os.environ['SITE'];validate_checkpoint(site);rows=control(site)
    inv=load('inventory.json');bld=load('buildings.json');dest=P2/'analysis/entry'/site;dest.mkdir(parents=True,exist_ok=True)
    if not rows:save(dest/'checks.json',{});return
    A=scene.data(site)[4];X=scene.fused_cloud(site)[0];tree=cKDTree(X[:,:2]);cams=rg.Cameras();cams.need_rgb=False
    rec={};t=time.monotonic()
    for k in rows:
        c=inv[k];P=sh.from_geojson(c['roof']);mid=np.array(P.centroid.coords[0]);pad=np.linalg.norm(sh.get_coordinates(P)-mid,axis=1).max()+4.
        d=Path('objects',k,'fit.json');T=load(d).get('T')if d.exists()else None
        if T is None:T=normalized(P,axes(P))
        points=X[tree.query_ball_point(mid,pad)]
        street=(bld.get(k,{}).get('street')or{}).get('cells',[])
        road=scene.xy(np.array(street,int),A['src'].shape[1])
        cases=[]
        for i,frame in enumerate(frames(T)):
            v=dict(incidence(points,c,frame,road),side=i,trial=False)
            if v['check']:test_face(c,v,cams,dest/k)
            cases.append(v)
            if v.get('proposed')or v['trial']:
                q=v['proposed']
                print(site,k,i,'rank',np.round(q['rank'],1),'posts',np.round(q['posts'],1),'views',q['witnesses'],'pass',q['two_clear'],'trial',v['trial'],'strong',q['strong_opening'],flush=True)
        rec[k]=cases
    save(dest/'checks.json',rec);save(dest/'receipts.json',cams.receipts)
    print('END',site,len(rec),sum(v['check']for q in rec.values()for v in q),sum(v['trial']for q in rec.values()for v in q),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':run()
