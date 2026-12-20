"""Estimate a local road plane only from flat point returns outside all vehicle bodies."""
from clockwork import *
from common import Grid,Scene,base
from cars import outline,rot
from scipy.ndimage import distance_transform_edt
from shapely.geometry import MultiPoint,Point
from collections import Counter
def horizontal():
 g=Grid(ev['grid']);gr=np.load(before/'base.npz')['terrain']
 counts=np.zeros(gr.shape,'i4');z=np.zeros(gr.shape,'f8');z2=z.copy();mn=np.full(gr.shape,np.inf,'f')
 for f in ev['point_sources']:
    a=np.load(before/'points'/f)
    p=a['p'];r,c=a['rc'].T
    ok=(a['nz']>.85)&~a['green']
    pix=(r[ok],c[ok]);h=p[ok,2].astype('f8')
    F=(h>gr[pix]-1.7)&(h<gr[pix]+3.8)
    ix=tuple(j[F]for j in pix);h=h[F]
    np.add.at(counts,ix,1);np.add.at(z,ix,h);np.add.at(z2,ix,h*h)
    np.minimum.at(mn,ix,h)
 avg=z/np.maximum(1,counts);sig=np.sqrt(np.maximum(0,z2/np.maximum(1,counts)-avg**2))
 np.savez(wk/'road.npz',n=counts,z=avg.astype('f'),dev=sig.astype('f'),mn=mn)
def plane(p,z,weights,level,seed=44):
 # Fit in a local metre frame. Fixed-seed sampling; weight by distance and planarity.
 if len(p)<10:return None
 rng=np.random.default_rng(seed)
 A=np.c_[p,np.ones(len(p))];q=rng.integers(len(p),size=(256,3))
 M=A[q];valid=abs(np.linalg.det(M))>2.5
 if not valid.any():return None
 theta=np.linalg.solve(M[valid],z[q[valid],None])[:,:,0]
 ok=(np.linalg.norm(theta[:,:2],axis=1)<=.16)&(np.abs(theta[:,2]-level)<2.65)
 if not ok.any():return None
 theta=theta[ok];res=np.abs(A@theta.T-z[:,None])
 support=np.clip(1-(res/.22)**2,0,1)
 k=np.argmax(support.T@weights*np.exp(-np.abs(theta[:,2]-level)/3.5))
 fit=theta[k]
 for cut in [.24,.18,.16]:
    r=abs(A@fit-z); w=weights*np.clip(1-(r/cut)**2,0,1)
    if np.sum(w>.04)<8:return None
    fit=np.linalg.lstsq(A*w[:,None],z*w,rcond=None)[0]
 r=abs(A@fit-z);mask=r<.16
 if mask.sum()<10:return None
 radius=MultiPoint(p[mask]).convex_hull
 hull=radius.distance(Point(0,0))
 u=np.rint(np.arctan2(p[mask,1],p[mask,0])/np.pi*4).astype(int)%8
 return dict(z=fit[2],slope=fit[:2],count=mask.sum(),n=len(z),share=weights[mask].sum()/weights.sum(),sectors=len(set(u)),hull=hull,minrange=np.linalg.norm(p[mask],axis=1).min(),mad=np.median(r[mask]),ids=np.flatnonzero(mask))
def solve(q,g,d,h,sup,bodies,grade):
 x=np.array(q['xy']);c0=q['z'];rc=g.rc(x);r,c=rc
 radius=6.5
 row,col=np.mgrid[max(r-15,0):min(r+16,g.h),max(c-15,0):min(c+16,g.w)]
 xy=g.xy(row,col)-x;dist=np.linalg.norm(xy,axis=2)
 inside=(dist<radius)&sup[row,col]&~bodies[row,col]
 p=xy[inside];idx=(row[inside],col[inside]);z=h['z'][idx]
 w=np.exp(-.022*dist[inside]**2)*np.where(d['label'][idx]==2,1.,.62)
 sol=plane(p,z,w,c0)
 if sol is None:return None
 ids=sol.pop('ids');source=p[ids];at=(row[inside][ids],col[inside][ids]);s=sol['slope']
 sol.update(delta=sol['z']-c0,rr=at[0],cc=at[1],grade_match=np.mean(abs(grade[at]-z[ids])<.35),
   near=np.sum(np.linalg.norm(source,axis=1)<4.4),coverage=(source@rot(np.deg2rad(q['yaw'])).T).ptp(0) if hasattr(source,'ptp') else np.ptp(source@rot(np.deg2rad(q['yaw'])).T,axis=0))
 return sol
def analyse(rows,ground):
 g,d=base(Scene());h=dict(np.load(wk/'road.npz'));sup=d['valid']&~ground['building']&(h['n']>=3)&(h['dev']<.12)&~np.isin(d['label'],[1,3,6,7])
 bodies=g.draw([outline(r['xy'],r['yaw'],*r['size'][:2],.16)for r in rows])
 road={};stats=Counter()
 for q in rows:
    sol=solve(q,g,d,h,sup,bodies,ground['grade'])
    if sol:
        sol.update(reliable=bool(sol['near']>=10 and sol['sectors']>=3 and sol['hull']<1.7 and sol['mad']<.085 and np.linalg.norm(sol['slope'])<=.14 and sol['share']>.40))
        stats['all']+=1;stats['reliable']+=sol['reliable']
        if abs(sol['delta'])>.60 and sol['reliable']:stats['level_outlier']+=1
    road[q['id']]=sol
    if q['touch_uncertain']:print(q['id'],None if sol is None else [round(float(sol[k]),2)for k in ['count','near','share','sectors','hull','minrange','mad','grade_match','delta','reliable']],None if not sol else np.round(sol['slope'],2))
 print('roads',stats)
 return road
if __name__=='__main__':
 if not (wk/'road.npz').exists():horizontal()
 dump(wk/'road-fit.json',analyse(get(wk/'vehicles.json'),dict(np.load(wk/'ground.npz'))))
