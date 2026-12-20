"""Constrained alignment of four contact points against the exact delivered triangle mesh."""
from clockwork import *
from cars import outline
from forms import ExtendedCatalog as Catalog
from common import Scene,decode,base,tile_name,groupfile
from contact import frame
from geo import join,sample
import shapely as sh
from scipy.optimize import linprog
from shapely.geometry import shape
from collections import Counter
class Floor:
    def __init__(self,s):
        v,f,_,_,_=join(s,['terrain'])
        self.world=v[f].astype('f8')
        self.idx=sh.STRtree(sh.polygons(self.world[:,:,:2]))
    def sample(self,x):
        ans=np.full(len(x),np.nan);i,j=self.idx.query(sh.points(x),predicate='intersects')
        t=self.world[j];n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
        ans[i]=t[:,0,2]-np.sum(n[:,:2]*(x[i]-t[:,0,:2]),1)/n[:,2]
        return ans
def grade_fit(relative,target,level):
    # Minimise worst wheel error with an inscribed polygon over the slope disk.
    pts=np.c_[relative,np.ones(len(relative))]
    x=np.linalg.lstsq(pts,target,rcond=None)[0]
    if np.linalg.norm(x[:2])<=.14 and abs(x[2]-level)<=.45 and np.max(abs(pts@x-target))<.12:
        return x
    theta=(np.arange(40)+.5)*np.pi/20
    lim=np.c_[np.cos(theta),np.sin(theta),np.zeros((40,2))]
    A=np.vstack([np.c_[pts,-np.ones(len(pts))],np.c_[-pts,-np.ones(len(pts))],lim])
    B=np.r_[target,-target,np.full(40,.14*np.cos(np.pi/40))]
    r=linprog([0,0,0,1],A_ub=A,b_ub=B,bounds=[(None,None),(None,None),(level-.45,level+.45),(0,None)],method='highs')
    assert r.success and np.linalg.norm(r.x[:2])<=.140001
    return r.x[:3]
def at(q,point,lib,z0,floor):
    axes=np.array(q['slope']);level=q['z'];model=lib.models[q['kind']];raw=model['contacts']*q['scale']
    best=None
    for i in range(5):
        R=frame(q['yaw'],axes)
        place=np.r_[point,level];contact=raw@R.T+place
        z=floor.sample(contact[:,:2]);valid=np.isfinite(z);cnt=int(valid.sum())
        gap=abs(contact[valid,2]-z[valid]).max() if cnt else 999.
        res=(4-cnt,gap,R,place,contact,z,axes)
        if best is None or res[:2]<best[:2]:best=res
        if cnt<3 or (i and gap<=.09):break
        new=grade_fit(contact[valid,:2]-point,z[valid],z0)
        if np.linalg.norm(new-np.r_[axes,level])<1e-5:break
        axes,level=new[:2],new[2]
    return best
def adjust(s,shift=False):
    g,d=base(s);L=Catalog(s);fl=Floor(s)
    buildings=get(s.work/'footprints.json');polys=[shape(t['poly'])for t in buildings]
    objects=get(s.work/'vehicles.json');plates=[outline(a['xy'],a['yaw'],*a['size'][:2]) for a in objects]
    centered=np.array([o['xy'] for o in objects])
    allpts=np.vstack([q['contacts'] for q in objects])
    assert np.allclose(sample(s,allpts[:,:2]),fl.sample(allpts[:,:2]),equal_nan=True,atol=.00001,rtol=0)
    movable=0;ctr=Counter();ready=[];log=[];prior=get(s.work/'car_solutions.json')['candidates'];initial={tuple(q['xy']):q['z']for q in prior}
    for j,q0 in enumerate(objects):
        q={k:t for k,t in q0.items() if k not in ('v0','nv','f0','nf')}
        xyz=np.array(q['xy']);z0=initial[tuple(xyz)];q['pre_gap']=q['floor_gap'];q['pre_count']=q['contact_count']
        ans=at(q,xyz,L,z0,fl)
        dist=0.
        if shift and (ans[0]>0 or ans[1]>.15) and q['count']>=2:
            neighbours=[plates[i] for i in np.flatnonzero(np.linalg.norm(centered-xyz,axis=1)<21) if i!=j]
            btree=sh.STRtree(polys+neighbours)
            options=[]
            for radius in [.08,.16,.23]:
                for theta in np.arange(12)*np.pi/6:
                    p=xyz+radius*np.array([np.cos(theta),np.sin(theta)])
                    box=outline(p,q['yaw'],*q['size'][:2])
                    if not g.value(d['valid'],p,False):continue
                    if any(box.intersection(btree.geometries[i]).area>.001 for i in btree.query(box)):continue
                    trial=at(q,p,L,z0,fl)
                    if trial[0]==0 and trial[1]<=.145:options.append((trial,box,radius))
                if options:break
            if options:
                ans,plates[j],dist=min(options,key=lambda t:t[0][1]);movable+=1
        miss,gap,R,pos,contact,z,axes=ans
        q.update(xy=pos[:2],position=pos,z=pos[2],slope=axes,rotation=R,contacts=contact,contact_count=4-miss,
            baseline_xy=xyz,adjustment=dist,tile=tile_name(pos[:2],s.config['tile_m']),in_core=bool(g.value(d['core'],pos[:2],False)),
            floor_gap=gap if miss<4 else None,touch_uncertain=bool(miss or gap>.15),
            floor_error=[float(x) if np.isfinite(x) else None for x in contact[:,2]-z])
        if dist:
            q['uncertain']=True
        assert abs(q['z']-z0)<=.45001 and np.linalg.norm(axes)<=.14001
        ctr['before']+=int(q0['touch_uncertain'])
        ctr['after']+=int(q['touch_uncertain'])
        ctr['missing']+=int(miss>0)
        ctr['over']+=int(miss==0 and gap>.15)
        ctr['moved']+=int(dist>0)
        m=L.models[q['kind']];vertices=(m['v']*q['scale'])@R.T+pos
        ready.append((q,vertices,m['f'],None))
        if q0['touch_uncertain'] or q['touch_uncertain']:
            log.append(dict(id=q['id'],pre=q0['floor_gap'],count_before=q0['contact_count'],now=q['floor_gap'],count_now=4-miss,xy_move=dist,flag=q['touch_uncertain']))
    print('contact check',ctr)
    dump(s.work/'wheel-review.json',dict(totals=ctr,changes=log))
    groupfile(s,'vehicles',ready)
    return ready
if __name__=='__main__':adjust(Scene(),True)
