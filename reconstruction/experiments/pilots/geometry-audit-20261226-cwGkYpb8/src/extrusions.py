"""Common cross-section for neighbouring barrel vaults. Straight, editable
longitudinal bands, one circular-like quadratic crown and two end strips per
period. A measured parapet has a vertical inner face. Actual emitted faces
must pass independent plane/curvature tests, including corner transitions.
"""
from foundation import *
import bays,rim
from rhythm import local,back
from meshcraft import Shell,solid,edges,wall_parts,snap_roof
from plane_mesh import join_perimeter
from join_policy import tri,self_count

def robust(x,z,deg=2):
    A=np.array([x**i for i in range(deg+1)]).T
    v=np.ones(len(z));p=None
    for i in range(6):
        p=np.linalg.lstsq(A*v[:,None],v*z,rcond=None)[0]
        v=1./np.sqrt(1+((A@p-z)/.11)**2)
    return p
def val(p,x):
    return sum(z*x**i for i,z in enumerate(p))
def profile(R,X):
    t=np.array(R['troughs']);period=R['period'];u,v=local(R['T'],X).T
    along=bays.resample(*np.array(R['along']),maxerr=.035)
    z=X[:,2]-np.interp(u,*along)
    s=(v-t[0])/period;n=np.floor(s);phase=s-n
    active=(n>=0)&(n<len(t)-1)&(u>2.)&(u<R['extent'][0]-2.)&~bays.mask(u,R['columns'],-.4)
    inside=active&(phase>=.11)&(phase<=.89)
    need(inside.sum()>500,'insufficient sampled vaults')
    trunk=robust(phase[inside]-.5,z[inside])
    need(-8<trunk[2]<-.5,'unstable vaulted fit')
    valley=float(np.median(z[active&((phase<.065)|(phase>.935))]))
    controls=np.array(R['cross'])
    left=bays.resample(*controls[:,controls[0]<=t[0]-.28],maxerr=.08)
    right=bays.resample(*controls[:,controls[0]>=t[-1]+.28],maxerr=.08)
    left=np.c_[left,[t[0],valley]];right=np.c_[[t[-1],valley],right]
    # Interior joins are shared by adjoining spans, including the curb.
    x0,x1,y0,y1=.47*np.array(rim.limits(R,'shoulder'))+.53*np.array(rim.limits(R,'inside'))
    heights=[s['crest']for s in R['sides']]
    p=dict(T=R['T'],along=along,period=period,troughs=t,crown=trunk,valley=valley,left=left,right=right,
         limits=[x0,x1,y0,y1],rim_samples=heights,reference=R['kind'],segments=[],unknown=[])
    p['rim_z']=float(np.median(heights))
    # Learn the absolute upper section per supported feature. Optional /
    # uncertain strips remain separate until checked across modelling cameras.
    for j,r in enumerate(R['parts']+R['optional']):
        a,b=r['x'];l,h=r['y']
        keep=(u>a+.12)&(u<b-.12)&(v>=l)&(v<=h)
        target=base(p,u[keep],v[keep])+np.interp(v[keep],*r['dz'])
        ix=abs(target-X[keep,2])<=.32
        candidate=dict(x=[a,b],y=[l,h],family=r['kind'],row=r['row'],column=r['col'],source='inferred',
                  training_match=int(ix.sum()),training_n=int(keep.sum()),former_optional=j>=len(R['parts']))
        if ix.sum()<30 or ix.sum()<.5*keep.sum()or not (x0<a<b<x1 and y0<l<h<y1):
            p['unknown'].append(dict(candidate,reason='insufficient top evidence'));continue
        y=(v[keep][ix]-l)/(h-l)
        poly=robust(y,z[keep][ix],2 if r['kind']=='monitor'else 1)
        check=np.linspace(l,h,60)
        clearance=val(poly,(check-l)/(h-l))-base(p,check*0,check,trend=False)
        offset=max(0.,.055-float(clearance.min()))
        if offset>.24:
            p['unknown'].append(dict(candidate,reason='low height separation',needed=offset));continue
        poly[0]+=offset
        p['segments'].append(dict(candidate,cap=poly,offset=offset))
    return p

def base(p,u,v,trend=True):
    x=np.array(p['troughs'])
    ph=((v-x[0])/p['period'])%1
    h=val(p['crown'],ph-.5)
    eta=.135
    for pos,m in [(eta,ph), (1-eta,1-ph)]:
        h=np.where(m<eta,p['valley']+(val(p['crown'],pos-.5)-p['valley'])*m/eta,h)
    h=np.where(v<x[0],np.interp(v,*p['left']),np.where(v>x[-1],np.interp(v,*p['right']),h))
    return h+np.interp(u,*p['along'])if trend else h
def cap(p,q,u,v):
    a,b=q['y']
    return np.interp(u,*p['along'])+val(q['cap'],(v-a)/(b-a))
def height(p,uv,extra=False):
    u,v=uv.T;z=base(p,u,v)
    for q in p['segments']:
        a,b=q['x'];l,h=q['y']
        take=(u>=a)&(u<=b)&(v>=l)&(v<=h)
        z[take]=cap(p,q,u[take],v[take])
    a,b,l,h=p['limits']
    z[(u<a)|(u>b)|(v<l)|(v>h)]=p['rim_z']
    if extra:
        for q in p['accessories']:
            a,b=q['x'];l,h=q['y'];z[(u>a)&(u<b)&(v>l)&(v<h)]=q['top']
    return z
def knots(a,b,required,suggested,margin=.018):
    d=sorted(set([a,b]+[float(z)for z in required if a<z<b]))
    need(min(np.diff(d))>.0006,'feature overlap')
    for z in suggested:
        if a<z<b and min(abs(z-np.array(d)))>=margin:d.append(float(z))
    return np.array(sorted(d))
def build(p,Q,W,cap_z):
    a,b,c,d=p['limits'];t=p['troughs'];period=p['period']
    seg=p['segments']
    xx=[x for r in seg for x in r['x']];yy=[y for r in seg for y in r['y']]
    breaks=np.sort(np.r_[t,t[:-1]+.135*period,t[1:]-.135*period,np.asarray(p['left'])[0,:-1],np.asarray(p['right'])[0,1:]])
    # Extra samples of the same fitted arc give geometric fidelity, not new fit parameters.
    u=knots(a,b,xx,p['along'][0]);v=knots(c,d,yy,[*breaks,*(i+period*z for i in t[:-1] for z in np.arange(.17,.86,.04))])
    U,V=np.meshgrid(u,v);xy=np.c_[U.ravel(),V.ravel()];pts=back(p['T'],xy)
    low=np.c_[pts,base(p,*xy.T)]
    ind=np.arange(len(low)).reshape(U.shape)
    f=np.stack([ind[:-1,:-1],ind[:-1,1:],ind[1:,1:],ind[1:,:-1]],2).reshape(-1,4)
    centers=xy[f].mean(1)
    # Tag real changes in the fitted section, not individual triangles.
    band=np.searchsorted(p['along'][0],centers[:,0])
    tag=100*band+np.searchsorted(breaks,centers[:,1])
    raised=np.zeros(len(f),bool)
    shell=Shell()
    def emit(t,labels):
        shell.put(t[:,[0,1,2]],labels);shell.put(t[:,[0,2,3]],labels)
    for j,q in enumerate(seg):
        mask=bays.mask(centers[:,0],[q['x']])&bays.mask(centers[:,1],[q['y']])
        need(mask.any() and not raised[mask].any(),'overlapping monitor')
        raised|=mask
        ss=f[mask];idx=np.unique(ss);high=low.copy()
        high[idx,2]=cap(p,q,*xy[idx].T)
        need((high[idx,2]>low[idx,2]+.02).all(),'zero riser')
        emit(high[ss],5000+j*100+band[mask])
        ef=edges(np.vstack([ss[:,[0,1,2]],ss[:,[0,2,3]]]))
        for i,k in ef:shell.panel(high[k],high[i],low[i],low[k],5000+j*100)
    emit(low[f[~raised]],tag[~raised])
    ring=np.r_[ind[0,:-1],ind[:-1,-1],ind[-1,:0:-1],ind[:0:-1,0]]
    band=sh.Polygon(pts[ring]);need(Q.contains(band),'inner ring crossed exterior')
    top=low.copy();top[:,2]=p['rim_z']
    need(np.all(top[ring,2]>low[ring,2]+.03),'rim eave')
    for i,j in zip(np.roll(ring,1),ring):shell.panel(low[j],low[i],top[i],top[j],20001)
    shell.face(Q.difference(band),lambda x:np.full(len(x),p['rim_z']),20000)
    join_perimeter(shell,Q,W,cap_z)
    return shell.make()
def assemble(c,p):
    base_z=float(min(p['along'][1])+min(np.r_[p['left'][1],p['right'][1],p['valley']])-.15)
    walls,W=wall_parts(dict(c,movable_intermediate=True),base_z)
    Q=snap_roof(sh.from_geojson(c['roof']),W)
    roof=build(p,Q,W,base_z);wall=walls['.wall']
    quality=solid(wall,roof)
    need(not self_count(np.vstack([tri(wall),tri(roof)])),'intersecting vaulted shell')
    return roof,wall,quality
