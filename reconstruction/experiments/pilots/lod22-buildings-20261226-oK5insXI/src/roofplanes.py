"""Robust competition between single pitch, gable and converging roof faces. No scene IDs."""
from foundation import *
from rhythm import rotate,local,back
from scipy.optimize import least_squares
def cost(e):
    # Penalize large errors, but a handful of tree or wall returns cannot determine the roof.
    return np.mean(.07*(np.sqrt(1+(np.minimum(abs(e),.6)/.07)**2)-1))
def normalized(P,rotation):
    b=sh.get_coordinates(P)@rotation
    return dict(R=rotation,lo=b.min(0),extent=np.ptp(b,axis=0))
def surface(planes,xy):
    m=np.array(planes)
    return np.array(xy)[:,:2]@m[:,:2].T+m[:,2]
def fit(P,U):
    uv=U[:,:2]
    ctr=np.array(P.centroid.coords[0]);X=uv-ctr
    z=U[:,2];zm=np.median(z);spread=np.quantile(z,.9)-np.quantile(z,.1)
    starts=axes(P);trials=[]
    def add(kind,M,rot,p):
        M=np.array(M,float)
        M[:,2]-=M[:,:2]@ctr
        val=surface(M,uv);res=val.min(1)-z;ind=val.argmin(1)
        counts=np.bincount(ind,minlength=len(M))
        good=np.bincount(ind[abs(res)<.2],minlength=len(M))
        if np.min(good)<max(10,.035*len(z)) or np.min(counts)<len(z)*.045:return
        # Require each extra face to improve robust absolute loss.
        score=cost(res)+.004*(len(M)-1)
        trials.append(dict(kind=kind,planes=M,T=normalized(P,rot),pars=p,score=score,support=good,samples=counts,fit=stats(res)))
    def robust(f,p,lo,hi):
        q=np.clip(p,lo,hi)
        for sigma in [.18,.045]:
            q=least_squares(f,q,loss='soft_l1',f_scale=sigma,bounds=(lo,hi),max_nfev=65,ftol=1.e-9).x
        return q
    pl=robust(lambda p:X@p[:2]+p[2]-z,[0,0,zm],[-.88,-.88,zm-2],[.88,.88,zm+2])
    add('deck' if np.linalg.norm(pl[:2])<.08 else 'shed',[pl],starts,pl)
    if spread>.22:
        # At the ridge, the two planes share elevation and longitudinal pitch.
        def gable(p):
            a,k,b,s1,s2,s3=p;R=starts@rotate(a);u,v=R.T
            return np.array([np.r_[u*s3+v*s1,b-k*s1],np.r_[u*s3-v*s2,b+k*s2]])
        def hip(p):
            a,k1,k2,h,s1,s2,s3,s4=p;R=starts@rotate(a);u,v=R.T
            return np.array([np.r_[u*s1,h-k1*s1],np.r_[-u*s2,h+k1*s2],np.r_[v*s3,h-k2*s3],np.r_[-v*s4,h+k2*s4]])
        for alpha in np.arange(4)*np.pi/4:
            span=np.ptp(X@starts@rotate(alpha),axis=0)
            s0=spread*2.4/span[1];b=np.percentile(z,93);maxerr=span[1]*.35
            a=robust(lambda p:surface(gable(p),X).min(1)-z,[alpha,0,b,s0,s0,0],
                  [alpha-.7,-maxerr,zm-.1,.055,.055,-.22],[alpha+.7,maxerr,zm+2,.88,.88,.22])
            R=starts@rotate(a[0]);add('gable',gable(a),R,a)
        for alpha in [0,.6]:
            span=np.ptp(X@starts@rotate(alpha),axis=0)
            b=np.percentile(z,95);v1,v2=.3*span
            a=robust(lambda p:surface(hip(p),X).min(1)-z,[alpha,0,0,b+.07,.45,.45,.45,.45],
                [alpha-.8,-v1,-v2,zm-.1,.06,.06,.06,.06],[alpha+.8,v1,v2,zm+2,.89,.89,.89,.89])
            add('hip',hip(a),starts@rotate(a[0]),a)
    need(len(trials),'no supported planes')
    coarse=min(trials,key=lambda q:q['score'])
    R=dict(coarse,optional=[],parts=[],trials=[dict(kind=d['kind'],score=d['score'],n=d['samples'])for d in trials])
    T=R['T'];center=local(T,ctr.reshape(1,2))[0]
    if R['kind']=='hip':center+=R['pars'][1:3]
    if R['kind']=='gable':center[1]+=R['pars'][1]
    R['cuts']=[[1,center[0]],[0,center[1]]]
    R['center']=center
    return R
if __name__=='__main__':
    for case in ['tower','home','village']:
        os.chdir(ROOT/'runs'/case)
        c,j,A=runtime();P=sh.from_geojson(c['roof']);U=A['U'];F=A['fold'];Z=np.empty(len(U))
        for k in [0,1,2,3]:
            train=U[F!=k];R=fit(P,train);z=surface(R['planes'],U).min(1);Z[F==k]=z[F==k]
            print(case,k,R['kind'],np.round(R['pars'],3),'err',np.round(np.quantile(abs(z-U[:,2]),[.50,.90,.95]),4))
        print('OOF',np.round(np.quantile(abs(Z-U[:,2]),[.50,.90,.95]),4),'affected',np.sum(abs(Z-U[:,2])>.30))
        save(ROOT/'experiments'/(case+'_initial.json'),R)
