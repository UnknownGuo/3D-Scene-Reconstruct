"""Add through-slope joints only when both adjacent roof sections have distributed support."""
from roofplanes import *
def split_levels(R,X):
    if R['kind']!='gable':return
    T=R['T'];uv=local(T,X);u,v=uv.T
    M=surface(R['planes'],X);which=M.argmin(1);e=X[:,2]-M.min(1)
    levels=[]
    for i in range(2):
        valid=(which==i)&(abs(e)<.70)&(abs(v-R['center'][1])>.18)
        g=np.flatnonzero(valid)
        if len(g)<50:continue
        def piece(id):
            r=e[id]
            mid=np.median(r)
            dev=abs(r-mid)
            return np.sum(np.minimum(dev,.32)),mid
        runs=[g]
        def support(q):
            if len(q)<16 or np.ptp(u[q])<1.2 or np.ptp(v[q])<.60:return False
            return len(np.unique(np.floor(2*u[q])))>=4
        for _ in range(4):
            best=None
            for j,sub in enumerate(runs):
                v0,z0=piece(sub)
                for x in np.arange(u[sub].min()+1.2,u[sub].max()-1.2,.07):
                    left,right=sub[u[sub]<x],sub[u[sub]>=x]
                    if not(support(left) and support(right)):continue
                    a,h=piece(left);b,f=piece(right)
                    gain=v0-a-b
                    if abs(h-f)<.115 or gain<max(1.35,len(sub)*.014):continue
                    if best is None or gain>best[0]: best=(gain,j,left,right)
            if best is None:break
            s,j,a,b=best;runs[j:j+1]=[a,b]
        if len(runs)==1:continue
        # Estimate the width of the break at the resolution of the development samples.
        steps=[];knots=[-2.];dz=[piece(runs[0])[1]]
        for a,b in zip(runs,runs[1:]):
            x=(np.max(u[a])+np.min(u[b]))*.5
            # A transition is an approximation between neighbouring supported elevations.
            # Stay within the same continuous envelope used by the coarse slope check.
            du,dv=np.array(R['planes'])[i,:2]@np.array(T['R'])
            max_change=max(.20,np.sqrt(max(.02,.86**2-dv**2))-abs(du))
            width=max(.145,np.clip(np.min(u[b])-np.max(u[a]),.145,.32),abs(piece(a)[1]-piece(b)[1])/max_change)
            knots.extend([x-width/2,x+width/2])
            h,f=piece(a)[1],piece(b)[1];dz.extend([h,f])
            steps.append(dict(at=x,left=h,right=f,samples=[len(a),len(b)],transition=width,uncertainty='interpolated transition from sampling resolution and continuous slope bound, not survey thickness'))
        knots.append(T['extent'][0]+2);dz.append(dz[-1])
        levels.append(dict(side=i,values=[knots,dz],steps=steps))
    R['levels']=levels
    if levels:
        # Repeat the transverse check within each distinct span.
        knots=[0,*[q['at'] for r in levels for q in r['steps']],T['extent'][0]]
        cuts=[]
        for x,y in zip(sorted(knots),sorted(knots)[1:]):
            if y-x>1.:cuts.append([1,(x+y)*.5])
        cuts.append([0,R['center'][1]+(-1. if levels[0]['side']==0 else 1.)])
        R['cuts']=cuts
def learn(P,X):
    R=fit(P,X)
    split_levels(R,X)
    return R
def planes(R,xy):
    Z=surface(R['planes'],xy)
    if R.get('levels'):
        u=local(R['T'],xy)[:,0]
        for rec in R['levels']:Z[:,rec['side']]+=np.interp(u,*rec['values'])
    return Z
def predict(R,xy):return planes(R,xy).min(1)
def structure_lines(R):
    T=R['T'];L=np.linalg.norm(T['extent'])*3
    origin=np.array(R['center']);q=back(T,origin[None])[0]
    if R['kind']=='hip':
        M=np.array(R['planes']);lines=[]
        for a in (0,1):
            for b in (2,3):
                n=M[a,:2]-M[b,:2];ray=np.array([-n[1],n[0]])
                ray=ray/np.linalg.norm(ray)
                if M[a,:2]@ray>0:ray=-ray
                lines.append(sh.LineString([q,q+L*ray]))
        return lines
    if R['kind']!='gable':return []
    breaks=sorted(set([x for r in R.get('levels',[])for x in r['values'][0][1:-1]]))
    ux=np.r_[-L,breaks,L]
    approx=back(T,np.c_[ux,np.zeros(len(ux))])
    M=planes(R,approx)
    delta=np.diff(np.array(R['planes'])[:,:2]@np.array(T['R'])[:,1])[0]
    y=(M[:,0]-M[:,1])/delta
    ridge=back(T,np.c_[ux,y]);out=[sh.LineString(ridge)]
    for x,c in zip(breaks,ridge[1:-1]):
        h=back(T,np.array([[x,-L],[x,L]]));out.append(sh.LineString([h[0],c,h[1]]))
    return out
if __name__=='__main__':
 for case in ['tower','home','village']:
    os.chdir(ROOT/'runs'/case)
    c,j,A=runtime();P=sh.from_geojson(c['roof']);U=A['U'];F=A['fold'];Z=np.empty(len(U))
    for k in [0,1,2,3]:
        train=U[F!=k];R=learn(P,train);z=predict(R,U);Z[F==k]=z[F==k]
        print(case,k,R['kind'],'err',np.round(np.quantile(abs(z-U[:,2]),[.50,.90,.95]),4),[(r['side'],np.round(r['values'][0],2),np.round(r['values'][1],2)) for r in R.get('levels',[])])
    print('OOF',np.round(np.quantile(abs(Z-U[:,2]),[.50,.90,.95]),4),'affected',np.sum(abs(Z-U[:,2])>.30))
    save(ROOT/'experiments'/(case+'_shape.json'),R)
