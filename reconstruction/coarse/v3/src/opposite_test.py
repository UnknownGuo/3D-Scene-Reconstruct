"""Optional display approximation. No object edits, no use of screenshots or val-camera values."""
from land import *
from opposite import bracket
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.spatial import ConvexHull
def unused(holes,base,z,labels):
    lab,n=nd.label(holes)
    out=np.full(holes.shape,np.nan)
    kind=np.zeros_like(labels)
    for k,rect in enumerate(nd.find_objects(lab),1):
        sl=tuple(slice(max(0,x.start-2),min(t,x.stop+2)) for x,t in zip(rect,z.shape))
        region=lab[sl]==k
        bd=nd.binary_dilation(region)&~region
        rim=bd&base[sl]&np.isfinite(z[sl])
        if rim.sum()<3 or rim.sum()<.36*bd.sum():continue
        y,x=np.nonzero(rim);values=z[sl][rim]
        M=np.c_[y*.5,x*.5,np.ones(len(y))]
        coeff,_,rank,_=np.linalg.lstsq(M,values,rcond=None)
        if rank<3 or np.linalg.norm(coeff[:2])>.24:continue
        res=abs(M@coeff-values)
        if np.percentile(res,90)>.42 or np.percentile(res,97)>.64:continue
        # Keep discontinuities. Do not link opposite levels through smooth interpolation.
        hi=nd.maximum_filter(np.where(rim,z[sl],-np.inf),3)
        lo=nd.minimum_filter(np.where(rim,z[sl],np.inf),3)
        jump=hi-lo>.55
        if jump.sum()>max(.06*len(y),2):continue
        i,j=np.nonzero(region);N=len(i)
        if min(i.min(),j.min())<1 or i.max()>=region.shape[0]-1 or j.max()>=region.shape[1]-1:continue
        index=np.full(region.shape,-1,int);index[i,j]=np.arange(N)
        R=i[:,None]+[-1,1,0,0];C=j[:,None]+[0,0,-1,1]
        neighbours=index[R,C];known=rim[R,C]
        a,b=np.nonzero(neighbours>=0)
        A=coo_matrix((np.r_[((neighbours>=0)|known).sum(1),-np.ones(len(a))],(np.r_[np.arange(N),a],np.r_[np.arange(N),neighbours[a,b]])),shape=(N,N))
        Z=spsolve(A.tocsr(),np.where(known,z[sl][R,C],0).sum(1))
        # Reject extrapolation outside the supported perimeter, including open fronts.
        eq=ConvexHull(np.c_[y,x]).equations
        if np.any(eq@np.array([i.mean(),j.mean(),1])>1e-6):continue
        ok=(np.c_[i,j,np.ones(N)]@eq.T<=1e-6).all(1)
        ok&=~nd.binary_dilation(jump)[i,j]
        ok&=abs(Z-(i*.5*coeff[0]+j*.5*coeff[1]+coeff[2]))<.55
        assert Z.min()>=values.min()-.001 and Z.max()<=values.max()+.001
        out[sl][i[ok],j[ok]]=Z[ok]
        # Only assign a surface class if locally supported around the opening.
        hist=np.bincount(labels[sl][rim],minlength=8)
        typ=hist.argmax()
        if typ in [2,4,5] and hist[typ]>=.62*len(x):kind[sl][i[ok],j[ok]]=typ
    return out,kind
def stress():
    yy,xx=np.mgrid[-40:41,-40:41]*.5
    h=(yy**2+xx**2<36)
    def demo(z,b):return bracket(h,b,z,np.full_like(h,2,dtype='u1'))[0]
    plane=xx*.1+yy*.04
    assert np.max(abs(demo(plane,~h)[h]-plane[h]))<.0001
    assert not np.isfinite(demo((xx>0)*2.,~h)).any()
    assert not np.isfinite(demo(plane,(~h)&(xx<0))).any()
    d=inputs();f=d['f'];z=np.load(wk/'floor.npz')['z']
    z=np.where(d['a'],d['z'],z)
    rng=np.random.default_rng(42)
    results={}
    slope=np.hypot(*np.gradient(f['grade'],.5))
    for label,area in [('bank',nd.binary_dilation(d['water'],iterations=18)),('building',nd.binary_dilation(f['building'],iterations=18)),('grass',(f['cat']==4)&(slope>.05))]:
        y,x=np.where(area&d['strong'])
        numbers=[]
        for k in rng.permutation(len(y)):
            r,c=y[k],x[k]
            if min(r,c)<24 or r+24>=gshape(d)[0] or c+24>=gshape(d)[1]:continue
            sl=np.s_[r-24:r+25,c-24:c+25];iy,ix=np.mgrid[-24:25,-24:25]
            t=rng.uniform(0,2*np.pi);u=ix*np.cos(t)+iy*np.sin(t);v=-ix*np.sin(t)+iy*np.cos(t)
            hole=((abs(u)<11)&(abs(v)<7)&((v>0)|(u<3)))&d['d']['valid'][sl]&~d['water'][sl]&~f['building'][sl]
            check=hole&d['strong'][sl]&area[sl]
            if check.sum()<20:continue
            base=f['domain'][sl]&~hole&~d['water'][sl]
            pred,_=bracket(hole,base,np.where(base,z[sl],np.nan),f['cat'][sl])
            ring=nd.binary_dilation(hole)&base
            ratio=(ring&d['a'][sl]).sum()/max(1,ring.sum())
            numbers.append(np.c_[np.full(check.sum(),ratio),abs(pred[check]-d['z'][sl][check])])
            if len(numbers)==80:break
        data=np.vstack(numbers);ok=np.isfinite(data[:,1])
        assert ok.sum()>100
        results[label]=[len(numbers),len(data),ok.sum(),np.percentile(data[ok,1],90)]
        print(label,results[label])
        for q in [data[:,0]<.5,data[:,0]>=.5]:
            a=data[ok&q,1]
            print(len(a),np.percentile(a,90) if len(a) else None)
        np.save('browse/checks/opposite_'+label+'.npy',data)
    dump('browse/checks/opposite.json',dict(real=results,script=sha(__file__),baseline=sha('work/A/terrain.npz')))
def gshape(d):return d['a'].shape
if __name__=='__main__':stress()
