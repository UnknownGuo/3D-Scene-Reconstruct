"""Supplement only. Bounded harmonic extension from a connected rim, never used as an anchor."""
from land import *
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
def membrane(holes,base,z,labels,anchor):
    # Identify local anchor access through continuous ground rather than straight XY distance.
    path=nd.binary_dilation(anchor,iterations=26,mask=base)&base
    idx,n=nd.label(holes)
    pred=np.full(z.shape,np.nan)
    kind=np.zeros(z.shape,'u1')
    for k,rect in enumerate(nd.find_objects(idx),1):
        sl=tuple(slice(max(0,x.start-2),min(size,x.stop+2)) for x,size in zip(rect,z.shape))
        m=idx[sl]==k
        border=nd.binary_dilation(m)&~m
        rim=base[sl]&border&np.isfinite(z[sl])
        if rim.sum()<3 or rim.sum()<.55*border.sum() or (rim&path[sl]).sum()<.55*rim.sum():continue
        r,c=np.where(rim); zz=z[sl][rim]
        design=np.c_[r*.5,c*.5,np.ones(len(r))]
        plane,_,rank,_=np.linalg.lstsq(design,zz,rcond=None)
        if rank<3 or np.linalg.norm(plane[:2])>.2:continue
        dev=abs(design@plane-zz)
        if np.percentile(dev,90)>.28 or dev.max()>.65:continue
        # Reject a height jump along the rim, regardless of plan area.
        hi=nd.maximum_filter(np.where(rim,z[sl],-np.inf),3)
        lo=nd.minimum_filter(np.where(rim,z[sl],np.inf),3)
        if np.max(hi-lo)>.48:continue
        i,j=np.nonzero(m);N=len(i)
        cell=np.full(m.shape,-1,int);cell[i,j]=np.arange(N)
        rr=i[:,None]+[-1,0,1,0];cc=j[:,None]+[0,1,0,-1]
        other=cell[rr,cc];known=rim[rr,cc];ia,ib=np.nonzero(other>=0)
        diagonal=((other>=0)|known).sum(1)
        B=np.where(known,z[sl][rr,cc],0).sum(1)
        A=coo_matrix((np.r_[diagonal,-np.ones(len(ia))],(np.r_[np.arange(N),ia],np.r_[np.arange(N),other[ia,ib]])),shape=(N,N))
        H=spsolve(A.tocsr(),B)
        if np.max(abs(H-(i*.5*plane[0]+j*.5*plane[1]+plane[2])))>.55:continue
        assert H.min()>=zz.min()-.001 and H.max()<=zz.max()+.001
        hist=np.bincount(labels[sl][rim],minlength=8);t=hist.argmax()
        if t in [2,4,5] and hist[t]>.67*len(r):kind[sl][m]=t
        pred[sl][m]=H
    return pred,kind
def test():
    y,x=np.mgrid[-30:31,-30:31]*.5
    holes=x**2+y**2<=9
    def one(z,base=~holes):
        return membrane(holes,base,z,np.full(z.shape,2),base)[0]
    plane=2+x*.1-y*.04
    assert np.max(abs(one(plane)[holes]-plane[holes]))<1e-5
    assert not np.isfinite(one((x>0)*3.)).any()
    assert not np.isfinite(one(plane,~holes&(x<0))).any()
    assert not np.isfinite(one(plane,~holes&(x>10))).any()
    data=inputs();windows=get('checks/pilot.json')['windows'];f=data['f']
    z=np.load(wk/'floor.npz')['z']
    z=np.where(data['a'],data['z'],z)
    stats=[]
    for key,(y,x) in zip([2,4,5],windows):
        sl=np.s_[y-80:y+80,x-80:x+80];yy,xx=np.indices((160,160))
        errs=[];count=0
        for radius in [2,4,6]:
            hidden=((yy%40-20)**2+(xx%40-20)**2<=(2*radius)**2)
            test=hidden&data['strong'][sl]&(f['cat'][sl]==key);count+=test.sum()
            base=f['domain'][sl]&~hidden&~data['block'][sl]
            pred,_=membrane(hidden&~data['block'][sl],base,np.where(base,z[sl],np.nan),f['cat'][sl],base&data['a'][sl])
            good=np.isfinite(pred)&test
            errs+=abs(pred[good]-data['z'][sl][good]).tolist()
        print(key,len(errs),count,np.percentile(errs,[50,90,99]) if errs else 'empty')
        assert len(errs)>100 and np.percentile(errs,90)<=.3
        stats.append([key,len(errs),count,np.percentile(errs,90)])
    dump('checks/membrane.json',dict(stats=stats,src=sha(__file__),plan=sha('checks/extension.md')))
if __name__=='__main__':test()
