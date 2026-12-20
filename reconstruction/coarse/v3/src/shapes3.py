"""Additional stress diagnostic; no write back into fitting. Transplant natural gaps into held out neighbourhoods."""
from membrane import *
def assess():
    d=inputs();f=d['f'];cat=f['cat'];a=d['a'];strong=d['strong'];e=d['d']['e']
    approved=np.load('work/A/provenance.npz')['source']
    patches,count=nd.label(d['inside']&~d['block'])
    sizes=np.bincount(patches.ravel())
    boxes=nd.find_objects(patches)
    rng=np.random.default_rng(319)
    basez=np.where(a,d['z'],np.load(wk/'floor.npz')['z'])
    records=[]
    # Deterministic sample across all sizes. Allocate the nearest strong candidate in another 80-m block.
    domain=np.zeros_like(a)
    for i,j in get('checks/pilot.json')['windows']:domain[i-80:i+80,j-80:j+80]=True
    for lo,hi in [(1,16),(17,100),(101,400),(401,100000)]:
        ids=np.flatnonzero((sizes>=lo)&(sizes<=hi)&(np.arange(len(sizes))>0))
        for k in rng.choice(ids,min(len(ids),70),replace=False):
            rect=boxes[k-1]
            di,dj=np.nonzero(patches[rect]==k);di-=int(di.mean());dj-=int(dj.mean())
            i=int((rect[0].start+rect[0].stop)/2);j=int((rect[1].start+rect[1].stop)/2)
            centers=np.stack([i+rng.integers(-420,421,size=150),j+rng.integers(-420,421,size=150)],1)
            r,c=centers.T
            good=(r+di.min()>40)&(c+dj.min()>40)&(r+di.max()<a.shape[0]-40)&(c+dj.max()<a.shape[1]-40)&(np.hypot(r-i,c-j)>180)
            r=r[good];c=c[good]
            if not len(r):continue
            Y,X=r[:,None]+di,c[:,None]+dj
            ok=(~domain[Y,X]).all(1)&(strong[Y,X].mean(1)>.45)&(~d['block'][Y,X]).all(1)
            if not ok.any():continue
            x,y=X[ok][0],Y[ok][0]
            domain[y,x]=True
            sl=np.s_[y.min()-38:y.max()+39,x.min()-38:x.max()+39];u=y-sl[0].start;v=x-sl[1].start
            target=np.zeros_like(a[sl]);target[u,v]=True
            mask=target&strong[sl];rr,cc=np.nonzero(mask)
            b=d['block'][sl]
            base=f['domain'][sl]&~target&~b
            zref=d['z'][sl][mask]
            q=fit(rr,cc,np.where(target,np.nan,d['z'][sl]),a[sl]&~target,b,cat[sl])
            m,_=membrane(target,base,np.where(base,basez[sl],np.nan),cat[sl],base&a[sl])
            result=np.where(q['status']==2,q['pred'],np.where(np.isfinite(m[mask]),m[mask],np.where(q['status']==3,q['pred'],np.nan)))
            typ=np.where(q['status']==2,2,np.where(np.isfinite(result),3,0))
            records.append(np.c_[np.full(len(rr),int(k)),np.full(len(rr),lo),typ,result-zref,cat[sl][mask]])
    out=np.vstack(records)
    np.save('checks/shapes.npy',out)
    for lo in [0,1,17,101,401]:
        y=out if not lo else out[out[:,1]==lo]
        print('shape',lo,len(np.unique(y[:,0])),len(y))
        for typ in [2,3]:
            sub=y[y[:,2]==typ]
            if len(sub):
                err=abs(sub[:,3])
                print(typ,len(err),np.percentile(err,[50,90,99]),(err>.30).sum(),len(np.unique(sub[:,0])))
if __name__=='__main__':assess()
