from land import *
def bracket(holes,base,z,labels):
    # A winding gap may have no single plane. Accept only locally bracketed estimates.
    out=np.full(z.shape,np.nan)
    kind=np.zeros_like(labels)
    lab,num=nd.label(holes)
    inside=np.zeros(num+1,bool)
    for k,region in enumerate(nd.find_objects(lab),1):
        sl=tuple(slice(max(0,r.start-1),r.stop+1) for r in region)
        group=lab[sl]==k;ring=nd.binary_dilation(group)&~group
        inside[k]=(ring&base[sl]).sum()>.52*ring.sum()
    holes=inside[lab]
    i,j=np.where(holes)
    for start in range(0,len(i),2500):
        r=i[start:start+2500];c=j[start:start+2500];N=len(r)
        n=32;theta=np.arange(n)*np.pi*2/n
        active=np.ones((N,n),bool)
        X=np.zeros((N,n));Y=X.copy();D=np.zeros((N,n));H=np.zeros_like(D);K=np.zeros_like(D)
        for a in range(1,37):
            dr=np.rint(np.sin(theta)*a).astype(int);dc=np.rint(np.cos(theta)*a).astype(int)
            R=np.clip(r[:,None]+dr,0,z.shape[0]-1);C=np.clip(c[:,None]+dc,0,z.shape[1]-1)
            good=active&base[R,C]
            b,t=np.where(good)
            X[b,t]=dc[t]*.5;Y[b,t]=dr[t]*.5
            D[b,t]=np.hypot(dr[t],dc[t])*.5
            H[b,t]=z[R[b,t],C[b,t]];K[b,t]=labels[R[b,t],C[b,t]]
            active&=holes[R,C]
            if not active.any():break
        A,B=np.split(D,2,axis=1);U,V=np.split(H,2,axis=1)
        span=A+B;valid=(A>0)&(B>0)
        W=valid/(1+span)**2
        tilt=np.where(valid,abs(V-U)/np.maximum(span,1),0)
        pair=(A*V+B*U)/np.maximum(span,1)
        norm=np.maximum(W.sum(1),1e-7)
        pred=(W*pair).sum(1)/norm
        dev=np.sqrt((W*(pair-pred[:,None])**2).sum(1)/norm)
        nearest=np.where(valid,span,1000).min(1)
        agree=((tilt<.17)*W).sum(1)/norm
        # Strong observed differences must not become a ramp.
        steep=((abs(V-U)>.48)&(tilt>.18)&valid).any(1)
        ok=(valid.sum(1)>=4)&(dev<.165)&(agree>.90)&(nearest<=18)&~steep
        # Correct angular quantization by fitting a local plane through actual support coordinates.
        design=np.stack([X,Y,np.ones_like(X)],2)
        weight=np.tile(W,(1,2))/np.maximum(.5,D)
        m=design.swapaxes(1,2)*weight[:,None,:]
        coeff=np.linalg.solve(m@design+np.eye(3)*1e-11,m@H[:,:,None])[:,:,0]
        ok&=(np.linalg.norm(coeff[:,:2],axis=1)<.22)&(abs(coeff[:,2]-pred)<.12)
        pred=coeff[:,2]
        out[r[ok],c[ok]]=pred[ok]
        votes=np.stack([((K==k)*np.tile(W,(1,2))).sum(1) for k in (2,4,5)],axis=1)
        kinds=np.array([2,4,5])[votes.argmax(1)];kinds[votes.max(1)<1.3*norm]=0
        kind[r[ok],c[ok]]=kinds[ok]
    return out,kind
