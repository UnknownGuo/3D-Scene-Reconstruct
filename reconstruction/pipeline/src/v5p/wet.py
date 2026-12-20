"""Vote only on independently generated per-view masks. New water stays temporary."""
from basis import *
import cv2
from t12_evidence import render
METHODS=('points','box','both')
def probe(s):
    src=baseline(s);root=target(s)
    reg=np.load(root/'basins.npy')
    d,_,_,dp,fs=sources(s);o,shape=properties(rect(s));g,p,a=inputs(s)
    conf=load(root/'prompts.json');stats=load(root/'sam.json')
    assert sha(root/'prompts.json')==stats['config']
    alpha={i['key']:i['quality'] for i in stats['records']}
    mask=np.load(root/'water_votes.npz')
    old=a['w']>0
    all_masks={};records=[]
    # Use line-of-sight from measured depth and visible solid masses to avoid voting through a roof.
    render0=np.load(src/'render.npz')
    take=np.isin(render0['layer'],[0,9])&(render0['rgb'][:,0]>render0['rgb'][:,1]*1.15)&(render0['rgb'][:,0]>150)
    tri=render0['xyz'][take]+np.r_[o,0]
    for body in conf['bodies']:
        k=body['k'];h=body['level'];seed=reg==k
        region=ndi.distance_transform_edt(~seed)<=22.
        xy=cellxy(region,o)
        targets=[np.c_[xy,np.full(len(xy),h+off)] for off in [0.,-.4,.4]]
        stacks=np.zeros((3,len(xy),10),'u2')
        views=[r for r in conf['prompts'] if r['k']==k]
        accepted=[]
        for r in views:
            n=r['name'];f=fs[n];C=f[2];w,H=f[-2:]
            j=r['j'];assert n==list(fs)[j]
            mm=[]
            for method in METHODS:
                key=f'{method}_{k}_{j}'
                pred=np.unpackbits(mask[key],count=w*H).reshape(H,w)
                x0,y0,x1,y1=r['box']
                size=(x1-x0)*(y1-y0)
                # Reject a mask that floods far beyond its source projection or occupies the full photo.
                if pred.sum()<225 or pred.sum()>max(1,size)*1.45 or pred.sum()>w*H*.8 or alpha[key]<.6:
                    pred[:]=0
                mm.append(pred)
            if not any(v.any() for v in mm):continue
            rgb=cv2.imread(str(d/'images'/n),cv2.IMREAD_GRAYSCALE|cv2.IMREAD_IGNORE_ORIENTATION).astype('f')
            mean=cv2.blur(rgb,(15,15))
            std=np.sqrt(np.maximum(0,cv2.blur(rgb**2,(15,15))-mean**2))
            D=depth(dp/(n+'.geometric.bin'))
            Z=render(tri,np.zeros((len(tri),3),'u1'),f)[1] if len(tri) else np.full_like(D,1.e6)
            accepted.append(n)
            for iz,xyz in enumerate(targets):
                uv,t,ok=project(xyz,f)
                ii=np.flatnonzero(ok);x,y=uv[ii].astype(int).T
                u=(D[y,x]==0)|(D[y,x]>=t[ii]-.60)
                u&=Z[y,x]>=t[ii]-.30
                x=x[u];y=y[u];ii=ii[u]
                point,box,both=[item[y,x]>0 for item in mm]
                vote=np.int16(point)+box+both
                flat=(std[y,x]<8)&(mean[y,x]<112)&(mean[y,x]>7)
                stacks[iz,ii]+=np.stack([np.ones(len(ii)),point,box,both,vote>=2,vote>=1,flat,flat&(vote>=1),std[y,x]>20,mean[y,x]>130],axis=1).astype('u2')
        arr=np.zeros((3,*shape,10),'u2');arr[:,region,:]=stacks
        all_masks[str(k)]=arr
        candidates=[]
        for kk in [1,2,3,4]:
            cnt=arr[0,:,:,kk];vis=arr[0,:,:,0]
            m=(cnt>=2)&(cnt*2>=vis)
            candidates.append(int(m.sum()))
        records.append(dict(**body,views=accepted,ablation=candidates))
        print(s,k,len(views),len(accepted),candidates,flush=True)
    np.savez_compressed(root/'patch_votes.npz',**all_masks)
    save(root/'patch_votes.json',records)

def pick(arr,k,z,good,h,seed):
    modes=[]
    for layer in arr:
        visible,point,box,both,joint,anyvote,flat,flat_vote,textured,bright=layer.transpose(2,0,1)
        # At most one joint vote per camera even if several prompts support water.
        wet=(joint>=2)&(joint*2>=visible)&(flat_vote>=2)
        wet&=(textured*3<=visible)&(bright*4<=visible)
        wet&=~(good&(z>h+.40))
        wet&=~(good&(abs(z-h)>.24)&(joint*4<visible*3))
        lab,n=ndi.label(wet);cnt=np.bincount(lab[seed],minlength=n+1);cnt[0]=0
        wet&=cnt[lab]>=20
        modes.append(wet)
    # A height perturbation must not make the region disappear at both plausible levels.
    m=modes[0]&(modes[1]|modes[2])
    return keep(m,36),[int(t.sum()) for t in modes]

def combine(s):
    root=target(s);src=baseline(s)
    g,p,a=inputs(s);cfg=load(root/'patch_votes.json');reg=np.load(root/'basins.npy')
    stack=np.load(root/'patch_votes.npz');W={k:v for k,v in np.load(src/'water.npz').items()}
    h0=W['level'];w0=W['w'];measured=a['src']==1
    main=load(src/'water.json');new=main['bodies'];initial=len(new);stats=[]
    for body in cfg:
        k=body['k'];h=body['level'];seed=reg==k
        arr=stack[str(k)]
        m,sensitivity=pick(arr,k,p['z'],p['good'],h,seed)
        distance=ndi.distance_transform_edt(~seed)
        # A new body must have multi-camera support and an interior away from shore.
        core=ndi.binary_erosion(m,disk(2))
        if not core.any() or np.count_nonzero(core&seed)<24:continue
        # Keep high-confidence land and all existing approved water levels immutable.
        use=m&(w0==0)&(distance<=14)
        prior=seed&(w0>0)
        if prior.any():
            ids=np.unique(W['body'][prior])
            if len(ids)!=1:continue
            number=int(ids[0])
            if abs(new[number-1]['level']-h)>.001:continue
        else:
            if len(body['views'])<4 or core.sum()<60:continue
            number=len(new)+1
        # Never join two different basins. If a body has no binding, retain a land gap.
        conflict=(w0>0)&(W['body']!=number)
        use&=~ndi.binary_dilation(conflict,iterations=2)
        prior_land=np.isin(a['src'],[1,2,3])
        # A placeholder is not evidence against a higher land measurement.
        # Only relabel an existing return near water height with a strong multi-view vote.
        support=arr[0,:,:,4];visible=arr[0,:,:,0]
        allow=(support>=3)&(support*3>=visible*2)&(abs(a['h']-h)<=.30)
        blocked=int(np.sum(use&prior_land&~allow))
        use&=~prior_land|allow
        use=keep(use,5)
        if not use.any():continue
        if number>len(new):
            new.append(dict(number=number,level=h,temporary=True,n=0,multi=0,secondary_only=0,edges=[],views=[],independent_height=False))
            W['body_'+str(number-1)]=np.zeros((*m.shape,7),'u2')
        primary=W['body_'+str(number-1)]
        # Keep additional source masks distinct from the original vote tables.
        rec=dict(kept_land=blocked,source=k,number=number,level=h,all=int(m.sum()),added=int(use.sum()),reclassified_direct=int((use&measured).sum()),sensitivity=sensitivity,views=len(body['views']))
        new[number-1]['n']+=int(use.sum())
        new[number-1]['extra_votes']=body['views']
        W['body'][use]=number;w0[use]=4;h0[use]=h;W['un'][use]=False
        primary[use,0]=arr[0,:,:,0][use];primary[use,1]=arr[0,:,:,4][use]
        stats.append(rec)
    assert np.array_equal(w0==2,a['w']==2)
    assert not np.any((a['w']>0)&(w0!=a['w']))
    base=p['rgb'].astype(float)
    newmask=(w0>0)&(a['w']==0)
    col=base.copy();col[newmask]=.4*col[newmask]+[24,146,116];col[a['w']>0]=.4*col[a['w']>0]+[35,86,152]
    img(root/'water_add.png',np.concatenate([base,col],axis=1))
    for row in stats:print(row)
    print(s,'new',newmask.sum(),'previous',int((a['w']>0).sum()))
    save(root/'wet_changes.json',stats);save(root/'water.json',main)
    np.savez_compressed(root/'water.npz',**W)

if __name__=='__main__':
    for s in get_sites():probe(s);combine(s)
