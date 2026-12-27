"""Supplementary export if no review camera exists. It cannot yield a review metric."""
from measure_refined import *
from receipts import split
def run(q):
    meta=load(q/'source.json');c,cam=setup(meta['site'],meta['bid'])
    need(meta['blend']==digest('model.blend') and meta['mesh']==digest('readback.npz') and meta['job']==digest('job.json'),'source drift')
    frames=meta['framebook'];need(frames and all(r['role']=='primary' for r in frames),'only for absent review')
    fit=load(q/'fit3.json');obs=fit['objects'];v,f,m,t=pixelcheck.model('.',c)
    V,F,labels=mesh(obs);faces=np.vstack((f,F+len(v)))
    alt=alternate(obs);VA,FA,labelsA=mesh(alt)
    need(np.array_equal(F,FA) and np.array_equal(labels,labelsA),'alternate changed faces')
    lut=np.r_[np.full(len(f),-1),labels]
    sums=np.zeros((len(obs),2));per=[[[] for i in obs] for _ in range(2)]
    scored=[];best=-1
    for row in frames:
        name=row['name'];need(row['i']==cam.index[name] and views.get_role(name)=='primary','not primary')
        C=cam.cams[name].copy();x,y,b,r=map(int,row['crop'])
        C['shape']=(r-y,b-x);C['K']=C['K'].copy();C['K'][:2,2]-=[x,y]
        d=cam.depth(name)[y:r,x:b];a,_=pixelcheck.render(C,v,f)
        trials=[pixelcheck.render(C,np.vstack((v,u)),faces) for u in (V,VA)]
        i,j=[np.where(ids>=0,lut[ids],-1) for z,ids in trials]
        owner=np.where(i>=0,i,j);valid=(owner>=0)&(d>0)&np.isfinite(d)
        ids=owner[valid];orig=np.abs(a[valid]-d[valid])
        for k,(z,_) in enumerate(trials):
            err=np.abs(z[valid]-d[valid]);loss=np.minimum(err,2.)
            sums[:,k]+=np.bincount(ids,weights=loss+.25*(loss>.30),minlength=len(obs))
            for n in np.unique(ids):per[k][n].append(np.vstack((orig[ids==n],err[ids==n])))
        if len(ids)>best:best=len(ids);chosen=(name,row['i'],C,(x,y,b,r))
        scored.append(dict(frame=row['i'],phase='primary',pixels=len(ids)))
    for i,o in enumerate(obs):
        u,v1=sums[i];sel=bool(v1+1e-5<u and 'variant'in alt[i]['evidence']);s=describe(per[int(sel)][i])
        if sel:obs[i]=o=alt[i]
        o.update(choice=dict(cost=[u,v1],alternate=sel),primary=s,review=describe([]),
                 active=not demote(s) and not equipment_risk(o,s))
        o['state']='unscored_no_review' if o['active']else 'regression'
    pri,rev=split(frames,cam.receipts)
    save(q/'fit_depth_sources.json',pri);save(q/'review_sources.json',rev)
    name,frame,C,(x,y,b,r)=chosen
    im=cam.image(name)[y:r,x:b]
    need(all(meta['receipts'][name].get(k)==h for k,h in cam.receipts[name].items()),'new source')
    assert cv2.imwrite(str(q/'photo.jpg'),im,[cv2.IMWRITE_JPEG_QUALITY,95])
    np.savez(q/'camera.npz',**C)
    v,f,m,t=pixelcheck.model('.',c,preview=True)
    V,F,labels=mesh([o for o in obs if o['active']]);z,idx=pixelcheck.render(C,np.vstack((v,V)),np.vstack((f,F+len(v))))
    lut=np.r_[np.full(len(f),-1),labels];ids=np.where(idx>=0,lut[idx],-1)
    out=paint(im,ids,np.array([[29,182,243],[234,154,50],[132,211,49],[224,106,197]],dtype='f'),z)
    for k in ('visible_overlay.png','overlay.png'):assert cv2.imwrite(str(q/k),out)
    save(q/'metrics.json',dict(scores=dict(retained=describe([]),review=describe([])),frames=scored,selected=frame,role='primary illustration only',unscored=True,all_objects=len(obs),kept=sum(o['active'] for o in obs),kinds=Counter(o['kind'] for o in obs if o['active']),parts=sum(len(o['parts']) for o in obs if o['active']),deferred=len(fit['rejected']),source_hash=meta['blend'],independent_acceptance=False))
    save(q/'assembly.json',fit)
if __name__=='__main__':run(Path(sys.argv[1]).resolve())
