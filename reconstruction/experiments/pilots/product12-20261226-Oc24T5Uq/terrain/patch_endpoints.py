"""Second-pass measurements at the physical upper endpoint, away from competing water returns."""
from sources import *
from sampler import Terrain
from clearscan import free
def pressure(site,a,t,peak,beam,proof,folder,dependencies):
    current=O/os.environ['INPUT_FOLDER'];phase=os.environ['INPUT_RAYS']
    data=np.load(bind(dependencies,QA/'paired'/phase/(site+'.npz')))
    obs=np.load(bind(dependencies,current/'qa'/(site+'_probe.npz')))
    assert str(obs['source_hash'])==sha(QA/'paired'/phase/(site+'.npz'))
    idx=obs['rows'];assert np.array_equal(idx,np.flatnonzero(data['selected']))
    xy=obs['points'];pl=obs['ray'];scores=obs['scores'];clear=obs['strong_map']
    layer=proof['level'];wet=t.mat==MAT.index('water');high=proof['near']
    # Stage 2 operates only on adjudicated rays. The near-water exclusion is
    # retained even when a below-water stereo return has abundant peer votes.
    peer=data['peer'][idx];cls=data['flag'][idx];dz=data['ground_minus_endpoint'][idx]
    other=(peer>=1)&(cls>=4)
    valid=other[:,None]&clear&obs['valid']
    rc=np.floor((xy[:,:,:2]-t.origin)*2).astype('i')
    c,r=rc.transpose(2,0,1)
    c=c.clip(0,t.shape[1]-1);r=r.clip(0,t.shape[0]-1)
    wetedge=(proof['shore']>-np.inf)|wet
    valid&=~wetedge[r,c]&(t.group[r,c]!=3)
    actual=(scores[:,1,0]>=3)&(peer>=2)
    compatible=(abs(layer[r[:,-1],c[:,-1]]-pl[:,-1,2])<=.48)
    end=valid[:,-1]&(dz>.30)&(dz<=3.5)&actual&compatible
    # Only direct, angle-supported low endpoints may replace an alleged high
    # observation in the same half-metre cell. Preserve the contradiction flag.
    low=np.full(t.shape,np.inf,'f');real=np.zeros(t.shape,bool)
    if end.any():
        yi=r[end,-1];xi=c[end,-1]
        height=pl[end,-1,2]
        np.minimum.at(low,(yi,xi),height+.025)
        real[yi,xi]=True
    # At intermediate locations the nominal depth is a free segment, not a surface.
    # Require a close raw ground layer beneath it or a spatially coherent lower peak.
    hit=valid[:,:-1]&(xy[:,:-1,2]>=pl[:,:-1,2]-.02)&actual[:,None]
    rid,cid=r[:,:-1],c[:,:-1]
    gh=layer[rid,cid];zh=pl[:,:-1,2]
    mid=.5*(t.z[...,0].astype(float)+t.z[...,2])
    limit=mid[rid,cid]-gh
    support=(abs(gh-zh)<.60)&(limit>.25)&(limit<3.)&~proof['keep'][rid,cid]
    selected=hit&support
    if selected.any():
        code=np.where(selected,np.maximum(gh-.08,np.minimum(gh+.10,zh-.08)),np.inf)
        np.minimum.at(low,(rid[selected],cid[selected]),code[selected])
    old=Terrain(site)
    h0=.5*(old.z[...,0]+old.z[...,2])
    base=np.maximum(mid-.60,h0-3.)
    # An actual matched low endpoint bounds the amount of additional downward movement.
    base=np.where(real,low-.12,base)
    base=np.where(np.isfinite(low),np.maximum(base,low-.1),mid)
    q=np.isfinite(low)&(low<mid-.01)
    target=np.where(q,low,np.inf)
    proof.update(target=real,local=np.array(True),local_floor=np.minimum(mid,base))
    proof['keep'][real]=False
    proof['keep'][~q]=True
    counts=dict(all=len(idx),upper_at_endpoint=int(clear[:,-1].sum()),same_xy_gt_2m_upper=int((clear[:,-1]&(dz>2)).sum()),
                wet_uncertain=int((clear[:,-1]&(dz>2)&(cls==3)).sum()),target_qualified=int(end.sum()),target_over_2m=int((end&(dz>2.)).sum()),
                target_cells=int(real.sum()),intermediate_samples=int(selected.sum()),total_cells=int(q.sum()))
    np.savez_compressed(folder/(site+'_focus.npz'),end=end,selected=selected,coords=rc,idx=idx,actual=actual,confirmed=clear,compatible=compatible,eligible=other,excess=dz)
    print(site,'target',counts,flush=True)
    return target,np.full(t.shape,np.inf,'f'),np.zeros(t.shape,bool),proof,counts
