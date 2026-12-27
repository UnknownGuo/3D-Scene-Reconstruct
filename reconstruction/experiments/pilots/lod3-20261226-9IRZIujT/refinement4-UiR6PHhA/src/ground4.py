"""Recover a lower support deck from sparse individual primary view clouds.
Single near-nadir observations require the independently estimated peer support height."""
from rays4 import *
def sparse_level(r,centres,height,verbose=False,peer=None):
    tree=cKDTree(centres);pts=[];frame=[];vertical={}
    for f,C in primary(r.q,False):
        vertical[f['i']]=float(f['dir'][2]);d=C['z'];y,x=np.where(np.isfinite(d)&(d>0))
        a=(np.c_[x+.5,y+.5,np.ones(len(x))]@np.linalg.inv(C['K']).T*d[y,x,None])@C['R']+C['C']
        dt=height-a[:,2];sel=(dt>.64)&(dt<2.85)
        xy=r.local(a[sel]);delta=dt[sel]
        good=(tree.query(xy)[0]<3.6)&(abs(r.roof(xy)-r.zz)<.14)&(r.distance(xy)<.01)
        if good.sum()==0:continue
        if verbose:print(f['i'],len(a),good.sum(),Counter(int(v)for v in (np.round(delta[good]*10))).most_common(4))
        pts.append(np.c_[xy[good],delta[good]]);frame.extend([f['i']]*int(good.sum()))
    if not pts:return
    data=np.vstack(pts);frame=np.array(frame);profiles=[]
    for candidate in np.arange(1.24,2.28,.02):
        sel=np.abs(data[:,2]-candidate)<.096
        if sel.sum()<44:continue
        a,b=np.unique(frame[sel],return_counts=True)
        trusted=a[b>=5]
        if not len(trusted):continue
        steep=max(vertical[j]for j in trusted)
        if steep<.50:continue
        if len(trusted)<2 and (peer is None or steep<.86 or abs(candidate-peer)>.295 or sel.sum()<70):continue
        if peer is not None and abs(candidate-peer)>.46:continue
        cells=len(np.unique(np.rint(data[sel,:2]/.12),axis=0))
        if cells<20:continue
        evidence=(sum(np.sqrt(n)*vertical[i]**2 for i,n in zip(a,b)if n>=5)**.67)*cells**.33
        if peer is not None:evidence/=1+abs(candidate-peer)*.6
        profiles.append((evidence,candidate,trusted,cells))
    if not profiles:return
    rating,z,fids,cells=max(profiles)
    values=data[np.abs(data[:,2]-z)<.11,2]
    med=float(np.median(values))
    return dict(z=height-med,barrel_clearance=med,n=int(len(values)),local_n=len(data),cameras=fids,occupied_bins_12cm=int(cells),
                spread=np.median(abs(values-med)),source='sparse_primary_backprojection'if len(fids)>1 else'sparse_depth_with_peer_prior',peer_clearance=peer)
if __name__=='__main__':
 for key in sys.argv[1:]:
    q=DATA/key;r=Roof(q);g=load(q/'rows.json');m=g['model']
    print(key,sparse_level(r,np.array([a['xy']for a in g['machines']]),m['z'],True))
