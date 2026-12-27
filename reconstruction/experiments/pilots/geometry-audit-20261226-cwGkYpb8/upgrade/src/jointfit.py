"""Constrained update on the actual editable B-rep. Coordinates in metres.
The optimization never sees validation heights. Preserve XY, vertical steps,
and the original material/object membership. No invented support connections.
"""
from foundation import *
from join_policy import tri,self_count
from scipy.linalg import null_space
from collections import defaultdict,Counter
from topology_base import check_geometry,tris_of
import registered
def top_id(mesh,X):
    t=tri(mesh);ix=np.flatnonzero(upward(t));t=t[ix]
    z=np.full(len(X),-np.inf);face=np.full(len(X),-1,int)
    if not len(t):return z,face
    i,j=sh.STRtree(sh.polygons(t[:,:,:2])).query(sh.points(X[:,:2]),predicate='intersects')
    a,b,c=t[j].transpose(1,0,2);n=np.cross(b-a,c-a)
    h=a[:,2]-np.sum((X[i,:2]-a[:,:2])*n[:,:2],1)/n[:,2]
    np.maximum.at(z,i,h);keep=h==z[i];face[i[keep]]=ix[j[keep]]
    return z,face

def heights(parts,X):
    t=np.vstack([tri(q) for k,q in parts.items() if k=='roof' or k.startswith('unit')])
    return roofs_at(t,X)
def update(parts,X,mode='linked'):
    v,f,tags=parts['roof'];v=v.astype(float);f=f.astype('i')
    idx=np.flatnonzero(upward(v[f]))
    need(len(idx) and len(X)>=8,'empty or unsupported roof')
    tag=tags.copy().astype(int)
    # Curved hosts retain their analytic section. Use one vertical translation
    # instead of treating individual facets of an arch as separate planes.
    curved=any(k.startswith('unit') for k in parts) or len(np.unique(tag[idx]))>42
    if curved:tag[:]=0
    uniq,inv=np.unique(tag[idx],return_inverse=True);m=len(uniq);D=3*m
    xy0=v[f[idx]].reshape(-1,3)[:,:2].mean(0)
    plane=lambda x:np.column_stack((x[:,:2]-xy0,np.ones(len(x))))
    H=plane(v);own=defaultdict(set);walls=set(map(tuple,parts['wall'][0]))
    for face,j in zip(f[idx],inv):
        for k in face:own[tuple(v[k])].add(j)
    row=[];vv=np.zeros((len(v),D));links=set()
    for k,u in enumerate(v):
        adj=sorted(own.get(tuple(u),[]))
        if not adj:continue
        j=adj[0];vv[k,3*j:3*j+3]=H[k]
        if mode!='rim' and tuple(u)in walls:row.append(vv[k].copy())
        for l in adj[1:]:
            links.add((j,l));a=vv[k].copy();a[3*l:3*l+3]-=H[k];row.append(a)
    # A delta plane per patch. Continuity is enforced as exact equalities in
    # a null space at ALL common vertices, including T-junctions.
    if curved:row.extend(np.eye(D)[:2])
    C=np.array(row).reshape(-1,D)
    Z=null_space(C,rcond=1.e-10) if len(row) else np.eye(D)
    surf,face=top_id(parts['roof'],X);take=face>=0
    need(take.sum()>=8,'no support')
    x=X[take];h=surf[take];p=np.searchsorted(uniq,tag[face[take]])
    A=np.zeros((len(x),D));A[np.arange(len(x))[:,None],3*p[:,None]+np.arange(3)]=plane(x)
    V=vv@Z;basis=A@Z;rhs=x[:,2]-h
    # Limit extrapolation, especially on small wings; penalty in physical units.
    reg=V.T@V*.12+Z.T@np.diag(np.tile([9.,9.,.001],m))@Z
    if mode=='regularized':
        for j,l in links:
            delta=Z[3*j:3*j+2]-Z[3*l:3*l+2]
            reg+=5.*delta.T@delta
        reg+=Z.T@np.diag(np.tile([18.,18.,0.],m))@Z
    units={};hosts={}
    for name,q in parts.items():
        if not name.startswith('unit'):continue
        z,fi=top_id(q,x);keep=fi>=0
        # Footprint overlap is not physical support.
        b=q[0];lo=b[:,2].min();hi=b[:,2].max()
        gaps=lo-h[keep]
        hosts[name]=dict(crossed_labels=sorted(map(int,set(tags[face[take][keep]]))),n=int(keep.sum()),
            measured_support='unknown',nominal_gap_min_m=float(gaps.min()) if len(gaps) else None,
            nominal_gap_max_m=float(gaps.max()) if len(gaps) else None,provenance='inferred')
        units[name]=[z,0.,max(.0,min(.18,(hi-lo)*.32))]
    beta=np.zeros(Z.shape[1]);rounds=[]
    for it in range(5):
        design=basis@beta
        if mode=='host' or not units:hit=np.zeros(len(x),bool)
        else:
            high=np.max([q[0]+q[1]for q in units.values()],axis=0)
            hit=high>h+design
        # Robust IRLS shell fit. Do not pull the shell towards the ducts.
        error=rhs-design
        w=(~hit)/np.sqrt(1.+(error/.14)**2)
        if w.sum()>6 and len(beta):
            beta=np.linalg.solve((basis.T*w)@basis+reg,basis.T@(w*rhs))
            bound=np.max(abs(V@beta));beta*=min(1.,.24/max(bound,1.e-8))
        for name,q in units.items():
            if mode=='host':continue
            z,old,cap=q
            supported=hit&np.isfinite(z)&(abs(z+old-x[:,2])<.50)
            if supported.sum()>=8:
                q[1]=float(np.clip(np.median(x[supported,2]-z[supported]),-cap,cap))
        est=h+basis@beta
        if units and mode!='host':est=np.maximum(est,np.max([q[0]+q[1]for q in units.values()],0))
        loss=np.hypot(.14,est-x[:,2]).sum()+.005*(len(units) if mode!='host' else 0)
        rounds.append(dict(iteration=it,objective=loss,covered=nobs(hit)))
    delta=V@beta
    if len(C):need(np.max(abs(C@Z@beta))<1.e-6,'inconsistent ridge')
    # Prevent a vertical interval in an original step or shoulder from inverting.
    a,b=np.vstack((f[:,[0,1]],f[:,[1,2]],f[:,[0,2]])).T
    vertical=(np.max(abs(v[a,:2]-v[b,:2]),1)<1.e-5)&(abs(v[a,2]-v[b,2])>1.e-6)
    dz=(v[a,2]-v[b,2])[vertical];dd=(delta[a]-delta[b])[vertical]
    scale=min(1.,.8/max(1.e-8,float(np.max(-dd/dz,initial=0.))))
    cand={name:tuple(a.copy() for a in q) for name,q in parts.items() if mode!='host' or not name.startswith('unit')}
    cand['roof'][0][:,2]=v[:,2]+delta*scale
    if mode=='rim':
        mapped={tuple(x):y[2]for x,y in zip(v,cand['roof'][0]) if tuple(x)in walls and tuple(x) in own}
        for i,x in enumerate(cand['wall'][0]):
            if tuple(x) in mapped:x[2]=mapped[tuple(x)]
    for name,q in units.items():
        if name in cand:
            uv=cand[name][0];top=uv[:,2].max();uv[abs(uv[:,2]-top)<1.e-5,2]+=q[1]
            hosts[name]['top_adjustment_m']=q[1]
    return cand,dict(mode=mode,n_training=len(X),n_covered=int(take.sum()),planes=m,coincidence_constraints=len(row),dof=Z.shape[1],
        max_dz_m=float(np.max(abs(delta*scale))),step_scale=scale,shared_pairs=len(links),curved_translation=curved,attachments=hosts,iterations=rounds)
def nobs(x):return int(np.count_nonzero(x))
def checked(parts,X,mode='linked'):
    result,audit=update(parts,X,mode)
    info=check_geometry(result)
    need(info['closed'],'open surface')
    audit.update(closed=info['closed'],regular=info['regular'],volume=info['volume'])
    return result,audit
