from land import *
from airspace import Evidence
from common import Scene,base,decode,groupfile,tile_name
from geo import test_ground,sample
from finalize import strip
from structure import seams
import shutil
def split_old(src,g,used):
    # Old triangles are immutable as planes. Subdivide only their shared boundary edges.
    H,W=used.shape
    old=np.full((H,W),np.nan)
    geos=[]
    for m,v,t,p in decode(src,'terrain'):
        xy=np.rint((v[:,:2]-g.origin)/g.s).astype(int)
        old[xy[:,1],xy[:,0]]=v[:,2]
        geos.append((m,v,t,xy))
    for idx,(m,v,t,xy) in enumerate(geos):
        for _ in range(48):
            P=xy[t]
            D=np.roll(P,-1,axis=1)-P
            sel=np.all(D==0,axis=2)
            widths=np.max(abs(D),axis=2)
            hit=np.zeros(len(t),bool)
            out=[];vs=[];newpts=[];created=0
            for length in np.unique(widths[widths>1]):
                r,j=np.where((widths==length)&np.any(D==0,axis=2)&~hit[:,None])
                if not len(j):continue
                u=np.arange(1,length)
                y=P[r,j,None,:]+np.sign(D[r,j,None,:])*u[None,:,None]
                good=used[y[:,:,1],y[:,:,0]]
                a,b=np.where(good)
                if not len(a):continue
                _,sel=np.unique(r[a],return_index=True)
                a=a[sel];b=b[sel]
                pts=y[a,b]
                ii=r[a];jj=j[a];hit[ii]=True
                A,B,C=[t[ii,(jj+k)%3] for k in range(3)]
                z=v[A,2]+(v[B,2]-v[A,2])*(b+1)/length
                old[pts[:,1],pts[:,0]]=z
                new=np.arange(len(pts))+len(v)+created;created+=len(pts)
                vs.append(np.c_[g.origin+pts*g.s,z]);newpts.append(pts)
                out.extend([np.c_[A,new,C],np.c_[new,B,C]])
            if not hit.any():break
            v=np.vstack([v,*vs]);xy=np.vstack([xy,*newpts]);t=np.vstack([t[~hit],*out])
        else:raise ValueError('subdivision did not terminate')
        geos[idx]=(dict(strip(m),source='baseline'),v,t,None)
    return geos,old
def vertices(g,i,j):
    return (i[:,None]+[0,0,1,1])*(g.w+1)+(j[:,None]+[0,1,1,0])
def attached(g,f,status):
    # Reliable geometry must remain connected even when the optional layer is hidden.
    for k in [2,3]:
        mask=(status==k) if k==2 else (status>0)
        labels,n=nd.label(mask)
        near=mask&nd.binary_dilation(f['domain'])
        keep=np.zeros(n+1,bool);keep[labels[near]]=True
        bad=mask&~keep[labels]
        status[bad]=3 if k==2 else 0
def resolve(data,q,src):
    g=data['g'];f=data['f']; shape=g.shape
    H,W=g.h+1,g.w+1
    status=np.zeros(shape,'u1'); center=np.zeros(shape);cat=np.zeros(shape,'u1')
    r,c=q['r'],q['c'];status[r,c]=q['status'];center[r,c]=q['pred'];cat[r,c]=q['kind']
    used=np.zeros(H*W,bool);used[vertices(g,*np.nonzero(status))]=True
    _,old=split_old(src,g,used.reshape(H,W))
    fixed=old.ravel();sight=Evidence()
    for _ in range(50):
        attached(g,f,status)
        i,j=np.nonzero(status);u=vertices(g,i,j)
        # Old edge values win, reliable faces have priority over display-only neighbours.
        Z=fixed.copy()
        for k in (2,3):
            ok=status[i,j]==k
            uu,inv=np.unique(u[ok],return_inverse=True)
            zz=np.bincount(inv.ravel(),np.repeat(center[i[ok],j[ok]],4))/np.bincount(inv.ravel())
            Z[uu]=np.where(np.isfinite(Z[uu]),Z[uu],zz)
        h=Z[u]
        mid=(h[:,0]+h[:,2])*.5
        error=abs(mid-center[i,j])
        grade=np.max(abs(h-np.roll(h,1,axis=1)),axis=1)/g.s
        pt=np.c_[g.xy(i,j),mid]
        conflict=sight.free(pt,hard=True)|sight.free(pt-[0,0,.5],hard=True)
        fail=(grade>.52)|(error>.24)|conflict
        demote=(status[i,j]==2)&((grade>.32)|(error>.10))
        if not (fail|demote).any():break
        status[i[demote],j[demote]]=3;status[i[fail],j[fail]]=0
    else:raise ValueError('no convergence')
    assert np.isfinite(mid).all()
    used[:]=False;used[u]=True
    base,actual=split_old(src,g,used.reshape(H,W))
    idx=used&np.isfinite(actual.ravel());assert np.allclose(Z[idx],actual.ravel()[idx],atol=1e-5,rtol=0)
    print('final area',np.bincount(status[i,j])/4,'max slope',grade.max(),'max fit shift',error.max())
    return base,status,cat,Z,mid
def meshes(g,status,cat,Z,tile):
    labels,_=nd.label(status>0)
    i,j=np.nonzero(status); k=status[i,j]; types=cat[i,j]
    xy=g.xy(i,j);ij=np.floor(xy/tile).astype(int)
    parts,ids=np.unique(np.c_[k,types,ij],axis=0,return_inverse=True)
    for n,(s,a,_,_) in enumerate(parts):
        idx=np.flatnonzero(ids==n)
        rows=i[idx];cols=j[idx]
        v,u=np.unique(vertices(g,rows,cols),return_inverse=True)
        u=u.reshape(-1,4)
        t=u[:,[[0,1,2],[2,3,0]]].reshape(-1,3)
        y,x=np.divmod(v,g.w+1)
        vertices3d=np.c_[g.origin+np.c_[x,y]*g.s,Z[v]]
        source='inferred_reliable' if s==2 else 'inferred_uncertain'
        yield (dict(id='D%04d'%(n+1),cat=a,tile=tile_name(xy[idx[0]],tile),xy=xy[idx].mean(0),area=len(idx)*g.s**2,source=source,uncertain=bool(s==3),patches=np.unique(labels[rows,cols])),vertices3d,t,None)
def assemble():
    lock=get('checks/merged.json');assert lock['result']==sha('checks/merged.npz') and lock['pilot']==sha('checks/pilot.json')
    data=inputs();g=data['g'];f=data['f']
    src=Scene();src.work=wk;s=Scene()
    assert s.work.resolve()!=wk.resolve()
    for name in ['evidence.json','train.json','base.npz','footprints.json','levels.json','levels.npz','buildings.json','buildings.npz','vehicles.json','vehicles.npz','template-faces.npz','trees.npz','trees.json','tracked.npz','car_solutions.json','elevated.npz']:
        shutil.copyfile(wk/name,s.work/name)
    q=dict(np.load('checks/merged.npz'))
    basegeo,status,cat,Z,mid=resolve(data,q,src)
    old=f['domain'].copy();take=status>0
    assert not (take&(~data['inside']|data['block']|old)).any()
    status_v3=status.copy()
    source=np.where(old,np.where(data['a'],1,4),status).astype('u1')
    patch,n=nd.label(take)
    np.savez(s.work/'provenance.npz',source=source,patch=patch,original=old,observed=data['a'],protected=data['block'],external=data['exterior'])
    added=list(meshes(g,status,cat,Z,s.config['tile_m']))
    for k in [2,3]:
        chosen=(status==k) if k==2 else take
        geos=basegeo+[a for a in added if k==3 or not a[0]['uncertain']]
        groupfile(s,'terrain',geos)
        f['domain']=old|chosen
        f['cat'][chosen]=cat[chosen]
        f['grade'][take]=mid
        f['under'][chosen]=True
        f['estimated_class'][chosen]=cat[chosen]!=0
        np.savez(s.work/'ground.npz',**f)
        test_ground(s)
        z=np.load(s.work/'floor.npz')['z'];z0=np.load(wk/'floor.npz')['z']
        diff=abs(z[old]-z0[old]);print('max inherited grid delta',diff.max())
        assert diff.max()<.00025
        print('topology',seams(g,f['domain'],decode(s,'terrain')))
        if k==2:
            # Only the trusted layer is used to decide contact. Preserve identity and XY.
            roots=get(wk/'trees.json');stems=[stem for m in roots for stem in m['stems']]
            pts=np.array([q['xy'] for q in stems]);heights=sample(s,pts)
            oldheights=np.array([q['z'] for q in stems])
            delta=np.where(np.isfinite(heights),heights-oldheights,0)
            print('stems new',sum(np.isfinite(heights)),abs(delta).max())
            rows=[];j=0
            for m,v,t,p in decode(src,'trees'):
                ix=np.flatnonzero(p>0)[:62*len(m['stems'])].reshape(-1,62)
                for a,ii in zip(m['stems'],ix,strict=True):
                    assert abs(v[ii[32],2]-a['z'])<.0001
                    dz=delta[j]
                    if abs(dz)>1e-4:
                        v[ii[:16],2]+=dz;v[ii[16:24],2]+=.46*dz;v[ii[32],2]+=dz
                        v[ii[34:40],2]+=.43*dz;v[ii[48:54],2]+=.43*dz;v[ii[[46,60]],2]+=.43*dz
                        a['z']+=dz
                    assert v[ii[33],2]>v[ii[32],2]+.25
                    good=bool(np.isfinite(heights[j]));a.update(on_floor=good,support='projected' if good else 'estimated')
                    j+=1
                m['grounded']=sum(a['on_floor'] for a in m['stems']);rows.append((strip(m),v,t,p))
            groupfile(s,'trees',rows)
            cars=get(wk/'vehicles.json');contacts=np.array([m['contacts'] for m in cars])
            tyre=sample(s,contacts[:,:,:2].reshape(-1,2)).reshape(len(cars),4)
            changes=0
            for row,y in zip(cars,tyre):
                n0=int(np.isfinite(y).sum());assert n0>=row['contact_count']
                changes+=int(n0>row['contact_count'])
            if changes:
                from chassis import adjust
                from repair_faces import apply
                adjust(s,False);apply(s)
            print('wheel changes',changes)
    znew=z[take];print('check center',np.max(abs(znew-mid)))
    assert np.max(abs(znew-mid))<.00025
    before_count=(data['enclosed']&take).sum()/4
    print('total patches',n,'visible',before_count,'hidden',(data['covered']&take).sum()/4)
if __name__=='__main__':assemble()
