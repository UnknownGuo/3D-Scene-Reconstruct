from rim3 import extend
from land import *
from visibility_browse import Evidence
from common import Scene,decode,groupfile
from build3 import split_old,vertices,meshes,attached
from geo import test_ground
from structure import seams
import shutil
def preview():
    assert get('browse/checks/gate.json')['script']==sha('src/rim3.py')
    a=inputs();g=a['g'];f=a['f'];src=Scene();dest=Scene();dest.work=Path('browse/work/A')
    original=np.load(src.work/'floor.npz')['z'];domain=np.isfinite(original)
    safe=a['inside']&~a['water']
    # Treat wall columns as limits of the low surface, not evidence of a ground height.
    z=np.where(a['a'],a['z'],np.load(wk/'floor.npz')['z'])
    p,cat=extend(safe,f['domain']&~a['water'],z,f['cat'])
    from opposite import bracket
    assert get("browse/checks/opposite.json")["script"]==sha("src/opposite_test.py")
    extra,material=bracket(safe,f["domain"]&~a["water"],z,f["cat"])
    use=np.isfinite(extra)&~np.isfinite(p);p[use]=extra[use];cat[use]=material[use]
    allowed=safe&~domain&np.isfinite(p)&(abs(p-a['d']['terrain'])<.85)
    h=np.load(wk/'elevated.npz')['height']
    allowed&=~(h<p+1.5)
    print('proposed',allowed.sum()/4)
    srcF=dict(np.load(src.work/'ground.npz'))
    # Exclude support from high surfaces, refuse any abrupt transition.
    H,W=g.h+1,g.w+1;used=np.zeros(H*W,bool)
    used[vertices(g,*np.nonzero(allowed))]=True
    _,old=split_old(src,g,used.reshape(H,W))
    fixed=old.ravel();sight=Evidence()
    status=allowed.astype('u1')*3
    for it in range(80):
        attached(g,srcF,status)
        i,j=np.nonzero(status);u=vertices(g,i,j)
        vv,order=np.unique(u,return_inverse=True)
        m=np.bincount(order.ravel(),np.repeat(p[i,j],4))/np.bincount(order.ravel())
        Z=fixed.copy();Z[vv]=np.where(np.isfinite(Z[vv]),Z[vv],m)
        q=Z[u]
        mid=(q[:,0]+q[:,2])/2
        error=abs(mid-p[i,j])
        grade=np.max(abs(q-np.roll(q,1,axis=1)),axis=1)/g.s
        pt=np.c_[g.xy(i,j),mid]
        assert (sight.col[i,j]>=0).all()
        conflict=sight.free(pt,hard=True)|sight.free(pt-[0,0,.5],hard=True)
        fail=(grade>.52)|(error>.24)|conflict|(h[i,j]<mid+1.5)
        if not fail.any():break
        status[i[fail],j[fail]]=0
    else:raise ValueError('no convergence')
    assert len(i) and np.isfinite(mid).all()
    used[:]=False;used[u]=True
    base,actual=split_old(src,g,used.reshape(H,W))
    idx=used&np.isfinite(actual.ravel());assert np.allclose(Z[idx],actual.ravel()[idx],atol=1e-5,rtol=0)
    for row,v,t,_ in base:
        row['source']='baseline' if row['id'][0]=='G' else ('inferred_uncertain' if row['uncertain'] else 'inferred_reliable')
    add=list(meshes(g,status,cat,Z,src.config['tile_m']))
    for row,v,t,_ in add:
        row['id']='X'+row['id'][1:];row['source']='display'
    groupfile(dest,'terrain',base+add)
    take=status>0
    assert not (take&(~safe|domain|a['exterior']|~a['d']['valid']|f['building'])).any()
    srcF['grade'][i,j]=mid;srcF['cat'][take]=cat[take];srcF['domain'][take]=True
    srcF['under'][take]=True;srcF['estimated_class'][take]=cat[take]!=0
    np.savez(dest.work/'ground.npz',**srcF)
    np.savez(dest.work/'display.npz',mask=take,patch=nd.label(take)[0],walls=a['block']&take)
    test_ground(dest)
    znew=np.load(dest.work/'floor.npz')['z']
    print('old delta',np.nanmax(abs(znew-original)))
    assert np.nanmax(abs(znew-original))<.00025 and np.max(abs(znew[i,j]-mid))<.00025
    for typ,include in [('baseline',f['domain']),('inferred_reliable',f['domain']|(np.load(src.work/'provenance.npz')['source']==2)),('inferred_uncertain',domain),('display',domain|take)]:
        keys=['baseline','inferred_reliable','inferred_uncertain','display']
        print(typ,seams(g,include,(q for q in decode(dest,'terrain') if keys.index(q[0]['source'])<=keys.index(typ))))
    print('additional',take.sum()/4,'visible', (take&a['visible']).sum()/4,'core',(take&a['d']['core']).sum()/4,'at wall',(take&a['block']).sum()/4)
if __name__=='__main__':preview()
