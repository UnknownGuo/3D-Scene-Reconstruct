"""Conservative directional crown restriction. Preserve trunk/roots and topology."""
from clockwork import *
from space import Evidence
from common import Scene,groupfile,decode
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter
def trim(destdir,strong_evidence=True):
    s=Scene();s.work=before;sp=Evidence()
    src=list(decode(s,'trees'));s.work=destdir;s.work.mkdir(exist_ok=True,parents=True)
    verts=np.concatenate([x[1] for x in src]).astype('f8').reshape(-1,148,3)
    parts=np.concatenate([x[3] for x in src]).reshape(-1,148)
    assert (parts[:,:86]==0).all() and (parts[:,86:]>0).all()
    obs=np.load(before/'leaf.npz')['p']
    kd=cKDTree(obs,leafsize=32,balanced_tree=False)
    print('canopy',len(verts),'cloud',len(obs),flush=True)
    pre=verts.copy()
    ratios=[];delta=[]
    for ix in range(0,len(verts),100):
        v=verts[ix:ix+100];a=v[:,:84].reshape(-1,6,14,3)
        angles=np.arange(14)*(np.pi/7)
        # Each 14-sector ring has rays from a common centre. Solve with sectors 0 and 2.
        origin=np.zeros((len(v),2))
        origin[:,1]=a[:,:,0,1].mean(1)
        origin[:,0]=np.median(a[:,:,2,0]-(a[:,:,2,1]-origin[:,1,None])/np.tan(angles[2]),axis=1)
        vec=a[...,:2]-origin[:,None,None,:]
        frac=np.linspace(.16,1.,11,dtype='f4')
        pts=np.empty((*a.shape[:-1],len(frac),3))
        pts[...,:2]=origin[:,None,None,None,:]+vec[:,:,:,None,:]*frac[:,None]
        pts[...,2]=a[...,2,None]
        zz=pts.reshape(-1,3)
        clear=sp.free(zz,True).reshape(pts.shape[:-1])
        nearest=kd.query(zz,distance_upper_bound=.44,workers=4)[0].reshape(clear.shape)
        protect=np.isfinite(nearest)
        # A lone leaf return cannot occupy a whole angular sector against many independent through rays.
        support,free,ang,solid=sp.at(zz).reshape(*clear.shape,4).transpose(4,0,1,2,3)
        if strong_evidence:
            persistent=(solid>=6)&(ang>=3)&(free>np.maximum(7,6*support))
            protect&=~(persistent&((nearest>.20)|(support<3)))
        flag=clear&~protect
        # Find the outermost radial observation. Only confirmed empty segments contract.
        scale=np.where(flag,.13,frac).max(-1)
        smooth=gaussian_filter(scale,sigma=(0,.46,.49),mode=('nearest','nearest','wrap'))
        scale=np.where(flag[...,-1],np.clip(.73*scale+.27*smooth+.035,.19,1),1.)
        # A common angle along the lobe preserves monotone vertical ordering.
        radius=np.linalg.norm(vec,axis=-1)
        scale=np.minimum(1,np.maximum(scale,.17/np.maximum(radius,.001)))
        a[...,:2]=origin[:,None,None,:]+vec*scale[...,None]
        for side,idx in [(0,84),(5,85)]:
            v[:,idx,:]=a[:,side].mean(1)
        # Do not leave free-floating branch tips beyond a contracted crown.
        for off in (120,134):
            u=v[:,off+6:off+12,:2]
            tip=u.mean(1)
            ang=np.arctan2(*(tip-origin)[:,::-1].T)
            ind=np.rint(ang/np.pi*7).astype(int)%14
            scale_tip=np.minimum(1,1.55*scale[np.arange(len(v)),2,ind])
            move=(tip-origin)*(scale_tip-1)[:,None]
            u+=move[:,None,:];v[:,off+13,:2]+=move
        ratios.append(scale);delta.append((scale*radius).max((1,2)))
    scales=np.concatenate(ratios);reach=np.concatenate(delta)
    print('mean radius scale',np.percentile(scales,[5,25,50,75,95]),'contracted',np.mean(scales<.95))
    out=[];j=0
    for meta,v,f,part in src:
        n=meta['stem_count']
        assert len(v)==148*n
        m={k:z for k,z in meta.items() if k not in ('v0','nv','f0','nf')}
        m['trimmed']=int((scales[j:j+n]<.95).sum());m['extent_source']='training_depth_and_cloud'
        m['original_area_proxy']=m['area']
        for t,r in zip(m['stems'],reach[j:j+n]):t['reach']=float(r)
        out.append((m,verts[j:j+n].reshape(-1,3).copy(),f,part));j+=n
    assert j==len(verts) and np.array_equal(pre[:,86:120],verts[:,86:120])
    groupfile(s,'trees',out)
if __name__=='__main__':
    import sys
    name=sys.argv[1] if len(sys.argv)>1 else 'crownB'
    trim(V/'review'/name,name!='crownA')
