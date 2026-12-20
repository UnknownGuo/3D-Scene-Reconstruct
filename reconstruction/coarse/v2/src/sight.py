"""Training-only free space and surface evidence, independent of evaluation tracks."""
from clockwork import *
import ctypes as ct,pycolmap as pc,time
from common import Grid,Scene,dil
from geo import bird
def prepare():
    g=Grid(ev['grid']);s=Scene();s.work=before
    m,k,a=bird(s,['buildings','trees','vehicles'],g)
    terrain=np.load(before/'base.npz')['terrain']
    # Include an apron for leaf gaps, covered openings, vehicle positions and wall returns.
    from scipy import ndimage as ndi
    upper=ndi.maximum_filter(np.where(m,a-terrain,0),size=5)
    r,c=np.where(upper>0)
    v=np.c_[g.xy(r,c),terrain[r,c]+.25].astype('f4')
    offsets=np.r_[0,np.cumsum(np.ceil((upper[r,c]+.9)*2).astype('i4'))].astype('i4')
    index=np.full(g.shape,-1,'i4');index[r,c]=np.arange(len(r))
    return v,offsets,index
def depth(name,record):
    fn=loc('dense')/'stereo/depth_maps'/(name+'.geometric.bin')
    buf=fn.read_bytes()
    if hashlib.sha256(buf).hexdigest()!=record['depth_sha256']:raise RuntimeError('depth digest '+name)
    header=('%s&%s&1&'%(record['width'],record['height'])).encode()
    if not buf.startswith(header):raise RuntimeError('depth header')
    return np.frombuffer(buf,dtype='<f4',offset=len(header)).reshape(int(record['height']),int(record['width']))
def scan():
    t0=time.time();v,o,ix=prepare();state=np.zeros((o[-1],4),'u2')
    print('samples',len(v),len(state),flush=True)
    dense=loc('dense')
    rows={r['filename']:r for r in csv.DictReader((dense/'inventory.csv').read_text().splitlines())}
    model=pc.Reconstruction(dense/'sparse')
    images={i.name:i for i in model.images.values()}
    assert len(rows)==len(cams) and set(images)==set(rows)=={Path(c['file']).name for c in cams.values()}
    f=ct.CDLL(str(wk/'sight.so')).score
    f.restype=None;f.argtypes=[ct.c_int]+[ct.c_void_p]*3+[ct.c_int]*2+[ct.c_void_p]*2
    R=np.array(ev['matrix']);check=[];Ks={}
    for j,(k,c) in enumerate(cams.items()):
        file=Path(c['file']).name;im=images[file]
        assert im.camera.model_name=='PINHOLE' and np.allclose(R[:3,:3]@im.projection_center()+R[:3,3],c['C'],rtol=0,atol=.0001)
        assert np.allclose(im.cam_from_world().rotation.matrix()@R[:3,:3].T,c['R'],rtol=0,atol=1e-5)
        dep=depth(file,rows[file]);h,w=dep.shape
        assert im.camera.width==w and im.camera.height==h
        param=np.r_[np.array(c['R']).ravel(),c['C'],im.camera.params].astype('f8')
        Ks[k]=param[12:]
        f(len(v),v.ctypes.data,o.ctypes.data,param.ctypes.data,w,h,dep.ctypes.data,state.ctypes.data)
        if j%50==0:print(j,round(time.time()-t0,1),flush=True)
    np.savez(wk/'sight.npz',point=v,offset=o,index=ix,state=state)
    dump(wk/'depth_poses.json',Ks)
    print('done',len(cams),'views',np.sum(state[:,1]>=2),'multiview clear',round(time.time()-t0,2))
if __name__=='__main__':scan()
