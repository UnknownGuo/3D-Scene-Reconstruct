"""Read-only geometric sanity checks for a completed dense model."""
from coreio import *
from plyfile import PlyData
import tempfile
import struct
from PIL import Image


def inspect(root, dest):
    dest.mkdir(parents=True,exist_ok=False)
    receipt=load(root/'fusion.json')
    frames=len(load(root/'dense_plan.json')['images'])
    side=root/'mvs/fused.ply.vis'
    points=root/'mvs/fused.ply'
    code=X/'check_visibility.c'
    require(frames==load(root/'models.json')['registered'],'frame count')
    require(sha(points)==receipt['cloud'],'unverified geometry')
    if 'visibility' in receipt:require(sha(side)==receipt['visibility'],'unverified sidecar')
    with tempfile.TemporaryDirectory() as wd:
        tool=Path(wd)/'visibility'
        subprocess.run(['cc','-Wall','-Werror','-O3','-std=c11',code,'-o',tool],check=True)
        test=Path(wd)/'two'
        valid=struct.pack('<QIIIII',2,2,0,2,1,1)
        for b,wanted in [(valid,0),(valid[:-1],5),(valid+b'\0',7),
                         (struct.pack('<QIIIII',2,2,0,0,1,1),6),
                         (struct.pack('<QIIIII',2,2,0,3,1,1),6)]:
            test.write_bytes(b)
            r=subprocess.run([tool,test,'2','3'],stdout=subprocess.PIPE)
            require(r.returncode==wanted,'unexpected sidecar fixture')
        data=json.loads(subprocess.check_output([tool,side,str(receipt['points']),str(frames)]))
    n=data['points']
    require(sum(data['support'])==n and sum(data['per_frame'])==data['links'],'bad counts')
    count=np.array(data['support'])
    info=dict(used_frames=int(np.count_nonzero(data['per_frame'])),registered=frames,
              min_views=int(np.flatnonzero(count).min()),max_views=int(np.flatnonzero(count).max()),
              median=int(np.searchsorted(np.cumsum(count),n*.5)),p90=int(np.searchsorted(np.cumsum(count),n*.9)),
              avg=data['links']/n)
    log('visibility checks',info)
    cloud=PlyData.read(points,mmap=True)['vertex']
    require(cloud.count==n,'sidecar length')
    bounds=np.array([[np.inf,np.inf,np.inf],[-np.inf,-np.inf,-np.inf]])
    bad=0
    def slices():
        for i in range(0,n,500000):
            yield slice(i,min(i+500000,n))
    for sl in slices():
        xyz=np.stack([cloud[t][sl] for t in ('x','y','z')],1)
        norm=np.stack([cloud[t][sl] for t in ('nx','ny','nz')],1)
        require(np.isfinite(xyz).all() and np.isfinite(norm).all(),'non-finite point')
        bad+=int(np.count_nonzero(abs(np.linalg.norm(norm,axis=1)-1.)>.001))
        bounds[0]=np.minimum(bounds[0],xyz.min(axis=0))
        bounds[1]=np.maximum(bounds[1],xyz.max(axis=0))
    require(not bad,'invalid normals')
    extent={t:np.percentile(cloud[t],[.2,2,50,98,99.8])for t in ('x','y','z')}
    log('robust coordinate range',extent)
    low=np.floor([extent['x'][0],extent['y'][0]])-5
    high=np.ceil([extent['x'][-1],extent['y'][-1]])+5
    resolution=max(.20,float(max(high-low)/2100))
    w,h=np.ceil((high-low)/resolution).astype(int)
    counts=np.zeros(h*w,dtype='i4')
    colors=np.zeros((h*w,3),dtype='f8')
    for sl in slices():
        x,y=[np.floor((cloud[t][sl]-low[i])/resolution).astype(int)for i,t in enumerate('xy')]
        ok=(x>=0)&(x<w)&(y>=0)&(y<h)
        p=(h-1-y[ok])*w+x[ok]
        counts+=np.bincount(p,minlength=w*h).astype('i4')
        for j,k in enumerate(['red','green','blue']):
            colors[:,j]+=np.bincount(p,weights=cloud[k][sl][ok],minlength=w*h)
    rgb=np.full((h*w,3),[239,243,246],'u1')
    m=counts>0
    rgb[m]=np.uint8(colors[m]/counts[m,None])
    Image.fromarray(rgb.reshape(h,w,3)).save(dest/'support.png')
    save(dest/'quality.json',dict(**data,summary=info,box=bounds,percentiles=extent,cloud=receipt['cloud'],
           view=dict(low=low,high=high,step=resolution,points=int(counts.sum()),excluded=int(n-counts.sum())),code=sha(code),driver=sha(__file__)))
    log('checked all',n,'visibility links',data['links'])


if __name__=='__main__':
    task,batch,key=sys.argv[1:]
    require(re.fullmatch('[a-zA-Z0-9_-]+',key),'key')
    inspect(path_for(task,batch),X/'checks'/task/key)
