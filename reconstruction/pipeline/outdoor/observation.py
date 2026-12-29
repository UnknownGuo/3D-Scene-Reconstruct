"""Camera, pixel and site contracts shared by the three stages. Pixel centres are +0.5, y north."""
from coreio import *
import pycolmap as pc
import cv2
from scipy import ndimage as nd
from plyfile import PlyData
from PIL import Image
from geometry import frame,project,depth
from vote3d import masks
from semantic import checked_frame, signed_frames
from core import clip8,cellxy,extend,keep,img
from skimage.morphology import disk

def _reconstruction(mvs, record):
    """Let the native reader see only the calibrated sparse files we checked."""
    from tempfile import TemporaryDirectory
    from scene_pipeline.calibration import calibration
    source = mvs/'sparse'
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)/'sparse'
        if not source.is_dir():
            # Depth-only ledgers have no on-disk model. A native reader
            # must fail without opening a late arrival at the source.
            require('calibration' not in record, 'missing undistorted calibration')
            return pc.Reconstruction(folder)
        folder.mkdir()
        for path in source.iterdir():
            if path.is_file() and path.suffix in ('.txt', '.bin'):
                shutil.copyfile(path, folder/path.name)
        require(record.get('calibration') == calibration(folder.parent),
                'missing or changed undistorted calibration')
        return pc.Reconstruction(folder)


class Scene:
    def __init__(self,root,check=True,semantic=True,*,pending_parent=None):
        require(pending_parent is None or (semantic and not check), "unpublished structure inputs")
        self.root=Path(root); self.key=self.root.parent.name
        self.out=self.root/'map';self.out.mkdir(exist_ok=True)
        self.work=self.root/'geometry';self.work.mkdir(exist_ok=True)
        self.d=self.root/'mvs';self.depth=self.d/'stereo/depth_maps'
        self.cloud=self.d/'fused.ply'
        self.pictures=self.d/'images'
        self.source=load(self.root/'source.json');self.floor=load(self.root/'alignment.json')['projection']
        self.allowed={v['name']:v for v in self.source['files'] if v['role']=='model'}
        require(fingerprint(self.source['files'])==self.source['digest'],'source list modified')
        record=load(self.root/'undistorted.json')
        self.rec=_reconstruction(self.d, record)
        self.fs=dict(sorted([(im.name,frame(im)) for im in self.rec.images.values() if im.has_pose]))
        self.names=list(self.fs)
        self.approved=record['images']
        require(self.names==sorted(self.approved) and all(n in self.allowed for n in self.names),'camera binding')
        self.mask_dir=self.root/'masks';self.semantic=None;self.hashes={}
        if semantic:
            self.semantic, self.mask_rows = signed_frames(
                self.root, self.approved, pending_parent=pending_parent)
            self.hashes = {name: row['sha256'] for name, row in self.mask_rows.items()}
        from scene_pipeline.calibration import checked_depth, verify_fusion
        depth = checked_depth(self.root)
        self.depths = frame_index(depth['frames'], self.fs, 'depth.json')
        self.view_sources = {'undistorted.json':fingerprint(record), 'depth.json':fingerprint(depth)}
        if semantic:
            self.view_sources['semantic.json'] = fingerprint(self.semantic)
        self.point_source = None
        self.survey_sources = None
        if check:
            from scene_pipeline import water_survey
            self.survey_sources = water_survey.inputs(self.root, extent=False)
            self.check_views()
            rec=load(self.root/'fusion.json')
            verify_fusion(self.root, rec)
            self.point_source = rec["cloud"]
            plan=load(self.root/'dense_plan.json')
            require(plan['images']==self.names and plan['source']==self.source['digest'] and plan['alignment']==sha(self.root/'alignment.json'),'plan mismatch')
            for n, row in self.depths.items():
                require(sha(self.pictures/n)==self.approved[n] and sha(self.depth/(n+'.geometric.bin'))==row['z_sha'],'geometry changed '+n)
                require(row['size']==list(self.fs[n][-2:]),'geometry dimensions')
                if semantic:
                    self.packet(n)
        if (self.work/'extent.json').is_file():self.set_box(load(self.work/'extent.json')['bounds'])
    def check_views(self):
        """A fresh ledger on disk does not update an open Scene."""
        for name, signature in self.view_sources.items():
            require(fingerprint(load(self.root/name)) == signature, 'stale camera inputs: ' + name)
    def set_box(self,b):
        self.bounds=b;self.x0,self.x1,self.y0,self.y1=b
        self.o=np.array([b[0],b[2]],float)
        self.shape=(int(2*(b[3]-b[2])),int(2*(b[1]-b[0])))
        self.size=int(np.prod(self.shape))
    def read_depth(self,n):
        from io import BytesIO
        payload = (self.depth/(n+'.geometric.bin')).read_bytes()
        require(hashlib.sha256(payload).hexdigest() == self.depths[n]['z_sha'], 'depth changed')
        w, h = self.fs[n][-2:]
        with BytesIO(payload) as stream:
            stream.name = 'depth map ' + n
            offset = map_payload_offset(stream, w, h, 1)
        require(len(payload) == offset + w*h*4, 'depth map size changed')
        data = np.frombuffer(payload, '<f4', offset=offset).reshape(h,w)
        require(np.isfinite(data).all(), 'non-finite depth')
        return data
    def packet(self,n):
        path = self.mask_dir / (Path(n).stem + '.npz')
        w, h = self.fs[n][-2:]
        return checked_frame(path, n, self.approved[n], self.semantic['source'], (h, w), self.mask_rows[n])
    def dets(self,s,n,mode='new'):
        require(self.key==s,'task mismatch')
        return self.packet(n)[0]
    def video(self,n):
        D=self.read_depth(n);h,w=D.shape
        with Image.open(self.pictures/n) as im:pic=np.asarray(im.convert('RGB'))
        require(pic.shape[:2]==D.shape and (w,h)==self.fs[n][-2:],'invalid view geometry')
        dd,A=self.packet(n)
        return D,pic,masks((h,w),dd,False),A
    def points(self):
        # Read the bytes checked against the original fusion manifest.
        # PLY needs a real file descriptor for vectorized mapped reads.
        from tempfile import TemporaryFile
        require(self.point_source is not None, 'unverified point cloud')
        digest = hashlib.sha256()
        with self.cloud.open('rb') as source, TemporaryFile() as snapshot:
            while block := source.read(1024*1024):
                digest.update(block)
                snapshot.write(block)
            require(digest.hexdigest() == self.point_source, 'point cloud changed')
            snapshot.seek(0)
            v = PlyData.read(snapshot, mmap=True)['vertex']
            xyz = np.stack([v[k] for k in ('x','y','z')], axis=1)
            rgb = np.stack([v[k] for k in ('red','green','blue')], axis=1)
            return xyz, rgb
    def geo(self,s):
        require(s==self.key,'scene mismatch')
        return self.d,self.approved,self.cloud,self.depth,self.fs
    def xy_to_cell(self,p):
        a=np.floor((p[:,:2]-self.o)*2).astype(np.int32)
        ok=(a[:,0]>=0)&(a[:,0]<self.shape[1])&(a[:,1]>=0)&(a[:,1]<self.shape[0])
        return a[:,1]*self.shape[1]+a[:,0],ok

def arrays(path):
    with np.load(path,allow_pickle=False) as a:return {name:a[name] for name in a.files}
def persist(out,**a):
    tmp=out.with_suffix(out.suffix+'.part')
    with tmp.open('wb') as f:np.savez_compressed(f,**a)
    tmp.replace(out)
def compact(m):
    return cv2.connectedComponents(m.astype('u1'),connectivity=8)
def bound(q,coords,override=None):
    # Exterior statistics are reported, including all cropped points. Never define the footprint from labels.
    lo,hi=np.percentile(coords[:,:2],[.20,99.8],axis=0)
    pad=np.maximum(2.,.018*(hi-lo))
    left,bottom=np.floor(lo-pad);right,top=np.ceil(hi+pad)
    bbox=[int(left),int(right),int(bottom),int(top)]
    if override is not None:
        require(len(override)==4 and all(float(x).is_integer() for x in override),'bounds in whole metres')
        bbox=list(map(int,override))
    q.set_box(bbox)
    require(min(q.shape)>0 and max(q.shape)<10000 and q.size<5500000,'split extent into separate blocks using explicit ROI')
    _,incl=q.xy_to_cell(coords)
    s=dict(bounds=bbox,metric=q.floor,spacing=.5,selection='input' if override is not None else 'xy_percentiles_0.20_99.80_padding_1.8pct',cloud_range=np.stack([coords.min(0),coords.max(0)]),points=len(coords),excluded=int((~incl).sum()),shape=q.shape)
    if (q.work/'extent.json').is_file():require(fingerprint(load(q.work/'extent.json'))==fingerprint(s),'extent drift')
    save(q.work/'extent.json',s)
    return incl
def cloud_grid(q,override=None):
    xyz,color=q.points();ok=bound(q,xyz,override);ids=np.flatnonzero(ok)
    p=xyz[ids];rgb=color[ids];del xyz,color
    require(len(p)>1000,'insufficient dense support')
    # Downstream legacy operator only reads xyz in this file. No old run or semantic labels are loaded.
    cached=q.work/'legacy_masks';cached.mkdir(exist_ok=True)
    np.savez(cached/'votes.npz',xyz=p,indices=ids)
    np.save(q.work/'points.npy',p);np.save(q.work/'color.npy',rgb)
    flat,_=q.xy_to_cell(p)
    count=np.bincount(flat,minlength=q.size).astype(np.int32)
    mean=np.stack([np.bincount(flat,weights=v,minlength=q.size)/np.maximum(1,count) for v in rgb.T],1)
    order=np.lexsort((p[:,2],flat))
    present=np.flatnonzero(count)
    sizes=count[present];start=np.cumsum(sizes)-sizes
    f=np.full((3,q.size),np.nan,np.float32)
    for j,t in enumerate([.15,.5,.85]):
        f[j,present]=p[order[start+np.floor((sizes-1)*t).astype(int)],2]
    return f.reshape(3,*q.shape),count.reshape(q.shape),clip8(mean).reshape(*q.shape,3)
def grids_from_depth(q,j,n):
    D=q.read_depth(n)
    R,t,C,K,w,h=q.fs[n]
    y,x=np.where(D[j%3::3,(j//3)%3::3]>0)
    y=3*y+j%3;x=3*x+(j//3)%3
    rays=(np.column_stack([x+.5,y+.5,np.ones(len(x))])@np.linalg.inv(K).T)@R
    points=C+rays*D[y,x,None]
    flat,keep_xy=q.xy_to_cell(points)
    ok=keep_xy&(rays[:,2]<-.22)
    flat=flat[ok];z=points[ok,2]
    u,i,cnt=np.unique(flat,return_inverse=True,return_counts=True)
    mean=np.bincount(i,weights=z,minlength=len(u))/cnt
    return u.astype('i4'),mean.astype('f4')

def segmented(k,z,size,qs):
    """Bounded memory grouped linear quantiles with no frames x all cells array."""
    out=np.full((len(qs),size),np.nan,'f')
    if len(k):
        order=np.lexsort((z,k))
        n=np.bincount(k,minlength=size);u=np.flatnonzero(n);end=np.cumsum(n[u]);start=end-n[u]
        for i,t in enumerate(qs):
            g=t*(n[u]-1);lo=g.astype(np.int64)
            a=z[order[start+lo]];b=z[order[np.minimum(start+lo+1,end-1)]]
            out[i,u]=a+(b-a)*(g-lo)
    return out

def check_view_count(count):
    # Counts persist as uint16. Each registered frame contributes at most one vote per cell.
    require(count <= np.iinfo(np.uint16).max, 'exceeded uint16 vote capacity')


def pile(q,lists,qs,prefix):
    check_view_count(len(lists))
    N=q.size;k0=np.zeros(N,'u2');agree=np.zeros_like(k0)
    n=sum(len(a) for a,b in lists)
    log('grouping',prefix,n,'observations',N,'cells')
    out=np.full((len(qs),N),np.nan,'f')
    # One sorted run per camera. Read only the relevant slab of each run.
    for start in range(0,N,120000):
        end=min(start+120000,N)
        loc=[np.searchsorted(a,[start,end]) for a,b in lists]
        k=np.concatenate([a[m:M] for (a,b),(m,M) in zip(lists,loc)])-start
        z=np.concatenate([b[m:M] for (a,b),(m,M) in zip(lists,loc)])
        counts=np.bincount(k,minlength=end-start)
        check_view_count(counts.max(initial=0))
        k0[start:end]=counts
        v=segmented(k,z,end-start,qs)
        out[:,start:end]=v
        agree[start:end]=np.bincount(k[np.abs(z-v[len(qs)//2,k])<=.55],minlength=end-start)
    return k0.reshape(q.shape),agree.reshape(q.shape),out.reshape(len(qs),*q.shape)
def survey(q,override=None):
    from domain import grade
    from scene_pipeline import water_survey
    check_view_count(len(q.names))
    sources = water_survey.inputs(q.root, extent=False)
    require(sources == q.survey_sources, 'survey inputs changed after verification')
    f,num,rgb=cloud_grid(q,override)
    sources['geometry/extent.json'] = sha(q.work/'extent.json')
    log('cloud gridded',q.bounds,q.shape)
    lists=[];ptr=[0]
    for j,n in enumerate(q.names):
        u,h=grids_from_depth(q,j,n);lists.append((u,h));ptr.append(ptr[-1]+len(u))
        if j%80==0:log('depth',j,len(q.names))
    cnt,agree,quant=pile(q,lists,[.2,.5,.8],'surface')
    for t,s in enumerate(['index','height']):
        np.save(q.work/(s+'.npy'),np.concatenate([v[t] for v in lists]))
    np.save(q.work/'offset.npy',np.array(ptr,dtype='i8'))
    del lists
    d=dict(f=f,num=num,cnt=cnt,agree=agree,rgb=rgb,lo=quant[0],mid=quant[1],hi=quant[2])
    d['e']=keep(nd.binary_closing((cnt>=2)|(num>0),disk(6))|((cnt>=2)|(num>0)),24)
    z,good,g=grade(d)
    require(sources == water_survey.inputs(q.root), 'survey inputs changed during gridding')
    d.update(z=z, good=good, grade=g)
    persist(q.work/'cloud.npz',**d)
    img(q.work/'orthophoto.png',rgb)
    save(q.work/'survey.json',dict(water_survey.summary(d, len(q.names)),
                                   cloud=sha(q.work/'cloud.npz'), inputs=sources))
    log('survey done',q.bounds,int(good.sum()),q.size)
if __name__=='__main__':
    root=path_for(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else 'first')
    with exclusive(root,'grid'):
        q=Scene(root,semantic=False)
        survey(q)
