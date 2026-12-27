"""Metric observation boundary for the terrain, object, and roof builders.

Positions and ray endpoints share the local XYZ of the Blender/RT scene. Surface hits
and free space deliberately have separate support. Missing depth implies neither.
A replacement adapter can stream batches or supply grid summaries without a camera.
"""
from core import *
import csv,zipfile
from dataclasses import dataclass
from numpy.lib.format import read_magic,read_array_header_1_0
need=req
@dataclass
class Observation:
    xy:np.ndarray
    z:np.ndarray
    cls:np.ndarray
    rgb:np.ndarray
    hints:np.ndarray
    src:np.ndarray
    level:np.ndarray
    cap:np.ndarray
    obj:np.ndarray
    observed:np.ndarray
    valid:np.ndarray
    unstable:np.ndarray
    sources:dict
    wheels:dict
    deck:object=None
    step:float=.5
    ray_cap:object=None
    @property
    def shape(self):return self.z.shape
    def local(self,xy):return (np.asarray(xy)-self.xy)/self.step

def geometry(site):
    if sites[site]['adapter']!='area_model':
        j,cams,idx=training(site)
        need(sha(PIPE/j['geometry'])==j['files'][j['geometry']],'camera calibration')
        out=[]
        for i,cam in enumerate(cams):
            rows=idx[cam['name']];C0=np.asarray(cam['center'])-j['offset']
            R=np.array(cam['R']);K=np.array(cam['K']);depth=rows['depth']
            need(abs(R@C0+np.array(cam['t'])+R@j['offset']).max()<1e-4 and abs(R@R.T-np.eye(3)).max()<1e-4,'frame mismatch')
            out.append(dict(sequence=i,name=cam['name'],shape=cam['shape'],C=C0,R=R,K=K,role=rows['role'],path=str(PIPE/depth),sha256=j['files'][depth]))
        return out
    cfg,frames=a_frames();src=Path(cfg['dense']).expanduser()
    rows={r['filename']:r for r in csv.DictReader((src/'inventory.csv').open())}
    intrinsic=load(A/'checks/air_poses.json')
    need(set(rows)=={Path(t['file']).name for t in frames.values()}and set(frames)==set(intrinsic),'area train frames')
    out=[]
    shift=location(site)
    for i,(k,v)in enumerate(frames.items()):
        key=Path(v['file']).name;rec=rows[key];fx,fy,cx,cy=intrinsic[k]
        K=np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])
        R=np.array(v['R']);C0=np.asarray(v['C'])-shift
        need(abs(R@R.T-np.eye(3)).max()<1e-4,'camera rigidity')
        out.append(dict(sequence=i,name=key,shape=[int(rec['height']),int(rec['width'])],C=C0,R=R,K=K,role='modeling',path=str(src/'stereo/depth_maps'/(key+'.geometric.bin')),sha256=rec['depth_sha256']))
    return out
def clouds(site):
    if sites[site]['adapter']!='area_model':
        j,cams,idx=training(site);p=PIPE/j['cloud'];expected=j['files'][j['cloud']]
        return p,expected,None
    cfg,frames=a_frames()
    p=Path(cfg['cloud']).expanduser()
    d=load(p.with_suffix('.json'));evidence=load(A/'model/A/evidence.json')
    need(d['retained']==evidence['cloud_n']and d['sha256']==evidence['source']and np.allclose(d['matrix'],evidence['matrix']),'A training cloud')
    return p,d['sha256'],np.asarray(d['matrix'])
def batches(path,tf,offset,batch=600000):
    if tf is not None:
        with path.open('rb')as h:
            expected=[b'ply',b'format binary_little_endian 1.0']
            need([h.readline().strip()for _ in range(2)]==expected,'binary ply')
            n=int(h.readline().split()[-1])
            need([h.readline().split()[-1]for _ in range(9)]==[b'x',b'y',b'z',b'nx',b'ny',b'nz',b'red',b'green',b'blue']and h.readline()==b'end_header\n','ply layout')
            dtype=np.dtype([('p','<f4',3),('n','<f4',3),('rgb','u1',3)])
            for k in range(0,n,batch):
                q=np.fromfile(h,dtype=dtype,count=min(batch,n-k))
                need(len(q)==min(batch,n-k),'ply bytes')
                pts=q['p']@tf[:3,:3].T+tf[:3,3]-offset
                yield k,pts.astype('f4'),(q['n']@tf[:3,:3].T).astype('f4')
    else:
        with zipfile.ZipFile(path)as z,z.open('xyz.npy')as f0:
            need(read_magic(f0)==(1,0),'numpy data version')
            shape,order,typ=read_array_header_1_0(f0);need(typ==np.float32 and shape[1:]==(3,)and not order,'cloud metadata')
            n=shape[0]
            for k in range(0,n,batch):
                m=min(batch,n-k)
                a=np.frombuffer(f0.read(m*12),'<f4').reshape(m,3)
                yield k,(a-offset).astype('f4'),None

@dataclass(frozen=True)
class SurfaceBatch:
    xyz:np.ndarray
    source_index:np.ndarray
    normals:np.ndarray|None=None
    sigma_m:np.ndarray|None=None
    hint:np.ndarray|None=None
    def __post_init__(self):
        x=np.asarray(self.xyz);n=len(x)
        need(x.shape==(n,3)and np.isfinite(x).all() and np.asarray(self.source_index).shape==(n,),'invalid surface batch')
        if self.normals is not None:
            a=np.asarray(self.normals);need(a.shape==x.shape and np.isfinite(a).all(),'invalid normals')
        if self.sigma_m is not None:
            s=np.asarray(self.sigma_m);need(s.shape==(n,)and (s>=0).all()and np.isfinite(s).all(),'invalid metric uncertainty')
        if self.hint is not None:need(np.asarray(self.hint).shape==(n,),'invalid semantic hint')
@dataclass(frozen=True)
class SightLines:
    origins:np.ndarray
    hits:np.ndarray
    support_id:np.ndarray
    margin_m:np.ndarray
    def __post_init__(self):
        x=np.asarray(self.hits);n=len(x)
        need(x.shape==(n,3)and np.shape(self.origins)==x.shape and np.shape(self.support_id)==(n,)and np.shape(self.margin_m)==(n,),'invalid sight lines')
        need(np.isfinite(x).all()and np.isfinite(self.origins).all()and np.isfinite(self.margin_m).all()and np.all(self.margin_m>=0),'invalid free space')
        need(np.all(np.linalg.norm(x-self.origins,axis=1)>self.margin_m),'endpoint inside uncertainty interval')
    def free_segments(self):
        d=self.hits-self.origins
        return self.origins,self.hits-d*(self.margin_m/np.linalg.norm(d,axis=1))[:,None]
def depth(frame,verify=True):
    path=Path(frame['path']);need(frame['role']=='modeling','protected camera')
    if verify:need(sha(path)==frame['sha256'],'depth mismatch')
    h,w=frame['shape'];start=('%d&%d&1&'%(w,h)).encode()
    with path.open('rb')as f:need(f.read(len(start))==start,'depth header')
    need(path.stat().st_size==len(start)+4*h*w,'depth bytes')
    return np.memmap(path,dtype='<f4',mode='r',offset=len(start),shape=(h,w))
def unproject(frame,uv,depth_z,margin=.15):
    need(frame['role']=='modeling','protected view')
    p=np.asarray(uv);z=np.asarray(depth_z,float);h,w=frame['shape']
    need(p.shape==(len(z),2)and np.all((p>=0)&(p<[w,h])),'pixel coordinates')
    valid=np.isfinite(z)&(z>margin);p=p[valid];z=z[valid]
    rays=np.c_[p,np.ones(len(p))]@np.linalg.inv(frame['K']).T@frame['R']
    centers=np.broadcast_to(frame['C'],(len(z),3))
    hits=centers+z[:,None]*rays
    return SightLines(centers,hits,np.full(len(z),frame['sequence']),np.full(len(z),margin)),valid
class Survey:
    """Environment-independent consumer entry points after converting sensor measurements to local m."""
    def __init__(self,site):self.site=site;self.shift=location(site);self.geo=load(P/'inputs'/site/'geo_transform.json')
    def cameras(self):return geometry(self.site)
    def surfaces(self,batch=600000,verify=True):
        p,sig,tf=clouds(self.site)
        if verify:need(sha(p)==sig,'cloud identity')
        for i,x,n in batches(p,tf,self.shift,batch):yield SurfaceBatch(x,np.arange(i,i+len(x)),n)
    def views(self,stride=64,margin=.15):
        need(stride>0,'nonpositive sample stride')
        for frame in self.cameras():
            h,w=frame['shape'];v,u=np.mgrid[stride//2:h:stride,stride//2:w:stride]
            rays,valid=unproject(frame,np.c_[u.ravel()+.5,v.ravel()+.5],depth(frame)[v,u].ravel(),margin)
            yield frame['name'],rays
def check(site):
    survey=Survey(site);a=survey.cameras()
    cached=P/'buildings/obs'/site/'cameras.json'
    original=load(cached)
    need(json.loads(json.dumps(a,default=default))==original,'training cameras changed')
    path,digest,tf=clouds(site)
    hint=load(P/'buildings/obs'/site/'ready.json')
    need(digest==hint.get('source_sha',digest),'cloud mismatch')
    v=next(survey.surfaces(batch=8192))
    cam=next((z for z in a if z['role']=='modeling'),None)
    dep=depth(cam);y,x=np.where((dep>.25)&np.isfinite(dep))
    sub=max(1,len(x)//1200)
    uv=np.c_[x[::sub]+.5,y[::sub]+.5];rays,good=unproject(cam,uv,dep[y[::sub],x[::sub]])
    o,f=rays.free_segments()
    A=(rays.hits-o)@np.asarray(cam['R']).T@np.asarray(cam['K']).T
    err=float(np.max(abs(A[:,:2]/A[:,2:]-uv[good])))
    need(err<.001 and np.allclose(np.linalg.norm(f-rays.hits,axis=1),.15),'ray consistency')
    r=dict(site=site,cameras=len(a),modeling_only=True,cloud_sha256=digest,geo=sha(P/'inputs'/site/'geo_transform.json'),
       cameras_sha=sha(cached),adapter=sites[site]['adapter'],depth_pixels_checked=len(f),cloud_rows_checked=len(v.xyz),normals_available=v.normals is not None,
       uncertainty='not supplied, preserve missing',max_reprojection_px=err,code=sha(__file__))
    save(P/'qa/observations'/(site+'.json'),r)
    print(site,len(a),len(v.xyz),len(f),err)
if __name__=='__main__':
    import sys
    for site in sys.argv[1:]or sites:check(site)
