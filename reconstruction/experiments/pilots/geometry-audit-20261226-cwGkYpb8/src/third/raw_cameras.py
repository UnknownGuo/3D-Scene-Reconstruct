from foundation import *
import registered
class Cameras(registered.Cameras):
    def __init__(self):
        self.j=load('job.json');self.s=self.j['id'];self.index={q['name']:i for i,q in enumerate(self.j['frames'])}
        geom=load(src(self.j['geometry']))['frames']
        self.cams={}
        for f in geom:
            R=np.array(f['R']);K=np.array(f['K']);C=np.array(f['center'])-self.j['offset'];t=np.array(f['t'])+R@self.j['offset']
            need(np.max(abs(R@C+t))<1.e-4,'extrinsic mismatch')
            self.cams[f['name']]=dict(C=C,R=R,t=t,K=K,shape=f['shape'])
        need(set(self.index)==set(self.cams) and len(geom)==len(self.index),'frame mapping')
        b=src(load('scene.json')['survey'])
        self.rgb=b/'mvs/images';self.hash=load(b/'undistorted.json')['images']
        need(load('scene.json')['binding']['modeling_only'] and set(self.hash)==set(self.index),'registered modeling split')
        self.receipts={}
