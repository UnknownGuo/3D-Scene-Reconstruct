"""Metric wall and roof geometry, with camera-independent host fingerprints."""
from registry4 import *
from pixelcheck import model
import shapely as sh
def base(k):
    with np.load(DATA/k/'base.npz')as f:return dict(f)
def cache():
    records=readlist()
    for site in sorted({i.split('/')[0] for i in records}):
        folder=ROOT/'batch'/site;cam=host(site)
        db=load(folder/'inventory.json')
        out={}
        for k in records:
            if not k.startswith(site+'/'):continue
            b=k.split('/')[1];q=DATA/k
            v,f,m,t=model(folder,db[b],preview=True)
            need(np.isfinite(v).all()and len(f)==len(m)==len(t),'invalid source geometry')
            z=np.load(folder/'readback.npz')
            n=len(z[b+'.wall_f']);z.close()
            # Use every originally visible wall and roof triangle, including secondary roof heights.
            with open(q/'base.npz','wb')as out_file:np.savez(out_file,v=v,f=f,mat=m,seg=t,wall_count=n)
            d=load(q/'source.json');need(d['blend']==digest(folder/'model.blend'),'base identity')
            out[k]=dict(roof=db[b]['roof'],z0=db[b]['z0'],host=d['blend'],mesh=digest(q/'base.npz'),primary=digest(q/'primary.json'))
        commit(R/(site+'_hosts.json'),out)
        print(now(),site,len(out))
if __name__=='__main__':cache()
