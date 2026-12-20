"""Training cloud aggregation. Preserve lower horizontal layers even below vegetation."""
from clockwork import *
from common import Grid
def run():
 g=Grid(ev['grid']);terrain=np.load(before/'base.npz')['terrain'];N=terrain.size
 Z=terrain.ravel()
 lo=np.zeros(N,'i4');above=np.zeros(N,'i4');walls=np.zeros(N,'i4')
 # Collect compact planar slabs and independent vertical evidence for architectural mass.
 rr=[];zz=[];fac=[];lowxy=[];wallxyz=[]
 for j,f in enumerate(ev['point_sources']):
    x=np.load(before/'points'/f);p=x['p'];r,c=x['rc'].T
    k=r*g.w+c;normal=x['nz'].astype('f');z=p[:,2];h=z-Z[k];plant=x['green']
    near=(h>-.55)&(h<.55)&(normal>.72)
    np.add.at(lo,k[near],1)
    np.add.at(above,k[(h>1.1)&(h<6)],1)
    use=(normal>.82)&~plant&(h>2.2)&(h<12.8)
    rr.append(k[use]);zz.append(z[use])
    wall=(normal<.35)&(h>1.2)&(h<46)&~plant
    np.add.at(walls,k[wall],1)
    wallxyz.append(p[wall])
    if j%10==0:print(j,len(p),int(use.sum()),int(wall.sum()),flush=True)
 ip=np.concatenate(rr);z=np.concatenate(zz)
 # Bin by relative height. Overlapping 0.6m intervals resist bin-edge splits.
 n=np.zeros((N,20),'u2')
 band=np.clip(np.floor((z-Z[ip]-2.2)/.6).astype('i'),0,18)
 np.add.at(n,(ip,band),1);np.add.at(n,(ip,band+1),1)
 win=n.argmax(axis=1);mn=n.max(axis=1);del n
 use=(band==win[ip])|(band+1==win[ip]);R=ip[use];v=z[use].astype('f8')
 avg=np.bincount(R,v,minlength=N)/np.maximum(mn,1)
 dev=np.bincount(R,(v-avg[R])**2,minlength=N)/np.maximum(mn,1)
 p=dict(n=mn,mean=avg.astype('f'),std=np.sqrt(dev).astype('f'),low=lo,high=above,walls=walls)
 np.savez(wk/'support.npz',**{a:b.reshape(g.shape) for a,b in p.items()})
 np.save(wk/'wall_samples.npy',np.concatenate(wallxyz))
 print('horizontal',len(z),'selected',len(v),'n>=3',int((mn>=3).sum()),'vertical',int(walls.sum()))
if __name__=='__main__':run()
