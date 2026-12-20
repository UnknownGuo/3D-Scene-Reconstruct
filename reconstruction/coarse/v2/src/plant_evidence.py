"""Independent colour and structure checks for elevated surfaces versus foliage."""
from clockwork import *
from common import Grid
from scipy.ndimage import distance_transform_edt
def aggregate():
    g=Grid(ev['grid']);zones=np.load(before/'zones.npz')['zones'];terrain=np.load(before/'base.npz')['terrain']
    n=int(zones.max()+1);a=np.zeros((n,7),'i8');field=np.zeros((g.h*g.w,4),'i4')
    h=np.load(wk/'elevated.npz')['height'];dist,nn=distance_transform_edt(~np.isfinite(h),return_indices=True)
    step=g.s;near=h[tuple(nn)]
    for j,f in enumerate(ev['point_sources']):
        b=np.load(before/'points'/f)
        r,c=b['rc'].T;v=zones[r,c];z=b['p'][:,2];dz=z-terrain[r,c]
        ok=(v>0)&(dz>1.55)&(dz<22)
        r=r[ok];c=c[ok];v=v[ok];z=z[ok]
        plant=b['green'][ok]
        R,G,B=b['rgb'][ok].astype('f').T
        vivid=((2*G-R-B)>np.maximum(9,.07*(R+G+B+6)))&(G>25)
        normal=b['nz'][ok]
        slab=(dist[r,c]*step<1.1)&(abs(near[r,c]-z)<.47)
        up=normal>.8
        for k,sel in enumerate([np.ones(len(r),bool),plant,vivid,plant&~slab,vivid&~slab,up,slab]):
            a[:,k]+=np.bincount(v[sel],minlength=n)
            if k in [0,1,2,6]:np.add.at(field[:,k if k<3 else 3],r[sel]*g.w+c[sel],1)
    np.savez(wk/'plant-check.npz',zone=a,field=field.reshape(g.h,g.w,4))
    print('zones',n, 'points',a.sum(0))
if __name__=='__main__':aggregate()
