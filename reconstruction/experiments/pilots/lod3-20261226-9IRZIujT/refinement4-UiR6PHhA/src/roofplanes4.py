from physical4 import *
from bases4 import base
def planes(r,h):
    tri=h['v'][h['f']];poly=tri[upward(tri)]
    N=np.cross(poly[:,1]-poly[:,0],poly[:,2]-poly[:,0]);N=N/N[:,2:]
    # Cluster coplanar triangles of one visible roof surface in metric local XY.
    theta=-N[:,:2]@r.R
    off=poly[:,0,2]-np.sum(r.local(poly[:,0])*theta,axis=1)
    grouped={}
    for i,k in enumerate(np.c_[theta,off].round(3)):
        grouped.setdefault(tuple(k),[]).append(i)
    rows=[]
    for k,idx in grouped.items():
        pts=poly[idx,:,:2];a=sh.union_all(sh.polygons(r.local(pts)))
        if a.area>1.:rows.append(dict(coef=np.r_[theta[idx[0]],off[idx[0]]],foot=a))
    return sorted(rows,key=lambda a:-a['foot'].area)
def show(key):
    r=Roof(DATA/key);h=base(key);ps=planes(r,h)
    print(key,len(ps))
    for t in ps[:4]:
        print(round(t['foot'].area,1),np.round(t['coef'],3),np.round(t['foot'].bounds,2))
if __name__=='__main__':
    for k in sys.argv[1:]:show(k)
