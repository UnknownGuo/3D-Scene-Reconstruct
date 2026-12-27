from hypothesis import *
from meshcraft import wall_loop
from join_policy import face,tri,Scene,self_count
from audit import bundles
import sys
def difference(T,G):
    A=sh.polygons(T[:,:,:2]);B=sh.polygons(G[:,:,:2]);u,v=sh.STRtree(B).query(A,predicate='intersects')
    xy,k=sh.get_coordinates(sh.intersection(A[u],B[v]),return_index=True);i=u[k];j=v[k]
    def elev(s):
        a,b,c=s.transpose(1,0,2);n=np.cross(b-a,c-a)
        return a[:,2]-np.sum((xy-a[:,:2])*n[:,:2],axis=1)/n[:,2]
    err=elev(G[j])-elev(T[i]);idx=err>0
    if idx.any():print('dz',err.max(),'count',sum(idx),'tri',len(T),len(G),'xy',xy[np.argmax(err)],'zabove',elev(G[j])[np.argmax(err)])
    else:print('no clash',max(err))
    return i,err
if __name__=='__main__':
 for k in sys.argv[1:]:
    d=Path('objects')/k;c=load(d/'case.json')
    a=np.load(d/'adaptive/geometry.npz');v,f=face(a,'wall');r=v[wall_loop(v,f)];W=sh.Polygon(r[:,:2])
    try:
        wall,al=underside(W,r[0,2],c['base'],.0001)
        v,f,t=wall;G,src=terrain(W);print(k,'base',c['base'],'minmax',al['min_z'],al['max_z'])
        i,err=difference(v[f[t==1]].astype(float),G)
    except Exception as e:print(k,e)
