"""Numerical seam cleanup with bounded displacements and hard replay outside."""
from domains import *
def collapse(v,f,tol):
    close=cKDTree(v).query_pairs(tol,output_type='ndarray')
    if len(close):
        graph=coo_matrix((np.ones(len(close)),close.T),shape=(len(v),len(v)))
        n,labels=connected_components(graph,directed=False)
        p=np.zeros((n,3));np.add.at(p,labels,v);p/=np.bincount(labels)[:,None]
        # Select an existing vertex most widely supported by incident faces; never average a roof edge.
        mass=np.linalg.norm(normal(v,f),axis=1)
        w=np.bincount(f.ravel(),weights=np.repeat(mass,3),minlength=len(v))
        i=np.argsort(w,kind='stable');pick=np.zeros(n,int)
        np.maximum.at(pick,labels[i],np.arange(len(v)))
        p=v[i[pick]]
        need(np.max(np.linalg.norm(v-p[labels],axis=1))<tol*1.75,'oversized cluster')
        f=labels[f];v=p
    g=np.sort(f,axis=1)
    ok=(g[:,1]!=g[:,0])&(g[:,1]!=g[:,2]);f=f[ok];g=g[ok]
    key,inv,count=np.unique(g,axis=0,return_inverse=True,return_counts=True);f=f[count[inv.reshape(-1)]==1]
    return compact(v,f)
def simplify_valid(v,f):
    tests=[]
    for gap in [0.,.00004,.00012,.0003,.0006]:
        try:
            w,g=collapse(v,f,gap)if gap else(v,f)
            need(len(w)>3 and (edges(g)[2]==2).all(),'edge')
            a,b=check(w,g),check(f32(w),g)
            if a['ok']and b['ok']and not a['duplicate_positions']and not b['duplicate_positions']:
                return w,g,dict(clearance_m=gap,old_triangles=len(f),new_triangles=len(g)),a,b
        except ValueError:continue
    raise ValueError('sub-millimetre cleanup could not preserve topology')
