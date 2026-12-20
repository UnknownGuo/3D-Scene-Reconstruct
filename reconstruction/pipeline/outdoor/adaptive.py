"""Conforming 2.5D roof from irregular observations. Maintain the accepted ground footprint exactly."""
from roof_tools import *
from builders import clone
import roof_tools
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
def fixed(good,p):
    c,R,w=orient(p)
    return p,c,R,w,dict(original_area=p.area,occupancy=p.area/np.prod(2*w),changed=False)
def rings(p,step):
    pts=[];edges=[];k=0
    for ring in [p.exterior,*p.interiors]:
        v=np.asarray(ring.coords)[:-1,:2]
        for a,b in zip(v,np.roll(v,-1,axis=0)):
            n=max(1,int(np.ceil(np.linalg.norm(b-a)/step)))
            pts.extend(np.linspace(a,b,n,endpoint=False))
        edges.extend(zip(range(k,len(pts)),list(range(k+1,len(pts)))+[k]))
        k=len(pts)
    return np.array(pts),np.array(edges,dtype=int)
def conform(p,ends,segments,interior):
    """Midpoint refinement until every prescribed segment belongs to the triangulation."""
    v=np.concatenate([ends,interior])
    for unused in range(9):
        tri=Delaunay(v);f=tri.simplices.copy()
        def as_keys(edges):
            e=np.sort(edges,axis=1)
            return e[:,0].astype('i8')*len(v)+e[:,1]
        all_edges=np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]])
        missing=~np.isin(as_keys(segments),as_keys(all_edges))
        if not missing.any():break
        a,b=segments[missing].T
        require(len(v)<26000 and np.linalg.norm(v[a]-v[b],axis=1).min()>.02,'invalid constrained edges')
        idx=len(v)+np.arange(len(a))
        segments=np.vstack((segments[~missing],np.c_[a,idx],np.c_[idx,b]))
        v=np.vstack((v,(v[a]+v[b])*.5))
    else:raise ValueError('unrecovered boundary')
    # Collinear boundary samples can yield machine-precision triangles in the outer hull.
    q=v[f]
    z=(q[:,1,0]-q[:,0,0])*(q[:,2,1]-q[:,0,1])-(q[:,1,1]-q[:,0,1])*(q[:,2,0]-q[:,0,0])
    used=sh.contains_xy(p,*q.mean(1).T)&(abs(z)>2.e-6)
    require(abs(.5*abs(z[used]).sum()-p.area)<max(1.e-6,1.e-8*p.area),'outline loss')
    f=f[used]
    require(len(np.unique(f))==len(v),'isolated control')
    edges,count=np.unique(np.sort(np.concatenate((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]])),axis=1),axis=0,return_counts=True)
    require(np.max(count)<=2 and set(as_keys(edges[count==1]))==set(as_keys(segments)),'edge manifold')
    return v,f,tri
def bary(points,tri):
    si=tri.find_simplex(points,tol=1e-8)
    require((si>=0).all(),'profile outside hull')
    T=tri.transform[si]
    uv=np.einsum('nij,nj->ni',T[:,:2],points-T[:,2])
    a=np.c_[uv,1.-uv.sum(1)]
    require(np.isfinite(a).all() and a.min()>-.001,'degenerate barycentrics')
    return coo_matrix((a.ravel(),(np.repeat(np.arange(len(points)),3),tri.simplices[si].ravel())),shape=(len(si),len(tri.points))).tocsr()
def profile_fit(p,raw,spacing):
    """Progressively add roof controls at spatially coherent interpolation residuals."""
    xy=raw[:,:2];z=raw[:,2];h0=np.percentile(z,[.65,99.35])
    tree=cKDTree(xy)
    def observed(v):
        dist,idx=tree.query(v,k=7)
        a=z[idx]
        med=np.median(a,axis=1)
        w=1./(((dist+.07)**1.55)*(1.+((a-med[:,None])/.38)**2))
        return np.clip((w*a).sum(1)/w.sum(1),*h0)
    c,R,h=orient(p)
    pace=max(.65,spacing*1.6,np.sqrt(p.area/6000.))
    border,edges=rings(p,max(.85,1.35*pace))
    axis=[np.linspace(-x,x,max(4,int(2*x/max(2.,pace*4.5))+1))[1:-1]for x in h]
    dense=np.stack(np.meshgrid(*axis),-1).reshape(-1,2)@R.T+c
    nodes=dense[sh.contains_xy(p.buffer(-pace*.72),*dense.T)]
    available=sh.contains_xy(p.buffer(-.64*pace),*xy.T)
    # Do not chase isolated vents or the top of a single outlier.
    nn=tree.query(xy,k=6)[1]
    target=observed(xy)
    zz=np.clip(z,h0[0]-.15,h0[1]+.15)
    cap=int(min(2850,max(140,np.ceil(p.area/pace**2*.59))))
    history=[]
    for turn in range(13):
        v,f,tri=conform(p,border,edges,nodes)
        m=bary(xy,tri);initial=observed(v)
        mu=initial.copy()
        for _ in range(4):
            err=zz-m@mu
            w=1./np.sqrt(1.+(err/.17)**2)
            lhs=m.T@m.multiply(w[:,None])
            lhs.setdiag(lhs.diagonal()+.68)
            mu=spsolve(lhs.tocsc(),m.T@(w*zz)+.68*initial)
            mu=np.clip(mu,initial-.29,initial+.29)
        residual=target-m@mu
        value=.57*abs(residual)+.43*abs(np.median(residual[nn],1))
        good=available&(cKDTree(v).query(xy)[0]>pace)&(value>.068)
        history.append(dict(nodes=len(v),p90=np.percentile(abs(zz-m@mu),90),above=int(good.sum())))
        if turn==12 or not good.any() or len(nodes)>=cap:break
        idx=np.flatnonzero(good)
        chosen=[]
        limit=min(cap-len(nodes),max(32,int(len(v)*.38)))
        for j in idx[np.argsort(-value[idx],kind='stable')]:
            if not good[j]:continue
            chosen.append(j)
            if len(chosen)>=limit:break
            good[tree.query_ball_point(xy[j],1.23*pace)]=False
        nodes=np.concatenate((nodes,xy[chosen]))
    return v,mu,f,history,abs(z-m@mu)
def triangle_shell(xy,z,f,base):
    require(np.min(z)>base+1.3,'roof intersects grade')
    m=trimesh.creation.extrude_triangulation(xy,f,1.,process=False)
    m.merge_vertices(digits_vertex=6)
    top=m.vertices[:,2]>.5
    d,ix=cKDTree(xy).query(m.vertices[top,:2])
    require(max(d)<1.e-7 and top.sum()==len(z),'altered vertices')
    m.vertices[top,2]=z[ix];m.vertices[~top,2]=base
    if m.volume<0:m.invert()
    return m
def adaptive(pts,rec):
    p=sh.from_geojson(rec['polygon']);base=rec['bottom']
    good,step=height_field(pts,p,base,rec['top'])
    good=good[sh.contains_xy(p.buffer(-.07),*good[:,:2].T)]
    require(len(good)>=140,'insufficient depth for adaptive roof')
    v,z,f,history,err=profile_fit(p,good,step)
    shell=triangle_shell(v,z,f,base)
    c,R,h=orient(p)
    md=dict(xy=c,basis=R,half=h,evidence=len(good),sampling=step,footprint=fixed(None,p)[-1],ring=sh.to_geojson(p),base=base,fit=stats(err),profile='depth-adaptive triangulation',iterations=history)
    body=Body(shell.vertices.copy(),shell.faces.copy(),'facets',md)
    body.checks()
    return body
def tools(xyz,rec):
    other,failed=clone(roof_tools,footprint=fixed).toolset(xyz,rec)
    try:
        new=adaptive(xyz,rec)
        if 'facets' in other:
            old=other['facets'].details['fit']
            # Evaluate both tools using actual triangle interpolation below.
            new.details['regular_estimator']=old
        elif 'facets' in failed:new.details['regular_rejected']=failed.pop('facets')
        other['facets']=new
    except (ValueError,RuntimeError,sh.errors.GEOSException,np.linalg.LinAlgError) as e:
        failed['adaptive']=str(e)[:180]
    return other,failed
