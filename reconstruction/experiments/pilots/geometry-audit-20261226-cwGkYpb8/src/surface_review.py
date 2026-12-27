"""Final-surface geometry checks. The fitter name is deliberately not an input.

Operate in metric coordinates after serialization, grouping by editable component
and actual edge connectivity. All upward patches are inspected, including small
elevated boxes. Labels can separate roofs but cannot declare a patch regular.
"""
import numpy as np
from cylinder_fit import barrel
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

DEFAULT=dict(plane_max_m=.03,plane_rms_m=.012,plane_angle95_deg=4.,
             curve_max_m=.055,curve_rms_m=.025,curve_angle95_deg=9.,
             angle_outlier_deg=20.,min_outlier_area_m2=.003,span_ratio=.30)

def wq(v,w,q):
    ix=np.argsort(v)
    return float(v[ix[np.searchsorted(np.cumsum(w[ix]), w.sum()*q).clip(0,len(v)-1)]])

def adjacent(F):
    e=np.vstack([F[:,[0,1]], F[:,[1,2]], F[:,[2,0]]])
    a,b=np.sort(e,axis=1).T
    ix=np.lexsort((a,b));a,b=a[ix],b[ix]
    pair=(a[1:]==a[:-1]) & (b[1:]==b[:-1])
    if (pair[1:] & pair[:-1]).any():
        raise ValueError('edge shared by more than two roof facets')
    return ix[:-1][pair]%len(F),ix[1:][pair]%len(F)

def fitted_surface(t,n,w,limits):
    # Symmetric degree-two quadrature avoids a fit based on centroids only.
    mid=t.mean(1); orig=np.average(mid,axis=0,weights=w)
    centered=t-orig
    sample=np.vstack([centered.reshape(-1,3),mid-orig])
    mass=np.r_[np.repeat(w/3,3),w]
    root=np.sqrt(mass/mass.sum())
    xy=sample[:,:2]; z=sample[:,2]
    x,y=xy.T
    span=np.linalg.eigvalsh((xy.T*mass)@xy/mass.sum())
    B=np.c_[np.ones(len(x)),x,y]
    def check(curved=False):
        A=B if not curved else np.c_[B,x*x,x*y,y*y]
        beta,_,rank,_=np.linalg.lstsq(root[:,None]*A,root*z,rcond=1e-10)
        delta=z-A@beta
        grad=np.tile(beta[1:3],(len(t),1))
        ratio=0.
        if curved:
            h=np.array([[2*beta[3],beta[4]],[beta[4],2*beta[5]]])
            s=np.sort(abs(np.linalg.eigvalsh(h)))
            ratio=float(s[0]/max(s[1],1.e-10))
            grad+=(mid[:,:2]-orig[:2])@h
        nn=np.c_[-grad,np.ones(len(t))]
        nn/=np.linalg.norm(nn,axis=1)[:,None]
        angle=np.degrees(np.arccos((nn*n).sum(1).clip(-1,1)))
        a95=wq(angle,w,.95)
        exceed=float(w[angle>limits['angle_outlier_deg']].sum())
        rms=np.linalg.norm(delta*root)
        peak=abs(delta).max()
        key='curve' if curved else 'plane'
        # Curvature must have distributed support. Tiny patches are judged as planes.
        valid=(not curved or (rank==6 and len(t)>=6 and span[0]>.005 and ratio<=limits['span_ratio']))
        ok=valid and rms<=limits[key+'_rms_m'] and peak<=limits[key+'_max_m'] and a95<=limits[key+'_angle95_deg'] and exceed<=limits['min_outlier_area_m2']
        return dict(model=key,passed=bool(ok),rank=int(rank),rms_m=float(rms),peak_m=float(peak),
                    normal95_deg=a95,normal_max_deg=float(angle.max()),outlier_m2=exceed,
                    curvature_ratio=ratio,origin=orig.tolist(),coeff=beta.tolist())
    plane=check()
    if plane['passed']:return plane
    # The vertical graph z=f(x,y) is ill conditioned when a near-vertical
    # strip has sub-millimetric XY span. Fit a metric plane in XYZ and test
    # every vertex and area-weighted normal, with the same metric limits.
    if np.average(abs(n[:,2]),weights=w)<np.sin(np.radians(1.)) and np.all(abs(n[:,2])<np.sin(np.radians(limits['plane_angle95_deg']))):
        values,vectors=np.linalg.eigh((sample.T*mass)@sample/mass.sum())
        k=vectors[:,0]
        if np.average(n@k,weights=w)<0:k=-k
        dr=sample@k;rm=float(np.linalg.norm(dr*root));mx=float(max(abs(dr)))
        angles=np.degrees(np.arccos((n@k).clip(-1,1)))
        q=wq(angles,w,.95);exceed=float(w[angles>limits['angle_outlier_deg']].sum())
        if values[1]>1.e-12 and mx<=limits['plane_max_m'] and rm<=limits['plane_rms_m'] and q<=limits['plane_angle95_deg'] and exceed<=limits['min_outlier_area_m2']:
            return dict(model='plane_xyz',passed=True,rms_m=rm,peak_m=mx,normal95_deg=q,
                   normal_max_deg=float(angles.max()),outlier_m2=exceed,origin=orig.tolist(),normal=k.tolist(),vertical_graph=plane)
    if len(t)<6:return plane
    quad=check(True)
    if quad['passed']:return dict(**quad,plane_test=plane)
    arc=barrel(t,n,w,limits,wq)
    if arc and arc["passed"]:return dict(**arc,plane_test=plane)
    return dict(**plane,curve_test=quad)

def inspect(v,f,labels=None,limits=None):
    cfg=DEFAULT|dict(limits or {})
    v=np.asarray(v,float);f=np.asarray(f,np.int64)
    if not len(f) or f.shape[1]!=3 or not np.isfinite(v).all() or f.min()<0 or f.max()>=len(v):
        raise ValueError("invalid roof geometry")
    labels=np.zeros(len(f),int) if labels is None else np.asarray(labels).astype(int)
    if len(labels)!=len(f):raise ValueError('incomplete component coverage')
    # Weld coincident vertices, including Blender attribute seams.
    vv,ix=np.unique(v,axis=0,return_inverse=True)
    f=ix.reshape(-1)[f];t=vv[f];norm=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
    mag=np.linalg.norm(norm,axis=1)
    if np.any(mag<1.e-12):raise ValueError('degenerate roof facet')
    n=norm/mag[:,None]
    # Vertical risers and downward soffits are checked as part of the solid.
    # No near-vertical interpolation spike with non-zero XY area is omitted.
    top=n[:,2]>1.e-6
    if not top.any():raise ValueError('roof has no upward facets')
    i,j=adjacent(f)
    same=(labels[i]==labels[j])&top[i]&top[j]
    graph=coo_matrix((np.ones(sum(same)),(i[same],j[same])),shape=(len(f),len(f)))
    _,component=connected_components(graph,directed=False)
    w=mag*.5
    parts=[]
    for k in np.unique(component[top]):
        take=(component==k)&top
        q=fitted_surface(t[take],n[take],w[take],cfg)
        parts.append(dict(**q,segment=int(labels[take][0]),facets=int(take.sum()),
            area_m2=float(w[take].sum()),min_z=float(t[take,:,2].min()),max_z=float(t[take,:,2].max())))
    # Guard against fragmentation into one label per triangle that would
    # make every noisy patch individually planar by construction.
    a,b=i[top[i]&top[j]],j[top[i]&top[j]]
    cuts=labels[a]!=labels[b]
    drift=np.degrees(np.arccos((n[a]*n[b]).sum(1).clip(-1,1)))
    small=sum(p['facets']<3 for p in parts)
    fragmented=bool(len(parts)>6 and (small>len(parts)*.70 or len(parts)>3+w[top].sum()*1.3)
                    and (np.count_nonzero(cuts & (drift>3.0))>=4))
    failed=[r['segment'] for r in parts if not r['passed']]
    return dict(passed=not failed and not fragmented,failed_segments=sorted(set(failed)),
        fragmented=fragmented,upward_facets=int(top.sum()),other_facets=int((~top).sum()),regions=parts)

def evaluate(v,f,labels=None):
    try: return inspect(v,f,labels)
    except (ValueError,IndexError,np.linalg.LinAlgError) as exc:
        return dict(passed=False,error=str(exc),regions=[],failed_segments=[])
