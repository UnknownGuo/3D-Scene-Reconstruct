"""Fit a straight circular barrel directly to a patch in world coordinates."""
import numpy as np
def barrel(t,n,w,limits,wq):
    if len(w)<10 or w.sum()<.12:return None
    # For a ruled circular barrel the normals span a plane through the origin.
    lam,b=np.linalg.eigh((n.T*w)@n/w.sum())
    if lam[0]>.004 or lam[1]<.002 or abs(b[2,0])>.45:return None
    u=b[:,0];v=b[:,1:];center=np.average(t.mean(1),axis=0,weights=w)
    xy=(t.reshape(-1,3)-center)@v
    wt=np.repeat(w/3,3);rt=np.sqrt(wt/w.sum())
    A=np.c_[2*xy,np.ones(len(xy))]
    beta,_,rank,_=np.linalg.lstsq(A*rt[:,None],(xy*xy).sum(1)*rt,rcond=1.e-10)
    r2=beta[2]+np.dot(beta[:2],beta[:2])
    if rank<3 or r2<=0:return None
    radius=np.sqrt(r2);axis=center+beta[:2]@v.T
    if not (.18<radius<200):return None
    vec=(t-axis)@v
    mid=vec.mean(1);m=np.linalg.norm(mid,axis=1)
    normal=(mid/np.maximum(m[:,None],1e-12))@v.T
    cos=(normal*n).sum(1)
    angle=np.degrees(np.arccos(cos.clip(-1,1)))
    d=np.r_[np.abs(np.linalg.norm(vec,axis=-1).ravel()-radius),np.abs(m-radius)]
    peak=d.max();rms=np.sqrt(np.average(d*d,weights=np.r_[wt,w]))
    exceed=w[angle>limits['angle_outlier_deg']].sum()
    p95=wq(angle,w,.95)
    passed=peak<=limits['curve_max_m'] and rms<=limits['curve_rms_m'] and p95<=limits['curve_angle95_deg'] and exceed<=limits['min_outlier_area_m2']
    return dict(model='circular_barrel',passed=bool(passed),radius_m=float(radius),axis=axis.tolist(),direction=u.tolist(),
        rms_m=float(rms),peak_m=float(peak),normal95_deg=p95,normal_max_deg=float(angle.max()),outlier_m2=float(exceed))
