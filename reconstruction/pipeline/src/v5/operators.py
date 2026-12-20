"""A operators extracted from read-only sources. No paths, data or configuration from A."""
import numpy as np, cv2
from shapely.geometry import Polygon
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.segmentation import watershed
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import spsolve
# src/buildings.py
def edgesnap(ring, tol):
    # Estimate a dominant right-angle frame while retaining long oblique edges, setbacks and courtyard notches.
    p = np.array(ring.coords)[:-1]
    if len(p) < 4:
        return p
    q = np.roll(p, -1, 0)
    e = q - p
    L = np.linalg.norm(e, axis=1)
    t = np.arctan2(e[:, 1], e[:, 0])
    hist = np.average(np.exp(t * 4j), weights=L**1.45)
    if abs(hist) < 0.5:
        return p
    axis = np.angle(hist) * 0.25
    dt = (axis - t + np.pi / 4) % (np.pi / 2) - np.pi / 4
    good = (abs(dt) < np.deg2rad(13.5)) & (abs(np.sin(dt)) * L < 3 * tol)
    r = np.where(good, t + dt, t)
    u = np.stack([np.cos(r), np.sin(r)], 1)
    center = (p + q) * 0.5
    new = p.copy()
    for j in range(len(p)):
        a = np.stack([u[j - 1], -u[j]], 1)
        if abs(np.linalg.det(a)) < 0.3:
            continue
        v = center[j - 1] + np.linalg.solve(a, center[j] - center[j - 1])[0] * u[j - 1]
        if np.linalg.norm(v - p[j]) < min(tol * 1.54, 0.45 * min(L[j - 1], L[j])):
            new[j] = v
    return new
# src/buildings.py
def regularize(p, tol):
    p = p.simplify(tol * 0.53)
    t = Polygon(edgesnap(p.exterior, tol), [edgesnap(k, tol) for k in p.interiors])
    if t.is_valid and abs(t.area / p.area - 1) < 0.10 and t.hausdorff_distance(p) < 2 * tol:
        return t
    return p
# src/canopies.py
def split(g, potential, binary, spacing=4.0):
    marks = np.zeros(g.shape, "i")
    components, n = ndi.label(binary)
    if n == 0:
        return marks
    peaks = peak_local_max(
        potential,
        min_distance=max(1, round(spacing / g.s)),
        threshold_abs=1.8,
        exclude_border=False,
        labels=binary.astype("u1"),
    )
    if len(peaks):
        marks[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
    missing = np.setdiff1d(np.arange(1, n + 1), np.unique(components[marks != 0]))
    if len(missing):
        ij = ndi.maximum_position(potential, components, index=missing)
        marks[tuple(np.asarray(ij).T)] = np.arange(len(peaks) + 1, len(peaks) + len(missing) + 1)
    return watershed(-potential, marks, mask=binary).astype("i")
# v3/closure/src/solve.py
def smooth(u,fixed,trend,targets,weight):
    ids,sub=np.unique(u,return_inverse=True);sub=sub.reshape(u.shape)
    ii=sub.ravel();jj=np.roll(sub,1,axis=1).ravel();n=len(ids)
    adj=coo_matrix((np.ones(len(ii)),(ii,jj)),shape=(n,n)).tocsr();adj=adj+adj.T
    w=weight+.00001
    W=np.bincount(ii,np.repeat(w,4))
    rhs=np.bincount(ii,np.repeat(trend*.00001+weight*targets,4))
    A=diags(np.asarray(adj.sum(1)).ravel()+W)-adj
    Z=fixed.copy();values=Z[ids];k=np.isfinite(values)
    if (~k).any():
        mat=A[~k];values[~k]=spsolve(mat[:,~k],rhs[~k]-mat[:,k]@values[k])
    assert np.all(np.isfinite(values))
    Z[ids]=values
    return Z
