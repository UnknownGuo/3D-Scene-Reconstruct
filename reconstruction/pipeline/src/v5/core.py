from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'rc5'))
from t08_fuse import *
from scipy.spatial import cKDTree
from scipy import ndimage as ndi
import warnings
from PIL import Image
from plyfile import PlyData
from skimage.morphology import disk
from skimage.segmentation import watershed
from skimage.feature import peak_local_max
import shapely as sh
sites=('b_block','village_farm','reservoir')
def legacy_evidence(out):
    """Standalone V5 may opt into its own per-point semantic archive."""
    return (out/'evidence.npz').exists()


def folder(s):return base(s)/'v5-01'
def geo(s):
 d,mp,c,dp=dense(s,work(s));rows=load(work(s)/'geometry.json')['frames']
 check(set(q['name'] for q in rows)==set(mp),'camera mismatch')
 return d,mp,c,dp,{q['name']:(np.array(q['R']),np.array(q['t']),np.array(q['center']),np.array(q['K']),*q['shape'][::-1]) for q in rows}
def extend(a,m=None):
 known=np.isfinite(a) if m is None else m
 check(known.any(),'no finite anchors')
 return a[tuple(ndi.distance_transform_edt(~known,return_distances=False,return_indices=True))]
def clip8(x):return np.clip(x,0,255).astype('u1')
def img(out,a):Image.fromarray(clip8(a[::-1])).save(out)
def keep(m,n):
 l,k=ndi.label(m);c=np.bincount(l.ravel());c[0]=0;return c[l]>=n
def cellxy(m,o):return o+(np.argwhere(m)[:,::-1]+.5)*.5
def camxy(uv,f,z):
 R,t,C,K,w,h=f
 dirs=(np.column_stack([uv,np.ones(len(uv))])@np.linalg.inv(K).T)@R
 return C[:2]+dirs[:,:2]*((z-C[2])/dirs[:,2,None])
def dets(s,n,mode='legacy_masks'):
 p=(folder(s)/'seg' if mode=='new' else work(s)/'seg' if mode=='trial' else base(s)/'t07_r4/seg')/(Path(n).stem+'.npz')
 a=np.load(p);check(str(a['name'])==n,'image binding')
 return json.loads(str(a['dets']))
def heights(a,k,z,shape):
 flat=np.full(np.prod(shape),np.nan,'f');idx=np.lexsort((z,a));key,start,n=np.unique(a[idx],return_index=True,return_counts=True);flat[key]=z[idx[start+np.floor((n-1)*k).astype(int)]];return flat.reshape(shape)
