"""Exact vertical intersection of the welded, upwards-facing triangles.
Positive grid edges belong to the higher adjacent surface by default.
Independent from Blender, the caller's cwd and the source rasters."""
from pathlib import Path
import json,numpy as np
import os
PathHere=Path(os.environ.get('TERRAIN_REPLAY',Path(__file__).resolve().parent)).resolve()
class Terrain:
    def __init__(self,site,root=None):
        home=Path(root or PathHere/'out')/site
        meta=json.loads((home/'ready.json').read_text())
        self.site=site
        self.version=meta['sha256']
        with np.load(home.parent.parent/'sample'/(site+'.npz'),allow_pickle=False) as z:
            assert str(z['terrain_sha'])==self.version
            self.bounds=z['bounds'].tolist();self.z=z['corners']
            self.step=float(z['step']);self.mat=z['m'];self.ev=z['e'];self.group=z['g']
            self.mnames=z['materials'];self.enames=z['evidence']
        self.origin=np.array(self.bounds[:2]);self.shape=self.z.shape[:2]
    def _sample(self,xy,side):
        v=np.array(xy,dtype=float)
        if not v.ndim or v.shape[-1]!=2:raise ValueError('expected (...,2) coordinates')
        shape=v.shape[:-1];a=(v.reshape(-1,2)-self.origin)/self.step
        ext=np.array(self.shape[::-1])
        good=(np.isfinite(a)&(a>=-1.e-9)&(a<=ext+1.e-9)).all(axis=1)
        a=np.where(good[:,None],np.clip(a,0,ext),0.)
        b=np.minimum(np.floor(a).astype(int),ext-1)
        def interp(x,y,p):
            u,w=(p-np.column_stack([x,y])).T
            sw,se,ne,nw=self.z[y,x].T
            return (1-np.maximum(u,w))*sw+np.maximum(u-w,0)*se+np.minimum(u,w)*ne+np.maximum(w-u,0)*nw
        x,y=b.T;h=interp(x,y,a)
        if side!='cell':
            if side not in ('high','low'):raise ValueError('expected high, low or cell')
            for dx,dy in ((1,0),(0,1),(1,1)):
                d=np.array([dx,dy]);q=b-d
                idx=np.flatnonzero(good&((q>=0)&((d==0)|(abs(a-b)<1.e-9))).all(axis=1))
                if not len(idx):continue
                hn=interp(*q[idx].T,a[idx]);win=hn>h[idx] if side=='high' else hn<h[idx]
                h[idx[win]]=hn[win]
                if 'at' not in locals():at=b.copy()
                at[idx[win]]=q[idx[win]]
            if 'at'in locals():x,y=at.T
        h[~good]=np.nan
        return h.reshape(shape),x,y,good
    def __call__(self,xy,side='high'):
        return self._sample(xy,side)[0]
    def query(self,xy,side='high'):
        h,x,y,valid=self._sample(xy,side)
        def val(arr,miss):return np.where(valid,arr,miss).reshape(h.shape)
        return dict(z=h,mat=val(self.mnames[self.mat[y,x]],'unknown'), evidence=val(self.enames[self.ev[y,x]],'unknown'),group=val(self.group[y,x],-1))
