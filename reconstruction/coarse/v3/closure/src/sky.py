"""Coordinates of line-of-sight constraints. Unobserved columns are never considered free."""
from clockwork import *
from common import Grid
class Evidence:
    def __init__(self):
        self.g=Grid(ev['grid'])
        q=np.load('closure/checks/air.npz')
        self.col=q['index'];self.point=q['point'];self.scan=q['state'];self.off=q['offset']
        self.cover=np.array([int(k).bit_count() for k in range(256)],'u1')
    def at(self,xyz):
        x=np.asarray(xyz)
        col=self.g.value(self.col,x[...,:2],-1).astype('i')
        j=self.off[col]+np.rint((x[...,2]-self.point[col,2])*2).astype('i4')
        good=(col>=0)&(j>=self.off[col])&(j<self.off[col+1])
        s=self.scan[np.where(good,j,0)].astype('i4')
        s[...,2]=self.cover[s[...,2]]
        return np.where(good[...,None],s,0)
    def free(self,xyz,hard=False):
        s=self.at(xyz);surface,air,angles,strong=np.moveaxis(s,-1,0)
        return (air>=np.maximum(3 if hard else 2,surface*(2.5 if hard else 1.5)+1))&(angles>=2)&(strong>=1)
