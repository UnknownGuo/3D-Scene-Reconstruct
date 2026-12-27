"""Identify supported terrace partitions, planar ridge and valley switches."""
from edgesmooth import *
from itertools import combinations
from collections import defaultdict
def boundaries(f):
    uv=f.uv;z=f.X[:,2];m=f.planes;bonds={}
    # Adjacent empirical planes. Search continuous pitch breaks and large discontinuities.
    rows=[];steps=[]
    for i,j in combinations(range(len(m)),2):
        a=f.groups[i];b=f.groups[j]
        if np.linalg.norm(np.maximum(0,np.maximum(uv[a].min(0)-uv[b].max(0),uv[b].min(0)-uv[a].max(0))))>1.65:continue
        gap=m[i]-m[j];g=np.linalg.norm(gap[:2])
        d,B=f.centers[j].query(uv[a]);A=np.flatnonzero(d<1.62);d,B=d[A],B[A]
        if len(A)<2:continue
        d2,A2=f.centers[i].query(uv[b]);B2=np.flatnonzero(d2<1.62);d2,A2=d2[B2],A2[B2]
        if len(B2)<2:continue
        pair=np.unique(np.r_[np.c_[a[A],b[B]],np.c_[a[A2],b[B2]]],axis=0)
        x,y=uv[pair[:,0]],uv[pair[:,1]];mid=(x+y)/2
        err=mid@gap[:2]+gap[2]
        good=abs(err)<g*.80
        if g>.1 and sum(good)>=3 and np.ptp(mid[good],axis=0).max()>.28:
            rows.append((i,j,gap/g))
        high=(abs(err)>.39)&(abs(err)>g*.5)
        if high.sum()<4:continue
        steps.extend([(i,j,*p,*q,e) for p,q,e in zip(x[high],y[high],err[high])])
    return rows,np.array(steps)
if __name__=='__main__':
 import sys
 for k in sys.argv[1:]:
  a=Path('objects')/k;U=np.load(a/'samples.npz')['U'];R=load(a/'adaptive/full.json')['shape'];f=PatchField(R,U)
  rows,steps=boundaries(f);print(k,len(rows),len(steps))
  for i,j in np.unique(steps[:,:2],axis=0):
   q=steps[(steps[:,0]==i)&(steps[:,1]==j)];p=(q[:,2:4]+q[:,4:6])/2
   if len(q)<10:continue
   print(int(i),int(j),len(q),np.round(np.median(p,axis=0),1),np.round(np.ptp(p,axis=0),1),np.round(np.median(q[:,2:4]-q[:,4:6],axis=0),2),np.round(np.median(q[:,6]),2))
