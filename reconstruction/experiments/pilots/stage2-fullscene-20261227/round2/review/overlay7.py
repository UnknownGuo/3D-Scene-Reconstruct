from core import *
from PIL import Image,ImageFilter
from scipy import ndimage
from collections import Counter
import os,sys

def closest(o,d,t):
 delta=t[:,1]-t[:,0];side=t[:,2]-t[:,0];p=np.cross(d,side);s=o-t[:,0];n=np.cross(s,delta);dot=lambda a,b:(a*b).sum(axis=1);den=dot(delta,p);den[abs(den)<1.e-16]=np.nan;u=dot(s,p)/den;v=dot(n,d)/den;dist=dot(n,side)/den;valid=(u>=0)&(v>=0)&(u+v<=1)&(dist>0);i=int(np.argmin(np.where(valid,dist,np.inf)));req(valid[i],'no exact hit');return i,float(dist[i]),[float(u[i]),float(v[i]),float(1-u[i]-v[i])]

def run(k):
 p=Path('audit/visible7all');old=Path('audit/visible7');a=load(p/(k+'.json'));x=np.load(p/(k+'.npz'));y=np.load(old/(k+'.npz'));src=Path('ground_d/out',a['site'],'Terrain.npz');req(a['surface']==sha(src) and a['map']==sha(p/(k+'.npz')) and a['frustum_control']==sha(old/(k+'.npz')),'drift');data=np.load(src);f=data['f'];mat=data['mat'];ev=data['evidence'];photo=Path('private/clean5/after',k+'.png');req(a['image']==sha(photo),'stale pixels');q=next(t for t in load(photo.parents[1]/'registry.json') if t['key']==k);req(a['pose']==q['pose_hash'],'pose');origin=np.array(q['C']);M=np.array(q['R']).T@np.linalg.inv(q['K']);rows=[]
 for j,i in np.argwhere(x['hit']!=y['hit']):
  lo=int(y['hit'][j,i]);hi=int(x['hit'][j,i]);req(min(lo,hi)>=0,'changed occluder');direction=M@[i+.5,j+.5,1.];direction/=np.linalg.norm(direction);ans,depth,weights=closest(origin,direction,data['v'].astype('f4').astype('f8')[f]);rows.append(dict(px=[int(i),int(j)],local=lo,full=hi,material=[int(mat[lo]),int(mat[hi])],source=[int(ev[lo]),int(ev[hi])],shared_edge=len(set(f[lo])&set(f[hi]))==2,equal_semantics=bool(mat[lo]==mat[hi]and ev[lo]==ev[hi]),brute=ans,depth=depth,barycentric=weights))
 axy=np.zeros(x['hit'].shape,'u1');ref=axy.copy();palette=np.array([[0,0,0],[0,200,255],[255,146,9],[252,67,173],[255,146,9],[252,67,173],[0,200,255],[158,255,53],[255,255,255]],'u1');
 for l in ['x','y']:
  req(np.array_equal(x[l],y[l]),'material transitions change');yy,xx=np.nonzero(x[l]);c=x[l][yy,xx];axy[yy,xx]=c
 source=np.asarray(Image.open(photo).convert('RGB'));img=(source*.68+np.array([12,14,16])).astype('u1');dist,which=ndimage.distance_transform_edt(axy==0,return_indices=True);img[dist<3.2]=[22,27,35];keep=dist<=1.5;img[keep]=palette[axy[tuple(which[:,keep])]];target=p/(k+'-overlay.png');Image.fromarray(img).save(target,optimize=True);info=dict(input=sha(p/(k+'.json')),visible=sha(target),code=sha(__file__),shape=list(img.shape[1::-1]),shown=int(keep.sum()),changes=rows);save(p/(k+'-overlay.json'),info);print(k,info['shown'],rows,flush=True)
if __name__=='__main__':
 for k in ('car','shore','riser'):run(k)
