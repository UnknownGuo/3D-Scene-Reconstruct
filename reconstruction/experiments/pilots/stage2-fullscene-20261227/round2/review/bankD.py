from core import *
from observations import geometry,depth
from scipy import ndimage as nd
import cv2,sys,math
cv2.setNumThreads(1)
def screen(s):
 d=Path('ground_d/evidence');path=d/(s+'.npz');req(not path.exists(),'already screened');a=np.load(Path('ground_b/candidate',s,'review.npz'));D=np.load(P/'revision2/terrain/sample'/(s+'.npz'));names=list(D['materials']);u=a['after'];L=a['locked'];req(np.array_equal(D['m'],a['before']),'mismatch');wet=u==names.index('water');green=u==names.index('grass');road=u==names.index('asphalt');q=road&nd.binary_dilation(wet,iterations=5)&nd.binary_dilation(green,iterations=6)&~L
 y,x=np.nonzero(q);X=np.c_[x+.5,y+.5]*.5+a['bounds'][:2];p=np.c_[X,D['corners'][y,x].mean(1)];n=len(p);good=np.zeros(n,'i4');tally=good.copy();normals=np.zeros((n,3));sep=np.zeros(n);views=[];bands=[]
 for j,c in enumerate(geometry(s) if n else []):
  h,w=c['shape'];rel=p-c['C'];xyz=rel@(c['K']@c['R']).T;z=xyz[:,2];xy=np.rint(xyz[:,:2]/np.maximum(z[:,None],1)).astype('i4');xx,yy=xy.T;ix=np.where((xx>3)&(xx<w-4)&(yy>3)&(yy<h-4)&(z>1)&(rel[:,2]<-2))[0]
  if len(ix)<1:continue
  b=depth(c);ix=ix[np.abs(z[ix]-b[yy[ix],xx[ix]])<=.35]
  if not len(ix):continue
  img=next(v/'images'/c['name']for v in Path(c['path']).parents[1:3] if (v/'images'/c['name']).is_file());im=cv2.imread(str(img),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION);req(im.shape[:2]==(h,w),'shape');dc=np.arange(-2,3);chip=im[yy[ix,None,None]+dc[:,None],xx[ix,None,None]+dc[None,:]];b,g,r=np.median(chip,axis=(1,2)).T;bands.append(np.c_[ix,b,g,r]);ok=(g>b*1.12)&(g>r*1.025)&(2*g-r-b>20)&(g>47);k=ix[ok];tally[ix]+=1;unit=rel[k]/np.linalg.norm(rel[k],axis=1)[:,None];old=good[k]>0;sep[k[old]]=np.maximum(sep[k[old]],np.arccos(np.clip(np.sum(unit[old]*normals[k[old]],axis=1),-1,1)));normals[k[~old]]=unit[~old];good[k]+=1;views.append(dict(frame=c['name'],model_only=c['role']=='modeling',depth=c['sha256'],photo=sha(img),tested=len(ix),green=int(ok.sum())))
 def expand(arr):
  v=np.zeros_like(q,dtype=arr.dtype);v[y,x]=arr;return v
 u1=expand((good>=3)&(good>=.7*tally)&(sep>=math.radians(8)));ids,count=nd.label(u1);counts=np.bincount(ids.ravel());touch=nd.binary_dilation(green)&u1;relabel=u1&(counts[ids]>=6)&np.isin(ids,np.unique(ids[touch]));np.savez_compressed(path,samples=np.vstack(bands) if bands else np.empty((0,4)),xy=np.c_[x,y],relabel=relabel,locked=L,blue=expand(good),grass_votes=expand(good),valid=expand(tally),separation=expand(sep));save(path.with_suffix('.json'),dict(site=s,checks=n,tested=int(np.sum(tally>=3)),green=int(u1.sum()),seeded=int(relabel.sum()),views=views,definition='blue field = accepted green votes, legacy test key. Enforce 3 inliers at 35cm, angle, count 70%, connected to grass, not contact-protected. Observed height does not establish semantic class; any change demoted to inferred.',source=sha(__file__),sha=sha(path)));print(s,n,len(views),u1.sum(),relabel.sum(),flush=True)
if __name__=='__main__':
 for s in sys.argv[1:]:screen(s)
