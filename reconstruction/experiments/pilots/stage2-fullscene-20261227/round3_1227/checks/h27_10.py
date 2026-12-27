"""Read-only D5 water evidence. Target at measured water plane, not old spike top."""
from core import *
from photo import bundle,sensor,ModelingImages,depth
from scipy import ndimage as nd
from itertools import combinations
from functools import lru_cache
import cv2, math, collections
cv2.setNumThreads(1)
root=Path('../round3_1227/private/initial/survey');s='reservoir';rec=[z for z in load(root/'records.json')if z['id']=='H27'];
cams=bundle(s)[0];C,R,K,dim=[np.stack([c[k]for c in cams])for k in ['C','R','K','shape']];img=ModelingImages();cached=lru_cache(8)(lambda i:depth(cams[i]));jobs=collections.defaultdict(list)
for t in rec:
 dr=C-t['xyz'];norm=np.linalg.norm(dr,axis=1);u=dr/norm[:,None];q=np.einsum('nij,nj->ni',R,-dr);uv=np.einsum('nij,nj->ni',K,q);uv=uv[:,:2]/np.maximum(1.e-4,uv[:,2,None]);span=np.clip(np.round(K[:,0,0]*7.2/norm*.5),60,141).astype('i');ok=(q[:,2]>0)&(u[:,2]>.45)&(np.minimum(uv,dim[:,::-1]-uv)>span[:,None]+4).all(1);score=K[:,0,0]/norm*u[:,2];sel=[];pool=[]
 ids=np.where(ok)[0];assert len(ids)==2 and all(z['role']=='modeling'for z in cams);A=np.degrees(np.arccos(np.clip(u@u.T,-1,1)));triples=[abc for abc in combinations(ids,3)if min(A[a,b]for a,b in combinations(abc,2))>=13];sel=[cams[i]['name']for i in ids];e=Path(__file__).resolve().parents[1];assert sorted(sel)==sorted(z['name']for z in t['images']);save(e/'review10/h27.json',dict(cameras=len(cams),eligible=sorted(sel),triplets=len(triples),script=sha(__file__),target=t['id'],records=sha(root/'records.json'),rule=sha(e/'vision/projection_all.py'),angle=float(A[ids[0],ids[1]]),candidates=[dict(name=z['name'],front=bool(q[i,2]>0),cosine_z=float(u[i,2]),margin=float((np.minimum(uv[i],dim[i,::-1]-uv[i])-span[i]-4).min()),eligible=bool(ok[i]),depth=z['sha256'])for i,z in enumerate(cams)]));print(t['id'],sel,len(cams),len(triples))
