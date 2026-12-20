"""Camera regression only. No opening of evaluation or reserve photographs."""
from geometry import *
import cv2
def unique(matches):
 a=defaultdict(set);b=defaultdict(set)
 for x,y in matches:a[x].add(y);b[y].add(x)
 return sorted((x,y) for x,y in set(matches) if len(a[x])==len(b[y])==1)
def pose(xy,xyz,K,dist):
 if len(xy)<6:return dict(status='insufficient')
 cv2.setRNGSeed(73)
 ok,r,t,ix=cv2.solvePnPRansac(xyz,xy,K,dist,iterationsCount=500,reprojectionError=4.,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
 if not ok or ix is None or len(ix)<6:return dict(status='failed')
 r,t=cv2.solvePnPRefineLM(xyz[ix[:,0]],xy[ix[:,0]],K,dist,r,t)
 R=cv2.Rodrigues(r)[0];C=camcenter(R,t)
 y=cv2.projectPoints(xyz,r,t,K,dist)[0].reshape(-1,2)
 e=np.linalg.norm(y-xy,axis=1)
 return dict(status='located',R=R,t=t.ravel(),C=C,n=len(xy),inliers=len(ix),residual=quant(e),inlier_error=quant(e[ix[:,0]]))
def dry(s):
 root=work(s);d,mp,c,dp=dense(s,root);m=model(s)
 rec=pc.Reconstruction(str(d/'sparse'));rows=[]
 for im in rec.images.values():
  n=im.name;R,t,C,K,w,h=frame(im);pairs=unique([(i,q.point3D_id) for i,q in enumerate(im.points2D) if q.has_point3D()])
  xy=np.array([im.points2D[i].xy for i,j in pairs]);xyz=np.array([rec.points3D[j].xyz for i,j in pairs])
  a=pose(xy,xyz,K,np.zeros(4));a.update(name=n,K=K,distortion=[0]*4,shape=[h,w])
  if a['status']=='located':
   a['self']=np.linalg.norm(a['C']-C);a['delta']=a['C']-np.array([m[mp[n]][k] for k in ('x','y','rel_alt')])
  rows.append(a)
 ok=[q for q in rows if q['status']=='located'];d=errors(np.array([q['delta'] for q in ok]))
 rep=dict(kind='self-track check only, not independent',n=len(m),registered=len(mp),located=len(ok),rtk=d,model=quant([q['self'] for q in ok]),rows=rows,unregistered=sorted(m.keys()-set(mp.values())))
 save(root/'pose_dev.json',rep);print(s,len(ok),rep['model'],d['xy'])
if __name__=='__main__':
 for s in SITES:dry(s)
