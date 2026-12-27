from pixelcheck import *
c,j,A=runtime();models=set_models(c)
for row in load('frames.json')['frames']:
 if row['id'] not in ['F000490','F000466','F000487','F000314','F000273']:continue
 v,f,col,t=models['main'];cam,im=views.read(row)
 zz,ids=render(cam,v,f)
 ok=ids>=0; vec=v[f];n=np.cross(vec[:,1]-vec[:,0],vec[:,2]-vec[:,0]);n/=np.linalg.norm(n,axis=1,keepdims=True)
 clr=np.array([np.frombuffer(bytes.fromhex(v),dtype=np.uint8)[::-1] for v in load('plan.json')['palette'].values()])
 shd=np.maximum(.32,.51+.55*(n@np.array([.26,-.43,.864])))
 sky=np.full_like(im,230);sky[ok]=(shd[:,None]*clr[col])[ids[ok]].clip(0,255)
 gy,gx,z,_=rays(c,cam);e=zz[gy,gx]-z
 residual=np.full_like(im,225);residual[gy,gx]=[112,145,67]
 for m,rgb in ((abs(e)>.3,[57,190,231]),(e>.5,[35,45,211]),(e<-.5,[192,75,35]),(~np.isfinite(e),[70,20,60])):
  residual[gy[m],gx[m]]=rgb
 cv2.imwrite('see'+row['id']+'.jpg',cv2.resize(np.vstack([np.hstack([im,sky]),np.hstack([cv2.addWeighted(im,.55,sky,.45,0.),residual])]),(1380,1000),interpolation=cv2.INTER_AREA))
