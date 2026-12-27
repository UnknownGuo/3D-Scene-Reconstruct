from roofplanes import *
import views,cv2
from PIL import Image
for case in ['tower','village','home']:
 os.chdir(ROOT/'runs'/case)
 c,j,A=runtime();P=sh.from_geojson(c['roof']);R=load(ROOT/'experiments'/(case+'_initial.json'));rows=load('frames.json')['frames']
 T=R['T'];d=(T['extent'][0]+2)/900
 u,v=np.meshgrid(np.arange(-1,T['extent'][0]+1,d),np.arange(T['extent'][1]+1,-1,-d))
 xy=back(T,np.c_[u.ravel(),v.ravel()]);xyz=np.c_[xy,surface(R['planes'],xy).min(1)];pr=np.zeros(len(xy));img=np.full((len(xy),3),235,np.uint8)
 for row in rows:
    if row['role']!='primary':continue
    cam,im=views.read(row)
    ab,z=views.project(cam,xyz);h,w=im.shape[:2];x,y=ab.T
    m=(x>1)&(x<w-1)&(y>1)&(y<h-1)&(z>0)
    ind=np.flatnonzero(m);i,j=np.rint(ab[m]).astype(int).T
    dd=abs(cam['z'][j,i]-z[m])
    quality=(cam['C'][2]-xyz[m,2])/np.linalg.norm(cam['C']-xyz[m],axis=1)*.5+.22*(dd<.3)+.25*(dd<.1)+.05*cam['K'][0,0]/(z[m]*60)
    use=pr[ind]<quality
    img[ind[use]]=im[j[use],i[use]];pr[ind[use]]=quality[use]
 img=img.reshape(u.shape+(3,))
 pc=local(T,sh.get_coordinates(P));pc[:,1]=T['extent'][1]-pc[:,1];pc+=1;pc/=d
 cv2.polylines(img,[np.rint(pc).astype('i')],True,(0,220,255),2)
 cv2.imwrite(str(ROOT/'experiments'/('orth_'+case+'.jpg')),img)
