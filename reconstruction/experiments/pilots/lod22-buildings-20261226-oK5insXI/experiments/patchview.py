from foundation import *
import views,cv2
from PIL import Image
for site in ['tower','village']:
 os.chdir(ROOT/'runs'/site)
 B=load('proposal.json')['roof_boxes'][0]
 P=sh.from_geojson(B['foot']);z=B['elevation']
 xy=sh.get_coordinates(P);xyz=np.c_[xy,np.full(len(xy),z)]
 n=0;imout=Image.new('RGB',(3*214,2*214),'#eee');scores=[]
 for row in load('frames.json')['frames']:
    cam,im=views.read(row);uv,depth=views.project(cam,xyz);h,w=im.shape[:2]
    if np.min(uv)<5 or uv[:,0].max()>=w-5 or uv[:,1].max()>=h-5:continue
    mask=np.zeros((h,w),'uint8');coords=np.rint(uv).astype('i')
    cv2.fillPoly(mask,[coords],1)
    b,g,r=im[mask==1].astype(float).T;v=(2*g-r-b)/(r+g+b+1)
    scores.append([np.median(v),np.mean(v>.08),np.median(g-r)])
    x,y=coords[:-1].mean(0).astype('i');s=int(np.ptp(coords,axis=0).max()*1.7)
    cv2.polylines(im,[coords],True,(255,170,0),1)
    img=Image.fromarray(im[max(0,y-s):y+s,max(0,x-s):x+s,::-1]).resize((210,210))
    imout.paste(img,((n%3)*214,n//3*214));n+=1
    if n>=6:break
 print(site,np.array(scores).round(2).tolist())
 imout.save(ROOT/'experiments'/(site+'_box.jpg'))
