from registry4 import *
import math
def gallery(images,path,col=4,w=320,h=210):
    sheet=np.full((int(math.ceil(len(images)/col))*h,w*col,3),25,np.uint8)
    for i,(name,img)in enumerate(images):
        if isinstance(img,Path):img=cv2.imread(str(img))
        if img is None:continue
        H,W=img.shape[:2];k=min((w-4)/W,(h-22)/H)
        out=cv2.resize(img,(int(k*W),int(k*H)),interpolation=cv2.INTER_AREA)
        l=(i%col)*w+(w-out.shape[1])//2;j=(i//col)*h+20
        sheet[j:j+out.shape[0],l:l+out.shape[1]]=out
        cv2.putText(sheet,name,((i%col)*w+5,j-5),cv2.FONT_HERSHEY_SIMPLEX,.52,(185,240,240),1,cv2.LINE_AA)
    cv2.imwrite(str(path),sheet)
if __name__=='__main__':
    rows=readlist()
    for name in sorted(set(k.split('/')[0]for k in rows)):
        images=[(k.split('/')[1],A/'jobs'/x['tag']/k/'roof.png')for k,x in sorted(rows.items()) if k.startswith(name+'/')]
        for j in range(0,len(images),20):gallery(images[j:j+20],D/'docs'/f'{name}{j//20}.jpg')
