"""Find supported photovoltaic lattices using global colour consensus and local frame-line evidence."""
from lattice4 import *
def grid_view(t,q):
    ims=tile_readings(t,q)
    h,w=t['shape'];rect=np.array([[0,0],[w,0],[w,h],[0,h]])
    theta=orientation(ims,rect)
    c=np.array([w*.5,h*.5])
    A=cv2.getRotationMatrix2D(tuple(c),np.degrees(theta),1)
    I=[cv2.warpAffine(im,A,(w,h))for im in ims]
    return I,theta,cv2.invertAffineTransform(A)
def colour(im):
    x=im.astype('f')
    b,g,r=x.transpose(2,0,1)
    rank=((b-r>3)&(g>r-.3)&(r>19)&(b<235)).astype('f')
    return cv2.blur(rank,(9,9))
def map_stats(ims):
    maps=[colour(im)for im in ims]
    color=.6*maps[0]+.4*sum(maps)/len(maps)
    valid=cv2.morphologyEx((color>.455).astype('u1'),cv2.MORPH_CLOSE,np.ones((11,11),'u1'))
    valid=cv2.morphologyEx(valid,cv2.MORPH_OPEN,np.ones((11,11),'u1'))
    n,ids,stats,centres=cv2.connectedComponentsWithStats(valid)
    H,W=ids.shape
    box=[]
    for i,(x,y,w,h,n) in enumerate(stats):
        if not i or n<.018*H*W or n<1250 or min(w,h)<20:continue
        if (x<3 or x+w>W-4 or y<3 or y+h>H-4) and n<.11*H*W:continue
        box.append((i,x,y,w,h,n))
    chosen=np.isin(ids,[i[0]for i in box])
    return color,chosen,ids,box
def edges_record(ims,mask):
    data=[]
    for im in ims:
        gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype('f')
        grad=(gray-.5*np.roll(gray,5,0)-.5*np.roll(gray,-5,0)).clip(-34,95)
        data.append(grad)
    denom=mask.sum(1).max()
    heat=.65*data[0]+.35*sum(data)/len(ims)
    score=(mask*heat).sum(1)/max(1,denom)
    k=find_peaks(score,prominence=2.8,distance=11)[0]
    return [(int(p),round(float(score[p]))) for p in k if score[p]>2]
def inspect_grid(t,q):
    ims,angle,inv=grid_view(t,q)
    color,mask,labels,stats=map_stats(ims);canvas=ims[0].copy()
    canvas[~mask]=np.round(canvas[~mask]*.20)
    print(q.name,t['stem'],round(angle,3),'boxes',[tuple(map(int,s[1:]))for s in stats])
    print('X',edges_record([x.transpose(1,0,2).copy()for x in ims],mask.T))
    print('Y',edges_record(ims,mask))
    cv2.imwrite(str(q/(t['stem']+'_mask.png')),canvas)
if __name__=='__main__':
    for key in readlist():
        q=DATA/key
        for t in load(q/'pvmaps.json'):inspect_grid(t,q)
