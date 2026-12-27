"""Training-only colored height plots, synthetic diagnostic geometry (no photographs)."""
from domains import *
from scipy.interpolate import griddata
from PIL import Image,ImageDraw
from scipy.ndimage import median_filter

if __name__=='__main__':
    paths=sys.argv[2:];width=340;height=240
    img=Image.new('RGB',(width*4,height*((len(paths)+3)//4)),'white');draw=ImageDraw.Draw(img)
    for i,p in enumerate(paths):
        s,k=p.split('/')
        q=read(BASE/(p+'.npz'));v=q['v'];z=np.load(M/'sight'/(p+'.npz'));X=z['p'];h,face=project_roof(q,X)
        ok=z['normal_ok']&(abs(z['n'][:,2])>.5)&np.isfinite(h)&(abs(h-X[:,2])<4)
        X=X[ok];lo,hi=v[:,:2].min(0),v[:,:2].max(0)
        span=np.ptp(v[:,:2],axis=0);scale=min((width-10)/span[0],(height-28)/span[1])
        if len(X)<5:continue
        low,high=np.quantile(X[:,2],[.03,.97])
        w,h=np.round(span*scale).astype('i')
        x,y=np.meshgrid(np.arange(w)/scale+lo[0],hi[1]-np.arange(h)/scale)
        d,j=cKDTree(X[:,:2]).query(np.c_[x.ravel(),y.ravel()]);values=X[j,2]
        p0=np.clip((values-low)/max(.15,high-low),0,1)
        colors=np.array([[35,50,140],[45,133,210],[58,211,197],[244,218,40],[249,117,22],[167,18,24]]);rgb=np.array([np.interp(p0,np.linspace(0,1,len(colors)),cc)for cc in colors.T],dtype=np.uint8).T.copy();rgb[d>.45]=255
        offset=((i%4)*width,(i//4)*height)
        img.paste(Image.fromarray(rgb.reshape(h,w,3)),(offset[0]+(width-w)//2,offset[1]+23))
        draw.text((offset[0]+8,offset[1]+1),f'{p} [{low:.2f}, {high:.2f}]','black')
    img.save(M/(sys.argv[1]+'.jpg'),quality=86)
