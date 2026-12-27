"""Read only the frozen inspection pose and the single evaluated exposure.
Reproduce the exact counts, export contour plots only. No raw RGB output."""
from validate import *
from policy import O
def run(key):
    cfg,cat,root=settings(key);base=verify_result(root);site=base['site']
    res=load(root/'evaluation/result.json')
    avail=[x for x in res['records'] if x.get('scores',{}).get('base',{}).get('modified',{}).get('n',0)]
    need(len(avail)==1 and base['preview']==['B041'],'different audit')
    item=avail[0];pose=next(r for r in load(root/'evaluation/poses.json') if r['name']==item['name'])
    q=cat['rows'][int(pose['name'][1:7])];need(q['role']=='check','unauthorized')
    image=Path(cat['root'])/q['rel_path'];need(digest(image)==q['sha256'],'changed check')
    variants,names,offset=scenes(site)
    src=Path(__file__).parent.parent/'src/validate.py'
    # Replay the frozen cartographic projection and edge detection before extracting a quantitative inset.
    data=cv2.imread(str(image),cv2.IMREAD_GRAYSCALE|cv2.IMREAD_IGNORE_ORIENTATION)
    w,h=pose['size'];cam_K=np.array(pose['K']);scale=1440/max(w,h);h,w=round(h*scale),round(w*scale)
    K=cam_K.copy();K[:2]*=scale
    R=np.array(pose['R']);t=np.array(pose['t'])+R@offset
    cam=dict(K=K,R=R,t=t,shape=(h,w));y,x=np.mgrid[:h,:w]
    pts=np.c_[x.ravel()+.5,y.ravel()+.5,np.ones(h*w)]@np.linalg.inv(K).T
    r2=(pts[:,:2]**2).sum(1);pts[:,:2]*=(1+pose['k'][0]*r2[:,None])
    uv=(pts@cam_K.T)[:,:2].reshape(h,w,2).astype('f')-.5
    good=(uv[:,:,0]>=4)&(uv[:,:,0]<data.shape[1]-4)&(uv[:,:,1]>=4)&(uv[:,:,1]<data.shape[0]-4)
    good[:4]=good[-4:]=False;good[:,:4]=good[:,-4:]=False
    im=cv2.remap(data,uv,None,cv2.INTER_LINEAR)
    edges=cv2.Canny(cv2.GaussianBlur(im,(5,5),1.),45,100,L2gradient=True)
    dist=cv2.distanceTransform(255-edges,cv2.DIST_L2,5)
    seen={};xy=[]
    for label,(v,f,tags)in variants.items():
        depth,ii=render(cam,v,f)
        ids=np.zeros((h,w),int);hit=ii>=0;ids[hit]=tags[ii[hit]]
        inside=np.isin(ids,names)&good
        contour=inside&(ndimage.minimum_filter(ids,3)!=ndimage.maximum_filter(ids,3))
        ref=item['scores'][label]
        need(contour.sum()==ref['modified']['n'] and (contour&(dist<=3.)).sum()==ref['modified']['near3']and inside.sum()==ref['modified_pixels'],'contour mismatch')
        xy.append(np.column_stack(np.nonzero(inside)));seen[label]=(inside,contour)
    A=np.vstack(xy)
    y0,x0=np.maximum(0,A.min(0)-23);y1,x1=A.max(0)+24
    plt=open_fig();fig,axes=plt.subplots(1,2,figsize=(9.6,4.3),layout='constrained')
    for ax,(label,(mask,cont)) in zip(axes,seen.items()):
        ref=item['scores'][label]['modified']
        col=np.full((h,w,3),[245,247,249],np.uint8);col[mask]=[214,228,232];col[edges>0]=[162,173,184]
        col[cont&(dist<=3.)]=[0,120,103];col[cont&(dist>3.)]=[222,72,29]
        ax.imshow(col[y0:y1,x0:x1],interpolation='nearest')
        ax.set_title(('01   /   B041' if label=='base'else '08   /   B041')+'      '+str(ref['near3'])+' / '+str(ref['n']),fontsize=12,color='#173a50');ax.axis('off')
    fig.savefig(O.parent/'docs/silhouette.png',dpi=155);plt.close(fig)
    need(verify_result(root)==base,'model drift')
    print('contour verified',item['name'],base['preview'],x0,y0,x1,y1)
if __name__=='__main__':run('public')
