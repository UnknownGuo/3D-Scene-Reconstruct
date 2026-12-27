from policy import *
from PIL import Image
from scipy import ndimage
plt=open_fig()
D=Path(os.environ['U'])/'docs';D.mkdir(exist_ok=True)
def errorplot():
    loss=load(O/'rules/losses.json')
    cases=loss[::3]
    fig,axs=plt.subplots(2,5,figsize=(12.3,5.85),layout='constrained')
    for ax,q in zip(axs.flat,cases):
        k=q['id'];s=q['site'];a=np.load(O/'fit'/s/k/'linked/oof.npz')
        U=a['U'];err=U[:,2]-a['reference'];v=ax.scatter(*U[:,:2].T,c=err,vmin=-.6,vmax=.6,cmap='RdBu_r',marker='s',s=max(2,16300/len(U)),lw=0)
        ax.set(aspect='equal',xticks=[],yticks=[]);ax.set_title(('P  'if s=='plymouth' else 'V  ')+k+'   ·   '+str(int((abs(err)>.30).sum()))+'/'+str(len(err)),fontsize=10,color='#18354b')
        ax.set_facecolor('#f0f4f6')
        for p in ax.spines.values():p.set_visible(False)
    fig.colorbar(v,ax=axs,orientation='horizontal',fraction=.05,aspect=60,label='Observed minus predicted height (m)   /   clipped to ±0.60 m')
    fig.savefig(D/'errors.png',dpi=155);plt.close(fig)
def patches():
    p=O/'movable_rim/plymouth/B001';a=np.load(p/'votes.npz')
    fig,axs=plt.subplots(1,4,figsize=(12,4.0),layout='constrained')
    m={r['variant']:r for r in load(p/'paired.json')['summary']}
    for ax,key in zip(axs,'ABCD'):
        for t,c in [(3,'#2588af'),(2,'#df592c'),(4,'#1e1d31')]:
            x=a[key+str(t)];x=x[x[:,3]>=2];xy=np.unique(x[:,:2],axis=0)/4;ax.scatter(*xy.T,marker='s',s=1.85,lw=0,color=c)
        ax.set(aspect='equal',xticks=[],yticks=[],facecolor='#f3f5f6');ax.set_title('%s     %.2f m²'%(key,m[key]['spatial']['2']['max_xy_m2']),fontsize=12,color='#15354a')
        for p in ax.spines.values():p.set_visible(False)
    for fun in ['x','y']:
        lim=np.array([getattr(ax,'get_'+fun+'lim')() for ax in axs])
        lo=lim[:,0].min();hi=lim[:,1].max()
        for ax in axs:getattr(ax,'set_'+fun+'lim')(lo,hi)
    fig.savefig(D/'depth.png',dpi=155,bbox_inches='tight');plt.close(fig)
def draw(site):
    from validate import scenes,verify_result
    from pixelcheck import render
    verify_result(W/'survey'/site/'v1')
    models,selected,offset=scenes(site)
    V,F,T=models['base'];U=V[np.unique(F[T>0])]
    mid=U.mean(axis=0)
    front=np.array([.45,-.86,.82]);front/=np.linalg.norm(front)
    h=np.cross([0.,0.,1],front);h/=np.linalg.norm(h)
    rot=np.array([h,np.cross(h,front),-front])
    uv=(U-mid)@rot.T;mn=uv.min(axis=0);mx=uv.max(axis=0);r=(mn+mx)/2
    scale=min(2550/max(mx[0]-mn[0],1),1500/max(mx[1]-mn[1],1))
    H,Wd=1600,2670;light=np.array([-.48,-.35,.807]);light/=np.linalg.norm(light)
    for k,(v,f,t) in models.items():
        # Orthographic projection via a distant perspective camera.
        cam=dict(shape=(H,Wd),K=np.array([[scale*1.e5,0,Wd/2],[0,scale*1.e5,H/2],[0,0,1.]]),R=rot,t=-rot@mid-r+[0,0,1.e5])
        cam['C']=-rot.T@cam['t']
        z,ids=render(cam,v,f);mask=ids>=0
        surf=v[f];n=np.cross(surf[:,1]-surf[:,0],surf[:,2]-surf[:,0]);n=n/np.maximum(1e-9,np.linalg.norm(n,axis=1)[:,None])
        colors=np.where((t>0)[:,None],[126,159,176],[216,224,224])
        colors[np.isin(t,selected)]=[244,150,66] if k=='base'else [32,180,158]
        shad=np.where(t>0,.67+.4*np.maximum(0,n@light),.89+.14*np.maximum(0,n@light))
        pixels=np.full((H,Wd,3),[243,246,247],np.uint8)
        pixels[mask]=np.clip(colors*shad[:,None],0,255).astype('uint8')[ids[mask]]
        labels=np.where(mask,t[ids],-1)
        edge=(ndimage.maximum_filter(labels,3)!=ndimage.minimum_filter(labels,3))&(labels>0)
        pixels[edge]=pixels[edge]*.64
        print(site,k,'building pixels',(labels>0).sum(),'selected',np.isin(labels,selected).sum(),flush=True)
        view=Image.fromarray(pixels).resize((1335,800),Image.Resampling.LANCZOS)
        if len(selected)==1:
            from PIL import ImageDraw
            ref=V[np.unique(F[T==selected[0]])]
            coord=((ref-mid)@rot.T-r)[:,:2]*scale/2+np.array([Wd/4,H/4])
            a,b=(coord.max(0)+coord.min(0))*.5;radius=np.linalg.norm(np.ptp(coord,axis=0))*.5+12
            pen=ImageDraw.Draw(view)
            for width,color in [(6,'#ffffff'),(4,'#c94325')]:
                pen.ellipse([a-radius,b-radius,a+radius,b+radius],outline=color,width=width)
        view.save(D/(site+'-'+k+'.jpg'),quality=93)
if __name__=='__main__':
    if sys.argv[1]=='errors':errorplot();patches()
    else:draw(sys.argv[1])
