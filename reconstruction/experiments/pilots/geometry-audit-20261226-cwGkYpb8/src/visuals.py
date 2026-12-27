"""Geometric plots of held-out errors and renders of serialized surfaces.
Source RGB crops are copied unmodified, never processed for measurement here."""
from foundation import *
import proof,views,registered
from rhythm import local
from cohort import W,EXP,units
from PIL import Image
import cv2
def camera(c,cams):
    k=c['target'];site=c['site']
    d=ROOT/'batch'/site
    choice=load(d/'display_book.json')['entries'][k]
    row=next(q for q in cams.rows(c)if q['index']==choice['index'])
    need(row['id']==choice['frame'],'reference view')
    cam=cams.cams[row['raw']].copy()
    x,y,u,v=row['crop'];mat=cam['K'].copy();mat[:2,2]-=[x,y]
    cam.update(K=mat,shape=(v-y,u-x))
    ring=sh.get_coordinates(sh.segmentize(sh.from_geojson(c['roof']),.55))
    xyz=np.c_[ring,np.full(len(ring),c['z0'])]
    p,z=views.project(cam,xyz);lo=p[z>0].min(0);hi=p[z>0].max(0);h,w=cam['shape']
    margin=np.maximum(.12*(hi-lo),20)
    x0,y0=np.maximum(0,np.floor(lo-margin).astype(int))
    x1,y1=np.minimum([w,h],np.ceil(hi+margin).astype(int))
    if x1-x0<24 or y1-y0<24:x0,y0,x1,y1=0,0,w,h
    K=mat.copy();K[:2,2]-=[x0,y0]
    return dict(cam,K=K,shape=(y1-y0,x1-x0)),dict(name=row['raw'],role=row['role'],crop=row['crop'],camera=K)
def render(cam,items,style='study'):
    base,detail,wall=[np.array(t)for t in ([70,145,156],[246,160,64],[209,201,184])]
    painted=[]
    for k,(v,f,tag) in items.items():
        a,b,c=v[f].astype(float).transpose(1,0,2);n=np.cross(b-a,c-a)
        n/=np.maximum(np.linalg.norm(n,axis=1)[:,None],1.e-12)
        power=np.clip(.70+.39*(n@np.array([-.53,-.48,.70]))+.12*n[:,2],.34,1.17)
        rgb=np.tile(base,(len(f),1))
        if k.startswith('unit') or k.startswith('post'):rgb[:]=detail
        if k=='wall':rgb[:]=wall
        if k=='roof':
            rgb[(tag>=1000)&(tag<5000)]=detail
            rgb[(tag>=5000)&(tag<20000)]=[155,204,207]
            rgb[tag==50]=[139,203,189]
            rgb[tag==900]=[172,174,166];rgb[tag>=20000]=[159,180,184]
        painted.append(np.clip(power[:,None]*rgb,0,255).astype('uint8'))
    h,w=cam['shape'];s=min(2.3,1460/max(h,w))
    q=dict(cam,K=np.diag([s,s,1])@cam['K'],shape=(round(h*s),round(w*s)))
    z,idx=registered.render(q,*registered.fuse([v[:2]for v in items.values()]))
    m=idx>=0;background=np.full((*m.shape,3),[236,241,241],dtype='uint8')
    background[m]=np.vstack(painted)[idx[m]]
    a=np.where(m,z,0.).astype('f')
    edge=m&((cv2.dilate(a,np.ones((3,3),np.uint8))-cv2.erode(a,np.ones((3,3),np.uint8)))>.28)
    background[edge]=(background[edge]*.64).astype('u1')
    return Image.fromarray(background)
def pictures(site,ks,dest,review):
    cams=registered.Cameras();dest.mkdir(parents=True,exist_ok=True)
    inv=load('inventory.json');book={}
    if ks==['all']:ks=[k for k,r in inv.items()if r['category']=='building']
    for k in ks:
        c=inv[k];cam,receipt=camera(c,cams)
        prefix=site+'-'+k
        for name in ['rgb','enabled','actual','frozen']:
            p=ROOT/'docs/assets/cases'/(prefix+'-'+name+'.jpg')
            if p.is_file():
                shutil.copyfile(p,dest/p.name);need(digest(p)==digest(dest/p.name),'image changed')
        row=load(review/site/k/'decision.json')
        old=ROOT/'batch'/site/'objects'/k
        if row['old_candidate']=='adjacent':old=old/'adaptive'
        previous=units(old,'geometry')
        previous_image=render(cam,previous)
        previous_image.thumbnail((1180,850),Image.Resampling.LANCZOS)
        previous_image.save(dest/(prefix+'-before.png'),optimize=True)
        path=row.get('evidence')
        book[k]=dict(view=receipt,geometry=path,initial=digest(old/'geometry.npz'))
        if path:
            chunks=units(W/path)
            image=render(cam,chunks)
            image.thumbnail((1180,850),Image.Resampling.LANCZOS)
            image.save(dest/(prefix+'-new.png'),optimize=True)
            book[k].update(serialized=digest(W/path/'full.npz'))
    save(dest/(site+'-cameras.json'),book)
def chart_settings():
    plt=open_fig()
    plt.rcParams.update({'font.family':'Noto Sans CJK SC','font.size':11,'axes.unicode_minus':False,
        'axes.edgecolor':'#d2dcdf','axes.linewidth':.8,'text.color':'#153437','axes.labelcolor':'#30494e','xtick.color':'#506568','ytick.color':'#506568','figure.facecolor':'white'})
    return plt
def plots(dest):
    plt=chart_settings()
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    p=ROOT/'batch/plymouth/objects/B014'
    v=np.load(p/'adaptive/oof.npz');T=load(p/'fit.json')['T']
    U=v['U'];uv=local(T,U);N=int(np.load(p/'samples.npz')['N'])
    refs=Path('plymouth/B014');b=EXP/'v2_both'/refs
    m=load(b/'full_model.json')
    sets=[('上轮分层与插值',v['proposed']),('优先找回低层',np.load(EXP/'regular'/refs/'oof.npz')['pred']),('平衡两侧错分',np.load(b/'oof.npz')['pred'])]
    fig,axs=plt.subplots(1,3,figsize=(11.6,4.25));fig.subplots_adjust(left=.055,right=.99,top=.79,bottom=.19,wspace=.24)
    for ax,(title,z) in zip(axs,sets):
        outer=local(T,sh.get_coordinates(sh.from_geojson(load(p/'case.json')['roof'])))
        ax.plot(*outer.T,lw=1.05,color='#738384')
        low=np.arange(len(U))>=N;guess=z<16
        a=low&~guess;h=~low&guess
        for flag,col,size in [(~low,'#b7ced4',10),(low,'#449784',11),(h,'#ce623a',19),(a,'#662e80',20)]:
            ax.scatter(*uv[flag].T,s=size,marker='o',c=col,edgecolors='none')
        ax.set(xlim=(-.5,4.75),ylim=(3.0,12.08),xticks=[0,1,2,3,4],yticks=[4,6,8,10,12])
        ax.set_aspect(.59);ax.set_title(title+'\n低层错分 %d 格　上层错分 %d 格'%(sum(a),sum(h)),size=11,pad=10)
        ax.tick_params(labelsize=9,length=2)
    axs[0].set_ylabel('局部坐标（米）',fontsize=10)
    fig.legend(handles=[Patch(facecolor=col,label=label)for col,label in [('#449784','原低层格'),('#b7ced4','原上层格'),('#662e80','低层判为高层'),('#ce623a','高层判为低层')]],ncol=4,loc='lower center',frameon=False,fontsize=10,bbox_to_anchor=(.5,.015))
    fig.savefig(dest/'b014-errors.png',dpi=170);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11.5,4.3));fig.subplots_adjust(left=.06,right=.99,top=.82,bottom=.22,wspace=.17)
    for ax,k in zip(axs,['B045','B046']):
        q=EXP/'vault3/industrial'/k
        data=[load(i)['detail']for i in [EXP/'current_check/industrial'/k/'regions.json',q/'plain_regions.json',q/'regions.json']]
        marks=['span_%02d'%i for i in range(9)]
        for j,(rr,label,color)in enumerate(zip(data,['上轮实体','本轮屋壳及采光带','再加入条状构件'],['#8b9da3','#c99249','#16766f'])):
            y=[100*max(g['p90']for g in rr[t]['folds'])for t in marks]
            ax.bar(np.arange(9)+.235*(j-1),y,width=.22,label=label,color=color,zorder=3)
        ax.set_xticks(range(9),['边 0','1','2','3','4','5','6','7','边 8'])
        ax.set_title('工业区 '+k,fontsize=13,pad=9)
        ax.set_ylim(0,100);ax.set_axisbelow(True);ax.grid(axis='y',lw=.6,c='#d9e4e4')
        ax.axhline(30,color='#b74b42',ls='--',lw=1.2,zorder=4);ax.tick_params(length=0,pad=6,labelsize=9)
        for a in ['top','right']:ax.spines[a].set_visible(False)
    axs[0].set_ylabel('三折最差 P90（厘米）',size=10)
    handles,labels=axs[0].get_legend_handles_labels()
    fig.legend(handles=handles+[Line2D([0],[0],color='#b74b42',ls='--',lw=1.2)],labels=labels+['30 厘米门槛'],loc='lower center',ncol=4,fontsize=10,frameon=False,bbox_to_anchor=(.5,.02))
    fig.savefig(dest/'vaults.png',dpi=165);plt.close(fig)
if __name__=='__main__':
    dest=Path(sys.argv[1]);dest.mkdir(exist_ok=True,parents=True)
    if sys.argv[2]=='plots':plots(dest)
    else:pictures(load('scene.json')['site'],sys.argv[3:],dest,Path(sys.argv[2]))
