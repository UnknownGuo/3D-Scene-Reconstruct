"""Read actual serialized candidates and build paired images in the recorded cameras."""
from topology_base import *
from visuals import chart_settings,render,camera
from assembly2 import locked
import registered as rg
from PIL import Image
D=W/'docs/assets';OUT=P2/'assessment'
def crop_camera(cams,row):
    raw=next(k for k,v in cams.index.items()if v==row['index']);cam=cams.cams[raw]
    a,b,c,d=row['crop'];K=cam['K'].copy();K[:2,2]-=[a,b]
    return dict(cam,K=K,shape=(d-b,c-a))
def store(cam,items,filename):
    image=render(cam,items)
    image.thumbnail((1220,880),Image.Resampling.LANCZOS)
    image.save(D/(filename+'.png'),optimize=True)
def native_parts(arr,k,tag):
    return {u.split('_v')[0].split('.')[-1]:tuple(arr[u[:-2]+'_'+p]for p in ['v','f','id'])for u in arr if u.startswith(k+'.'+tag+'.')and u.endswith('_v')}
def draw(s):
    state=load(OUT/s/'state.json')
    inv=load('inventory.json');cams=rg.Cameras();rows,base,sc=scene11(s,bundles('.'))
    proof={};native=dict(np.load(P2/'scenes'/s/'native.npz'))
    for k,z in state['selected'].items():
        cam,r=camera(inv[k],cams)
        stem='p2-'+s+'-'+k
        store(cam,base[k],stem+'-11');store(cam,native_parts(native,k,'topo'),stem+'-13')
        old=P2/z['evidence']/'fixed'
        if z['choice']=='linked' and (old/'geometry.npz').is_file():store(cam,read_parts(old),stem+'-fixed')
        proof[k]=dict(source='native',camera=r,changed=z['geometry_sha256'])
    for e in state['diagnostics']:
        k=e['id'];stem='p2-'+s+'-'+k;obs=load(P2/e['source'])
        panel=native_parts(native,k,'hyp')
        if e['type']=='entry':
            records=load(P2/'analysis/entry'/s/'checks.json')[k][obs['face']]
            row=next(x for x in records['views']if x['index']==obs['observed']['frame'])
            cam=crop_camera(cams,row);source=P2/obs['photo']
            shutil.copyfile(source,D/(stem+'-rgb.jpg'))
            store(cam,base[k],stem+'-11')
            store(cam,read_parts(P2/'extent'/s/k/'linked'),stem+'-closed')
            store(cam,panel,stem+'-14')
            proof[k]=dict(camera=row,source_sha256=digest(source),changed=e['sha256'])
        else:
            p=P2/'proposals/suspects'/s/k
            prior=read_parts(p/'full');views0=load(p/'views.json')['frames']
            c=inv[k];sample=np.array(sh.from_geojson(c['roof']).centroid.coords[0]);center=np.r_[sample,c['z0']]
            view=sorted([r for r in views0 if r['role']=='primary'],key=lambda q:(cams.cams[q['name']]['C'][2]-center[2])/np.linalg.norm(cams.cams[q['name']]['C']-center))[-1]
            cam=crop_camera(cams,view);store(cam,panel,stem+'-14');store(cam,prior,stem+'-source')
            shutil.copyfile(p/'nadir.jpg',D/(stem+'-rgb.jpg'))
            for i in [1,2]:
                photo=p/('side%d.jpg'%i)
                if photo.is_file():shutil.copyfile(photo,D/(stem+'-side%d.jpg'%i))
            proof[k]=dict(camera={h:view[h]for h in ['index','crop']},source_sha256=digest(p/'nadir.jpg'),changed=e['sha256'])
    save(OUT/s/'pictures.json',proof)
def charts():
    plt=chart_settings()
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    records=load(OUT/'rows.json');a=load(OUT/'external/results.json');data=load(OUT/'external/reference.json')
    left={k:sh.from_geojson(v['projected'])for k,v in data['objects'].items()}
    right={r['id']:sh.from_geojson(r['outline'])for r in records if r['site']=='plymouth'}
    nominal=next(v for v in a['variants']if v['mode']=='after13'and v['scope']=='interior' and v['threshold']==.5 and not v['x']and not v['y'])
    fig,(ax,sub)=plt.subplots(1,2,figsize=(12.8,5.34),width_ratios=[1.38,1.])
    ax.set_aspect('equal');ax.set_title('Plymouth　外部轮廓与纠错版',loc='left',pad=10,fontweight='bold',fontsize=13)
    for q0,j,fill,border,bad,edge in [(left,0,'#c4ded6','#528879','#AD5330','#cbcfc9'),(right,1,'none','#0c4058','#83396a','#a1a7a2')]:
        matched={m[j] for m in nominal['pairs']};exclude=set(nominal[['excluded_ref','excluded_model'][j]])
        for k,q in q0.items():
            for g in sh.get_parts(q):
                if g.geom_type!='Polygon':continue
                col=edge if k in exclude else border if k in matched else bad
                ax.fill(*g.exterior.xy,facecolor=fill if k in matched or j else '#f7e0cd' if k not in exclude else '#eeeeee',edgecolor=col,
                        lw=.96 if j else .78,linestyle='-' if k not in exclude else '--',zorder=2+j)
    q=sh.box(*a['grid']);inner=q.buffer(-5,join_style='mitre')
    ax.plot(*inner.exterior.xy,color='#718483',ls=':',lw=.9)
    ax.set(xlim=(0,a['grid'][2]),ylim=(0,a['grid'][3]),xticks=[0,100,200,300,400],yticks=[0,100,200,300],xlabel='东向距离（米）',ylabel='北向距离（米）')
    ax.tick_params(length=0,labelsize=9)
    sub.set_title('配对数量对阈值和定位偏差的敏感性',loc='left',pad=10,fontweight='bold',fontsize=13)
    vals=[z for z in a['variants']if z['scope']=='interior'and z['mode']=='after13']
    i=np.arange(len(vals));colors=['#a4c8c1' if j!=1 else '#00645f'for j in i]
    sub.barh(i,[z['paired']for z in vals],color=colors,height=.52)
    sub.set_yticks(i,['IoU 0.25','IoU 0.50','IoU 0.75','西移 2 米','东移 2 米','南移 2 米','北移 2 米']);sub.invert_yaxis()
    sub.set_xlim(0,1.11*max(1,max(v['paired']for v in vals)));sub.set_xlabel('一对一配对数（栋）')
    for ii,v in enumerate(vals):sub.text(v['paired']+.9,ii,str(v['paired']),va='center',fontsize=11)
    sub.spines[['top','bottom','left','right']].set_visible(False)
    sub.tick_params(length=0);sub.axhline(2.5,color='#ccc',ls='--',lw=.76);sub.grid(axis='x',color='#e1e7e6');sub.set_axisbelow(True)
    fig.legend(handles=[Patch(facecolor=fc,edgecolor=ec,label=nm)for fc,ec,nm in [('#c4ded6','#528879','外部已配对'),('white','#0c4058','模型已配对'),('#f7e0cd','#ad5330','外部未配对'),('white','#83396a','模型未配对'),('#eeeeee','#a1a7a2','边缘单列')]],fontsize=10,ncol=5,frameon=False,loc='lower center')
    fig.subplots_adjust(bottom=.21,right=.975,left=.04,top=.88,wspace=.22)
    fig.savefig(D/'p2-map.png',dpi=154);plt.close(fig)
    order=sorted([r for r in records if r['applied']],key=lambda r:(r['mode'],r['site'],r['id']))
    fig,axs=plt.subplots(2,4,figsize=(13.9,6.8));colors=['#529e8d','#c3653d']
    for i,r in enumerate(order):
        ax=axs.flat[i];p=sh.from_geojson(r['prior_outline']);q=sh.from_geojson(r['outline'])
        ax.fill(*p.exterior.xy,facecolor='#f1f3ee',edgecolor='none')
        for part,col in zip([q.difference(p),p.difference(q)],colors):
            for v in sh.get_parts(part):
                if v.geom_type=='Polygon':ax.fill(*v.exterior.xy,facecolor=col,lw=0)
        ax.plot(*p.exterior.xy,ls=':',color='#a2562e',lw=1);ax.plot(*q.exterior.xy,color='#164458',lw=1.1)
        ax.set_aspect('equal');ax.axis('off')
        before=r['review_before30'];after=r['review_after30'];n=r['review_n']
        label=('村庄'if r['site']=='village_farm'else 'Plymouth')+' '+r['id']
        ax.set_title(label+'   +%.2f'%(100*(after-before)/n),loc='center',fontsize=11.5,fontweight='bold')
    ax=axs.flat[-1];ax.axis('off')
    ax.legend(handles=[Patch(facecolor=colors[i],label=v)for i,v in enumerate(['增加范围','收回范围'])]+
     [Line2D([0],[0],color=c,ls=ls,lw=1.4,label=label)for c,ls,label in [('#a2562e',':','原轮廓'),('#164458','-','本次边界')]],loc='center left',frameon=False,fontsize=12)
    fig.subplots_adjust(top=.91,bottom=.055,left=.03,right=.98,wspace=.28,hspace=.39)
    fig.savefig(D/'p2-outlines.png',dpi=151);plt.close(fig)
if __name__=='__main__':
    locked(P2)
    if len(sys.argv)>1:draw(sys.argv[1])
    else:charts()
