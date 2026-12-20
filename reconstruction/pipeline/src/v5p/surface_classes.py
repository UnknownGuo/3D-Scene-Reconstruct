"""Separate the height source from the surface label, across all three scenes."""
from basis import *
from transport import ring
def labelling(a,ev,hits,rgb):
    src=a['src'];observed=(src==1);ph=src==4
    H,W=src.shape
    h,g,b,dh,dg,db,views,deep,gray,green,brown,wet,foreground,visible=hits.astype('i').transpose(2,0,1)
    # Direct label needs two RGB-mask witnesses or at least one consensus-labelled 3D point.
    total=ev.sum(2)
    def measured(v,u,index):
        by_point=(ev[:,:,index]>0)&(ev[:,:,index]*2>=total)
        by_camera=(u>=2)&(u*3>=deep)
        return observed&(by_point|by_camera)&(wet*2<np.maximum(1,visible))
    hard=measured(h,dh,1)
    soft=measured(g,dg,3)
    soil=measured(b,db,4)
    # Geometric observations need not have a known material. Unresolved ones are shown black.
    label=np.zeros_like(src);reason=np.zeros_like(src)
    label[src==3]=4;reason[src==3]=1
    vote=np.stack([dh+gray*.4+ev[:,:,1],dg+green*.4+ev[:,:,3],db+brown*.4+ev[:,:,4]])
    direct=np.stack([hard,soft,soil]);pick=np.where(direct,vote,-1).argmax(0)
    k=np.array([2,4,5],dtype='u1')
    has=direct.any(0);label[has]=k[pick[has]];reason[has]=1
    road=(label==2)&(src==1)
    # Appearance hints must be consistent across views. Neutral colours on their own are insufficient.
    grass=(green>=2)&(green*2>=views)&(green>gray*.66)
    bare=(brown>=2)&(brown*2>=views)&(brown>green)
    pgray=(gray>=2)&(gray*2>=views)&~grass&~bare
    clear=(views>=2)&(wet*3<visible)&(foreground*4<visible*3)
    near_road=ndi.distance_transform_edt(~road)*.5
    # Shaded asphalt is often faintly blue. Require smooth measured geometry and repeated neutral pixels.
    R,G,B=rgb.astype(float).transpose(2,0,1)
    trend=ndi.median_filter(a['dtm'],size=5)
    rough=ndi.uniform_filter(np.minimum(abs(a['dtm']-trend),1),size=5)
    continuous=observed&(rough<.16)&(abs(a['dtm']-trend)<.32)&(deep>=3)&(green*3<views)&(brown*3<views)
    shaded=continuous&(R>10)&(R<=90)&(B>G*.92)&(B<R*1.5+4)&(G<=B+4)&(B>=R)
    pgray|=shaded
    access=(near_road<=4.)|((h>=2)&(h*3>=views))|((deep>=3)&(gray*4>=views*3)&(near_road<7.))
    # Measured-pixel colour is supporting evidence. Never insert these labels in road_direct.
    access|=continuous&((gray>=3)|(shaded&(deep>=4)))
    possible=clear&(ph|(observed&~has))
    for cond,v in [(grass,4),(bare,5),(pgray&access,2)]:
        use=possible&cond
        label[use]=v;reason[use]=2
    # Preserve unmeasured material as an estimate only, conditioned on local class agreement.
    for sigma in [1.25,3.25,6.]:
        weights=np.stack([ndi.gaussian_filter(((label==v)&(src>0)).astype('f'),sigma) for v in k])
        best=k[weights.argmax(0)];valid=weights.max(0)>.69*weights.sum(0)
        ok=(reason==0)&valid&(weights.sum(0)>.26)
        # A disputed observation remains unresolved even if surrounded by one material.
        same=((best==4)&(green>=2))|((best==5)&(brown>=2))|((best==2)&(gray>=2))
        sel=ok&(ph|(observed&same&clear))
        label[sel]=best[sel];reason[sel]=3
    # A prior label on a placeholder is explicitly an estimate, including the stereo-supported exterior.
    unresolved=ph&(label==0)
    label[unresolved]=a['cls'][unresolved];reason[unresolved&(label>0)]=4
    # Smooth weak isolated speckle only where appearance is uncertain, not on measured materials.
    weights=np.stack([ndi.gaussian_filter((label==v).astype('f'),1.3) for v in k])
    transition=(weights.max(0)>.65)&(reason>1)&(label!=k[weights.argmax(0)])
    label[transition]=k[weights.argmax(0)][transition];reason[transition]=3
    label[a['w']>0]=6;reason[a['w']>0]=5
    direct_road=road&(label==2)
    return label,reason,direct_road

def run(s):
    r=target(s);root=baseline(s)
    a=dict(np.load(r/'land.precolor.npz'));m=np.load(r/'material_views.npz')['evidence'];ev=np.load(r/'evidence.npz')['per']
    label,reason,road=labelling(a,ev,m,np.load(r/'material_views.npz')['rgb'])
    prior=a['cls'];obs=a['src']==1
    assert np.array_equal(prior[a['w']>0],label[a['w']>0])
    assert not np.any(road&~(obs&(label==2)))
    before=obs&(prior==2)
    q=dict(previous_grey=int(before.sum()),of_previous_grey_direct=int((before&road).sum()),direct_road=int(road.sum()),
           unresolved=int((obs&(label==0)).sum()),observed_label_counts=np.bincount(label[obs],minlength=7),
           observed_source=np.bincount(reason[obs],minlength=6),provisional_labels=np.bincount(label[a['src']==4],minlength=7))
    a['cls']=label;a['material_source']=reason;a['road_direct']=road
    cols=np.array([[0,0,0],[220,60,60],[120,120,125],[40,140,60],[110,200,110],[150,120,80],[60,110,200]])
    pic=cols[label];pic[(a['src']==0)&(a['w']==0)]=[243,247,246]
    normal=pic.copy();normal[obs&~road]=[188,205,210];normal[road]=[48,115,211]
    img(r/'class_check.png',np.concatenate([pic,normal],1))
    save(r/'class_changes.json',q);np.savez_compressed(r/'land.npz',**a)
    print(s,q['previous_grey'],q['of_previous_grey_direct'],q['direct_road'],q['unresolved'],q['observed_source'],flush=True)
if __name__=='__main__':
    for s in get_sites():run(s)
