"""Memory-bounded views of the DSM and ground. One vote per image per cell, independent of source resolution."""
from observation import *
from domain import grade
from scene_pipeline.water_regions import initial_water
from scene_pipeline import water_survey
from surface_classes import labelling
from scipy.interpolate import LinearNDInterpolator
from collections import Counter
class Rays:
    """Group by position, reject whole blocks only when all corners miss the same camera plane."""
    def __init__(self,q,surf,use):
        self.size=surf.size
        self.ii=np.flatnonzero(np.isfinite(surf)&use)
        y,x=np.divmod(self.ii,surf.shape[1])
        groups=(y//40)*((surf.shape[1]+39)//40)+x//40
        ix=np.argsort(groups,kind='stable');self.ii=self.ii[ix]
        self.xyz=np.c_[q.o+[.25,.25]+np.stack([x[ix],y[ix]],1)*.5,surf.ravel()[self.ii]]
        start=np.flatnonzero(np.r_[True,np.diff(groups[ix])!=0]);self.n=np.diff(np.r_[start,len(ix)])
        if len(self.xyz):
            lo=np.minimum.reduceat(self.xyz,start,axis=0);hi=np.maximum.reduceat(self.xyz,start,axis=0)
            self.center=(lo+hi)*.5;self.ext=(hi-lo)*.5
    def test(self,f,mincos=.22):
        if not len(self.xyz):return None
        R,t,C,K,w,h=f
        planes=np.array([[1,0,0],[-1,0,w],[0,1,0],[0,-1,h],[0,0,1]])@K
        A=planes@R
        block=((self.center@A.T+planes@t+self.ext@np.abs(A).T)>=-1.e-5).all(1)
        if not block.any():return None
        j=np.flatnonzero(np.repeat(block,self.n));xyz=self.xyz[j];uv,z,ok=project(xyz,f)
        cos=(C[2]-xyz[:,2])/np.maximum(np.linalg.norm(C-xyz,axis=1),1e-8)
        ok&=cos>mincos
        if not ok.any():return None
        x,y=uv[ok].astype('i').T
        return self.ii[j[ok]],x,y,z[ok],cos[ok]
def breakdown(labels,A):
    return (labels[:,None]&(1<<np.arange(7)))>0,A>140
def check_vote_capacity(q):
    check_view_count(len(q.fs))
def fuse(q):
    check_vote_capacity(q)
    # A standalone array calculation has no geometry stage and cannot
    # produce a source binding accepted by the water review.
    if q.work == q.out == q.root:
        d, survey = arrays(q.work/'cloud.npz'), None
    else:
        d, survey = water_survey.read_grid(q)
    p={k:d.pop(k) for k in ['z','good','grade']}
    size=q.size; shape=q.shape
    rays=Rays(q,p['z'],p['good'])
    nums=np.zeros(size,'u2');scores=np.zeros((size,7),'u2');aux=np.zeros((size,7),'f')
    rgb=np.zeros((size,3),'f');vis=np.zeros(size,'u2')
    for j,(n,f) in enumerate(q.fs.items()):
        rr=rays.test(f)
        if rr is None:continue
        ii,x,y,z,c=rr
        D,pic,b,A=q.video(n);h,w=D.shape
        hit=D[y,x];clear=(hit==0)|(abs(hit-z)<=.6)
        agree=(hit>0)&clear
        i,xx,yy=[v[agree] for v in (ii,x,y)]
        aa=A[:,yy*A.shape[1]//h,xx*A.shape[2]//w].T
        sam,ade=breakdown(b[yy,xx],aa)
        scores[i]+=sam
        nums[i]+=1
        aux[i]+=aa;rgb[i]+=pic[yy,xx]
        vis[ii[clear]]+=1
        if j%100==0:log('surface projection',j,len(q.fs))
    ratio=scores.astype('f')/np.maximum(1,nums[:,None])
    ratio[scores<2]=0.
    labels=np.argmax(scores,axis=1)
    win=(scores.max(1)>=2)&((scores==scores.max(1)[:,None]).sum(1)==1)
    norm=scores.astype('f')/np.maximum(1,scores.sum(1)[:,None])
    # A sufficiently repeated unique mask winner can reinforce, never fabricate, a low response.
    conf=np.maximum(ratio,np.where(win[:,None],np.minimum(norm,ratio*1.5),0))
    d['vote']=conf.astype('f').reshape(*shape,7)
    d['aux']=clip8(aux/np.maximum(1,nums[:,None])).reshape(*shape,7)
    measured=clip8(rgb/np.maximum(1,nums[:,None])).reshape(*shape,3);no=d['num']==0
    d['rgb'][no]=measured[no]
    persist(q.out/'grid.npz',**d)
    persist(q.out/'semantic_votes.npz',scores=scores.reshape(*shape,7),support=nums.reshape(shape),visible=vis.reshape(shape))
    save(q.out/'evidence.json',dict(frames=len(q.names),support_cells=(nums>=2).sum(),labelled_cells=int(win.sum()),counts=np.bincount(labels[win]+1,minlength=8),method='per cell visible DSM samples within 0.60m, one per registered frame',binding=sha(q.root/'semantic.json')))
    base=Rays(q,p['grade'],nd.distance_transform_edt(~p['good'])<80)
    votes=np.zeros((size,8),'u2');ground_rgb=np.zeros((size,3),'u1');value=np.zeros(size,'f');px=np.zeros((size,7),'f');gheights=[]
    for j,(n,f) in enumerate(q.fs.items()):
        rr=base.test(f,.43)
        if rr is None:continue
        ii,x,y,z,cos=rr;D,pic,b,A=q.video(n);h,w=D.shape
        v=D[y,x];dz=z-v;front=(v>0)&(dz>1.15)
        votes[ii,0]+=1;votes[ii[front],1]+=1
        i,xx,yy,z0,cd,offset,obs=[k[~front] for k in (ii,x,y,z,cos,dz,v)]
        if len(i)==0:continue
        good=(obs>0)&(np.abs(offset)<1.15)
        votes[i,2]+=1;votes[i[good],3]+=1
        B=A[:,yy*A.shape[1]//h,xx*A.shape[2]//w].T
        px[i]+=B;m=b[yy,xx];wet=(B[:,5]>=140)|((m&32)>0)
        clash=(B[:,0]>175)|(B[:,6]>170)|(B[:,2]>210)|((m&65)>0)
        votes[i,4:]+=np.stack([wet&~clash,clash,(m&32)>0,B[:,5]>=140],1).astype('u2')
        weight=cd+.4*good;sel=weight>value[i];value[i[sel]]=weight[sel];ground_rgb[i[sel]]=pic[yy[sel],xx[sel]]
        ground=p['grade'].ravel()[i];u=i[good];height=ground[good]+offset[good]*(f[2][2]-ground[good])/z0[good]
        order=np.argsort(u);gheights.append((u[order].astype('i'),height[order].astype('f')))
        if j%125==0:log('ground projection',j)
    require(any(len(indices) for indices, _ in gheights),'no near-ground rays')
    _,_,zl=pile(q,gheights,[.5],'ground')
    rgb=ground_rgb.reshape(*shape,3);aux0=clip8(px/np.maximum(1,votes[:,2:3])).reshape(*shape,7)
    votes=votes.reshape(*shape,8);vv,occ,seen,N,wet,conflict,sam,ade=votes.transpose(2,0,1)
    dist=nd.distance_transform_edt(~p['good'])*.5
    # Keep the persisted uint16 contract, widening only the majority comparison.
    majority=np.multiply(wet,2,dtype=np.uint32)>=seen
    e=keep(((vv>=2)&(dist<=6))|d['e']|((seen>=2)&(wet>=2)&majority),40)
    e=nd.binary_fill_holes(e)
    p.update(v=votes,rgb=rgb,aux=aux0,zl=zl[0],dist=dist,e=e)
    persist(q.out/'plane.npz',**p)
    domain = dict(views=q.names, extent=q.bounds, total=size, supported=int(e.sum()),
                  height_quantiles=np.percentile(p['grade'], [1,10,50,90,99]),
                  grid=sha(q.out/'grid.npz'), plane=sha(q.out/'plane.npz'))
    if survey is not None:
        q.check_views()
        domain['survey'] = water_survey.vote_source(q.root, survey)
        water_survey.verify(q.root, domain)
    save(q.out/'domain.json', domain)
    img(q.out/'diagnostic.png',np.hstack([d['rgb'],d['aux'][:,:,[0,2,5]],clip8(d['vote'][:,:,[0,2,5]]*255)]))
    return d,p
def water(q,p):
    data, report = initial_water(p)
    require(data['w'].shape == q.shape, 'water grid shape')
    persist(q.out/'water.npz', **data)
    save(q.out/'water.json', report)
    log('water', len(report['bodies']), 'surfaces', report['cells'], 'cells')

def materials(q,a,d):
    check_vote_capacity(q)
    rays=Rays(q,a['h'],a['src']>0)
    counts=np.zeros((q.size,14),'u2');colors=np.zeros((q.size,3),'f');weights=np.zeros(q.size,'f')
    for j,(n,f) in enumerate(q.fs.items()):
        vals=rays.test(f,.4)
        if vals is None:continue
        ii,x,y,z,c=vals
        D,picture,maps,pr=q.video(n);H,W=D.shape;dep=D[y,x];dh=(dep-z)*c
        ok=(dep==0)|(np.abs(dh)<=.53)
        i=ii[ok];xx,yy=x[ok],y[ok]
        close=(dep[ok]>0)&(abs(dh[ok])<=.32)
        seg=maps[yy,xx];aux=pr[:,yy*pr.shape[1]//H,xx*pr.shape[2]//W].T
        image=picture[yy,xx].astype(float);R,G,B=image.T;bright=(G+R+B)/3
        hard=(seg&2)>0;plant=(seg&8)>0;soil=(seg&16)>0
        wet=((seg&32)>0)|(aux[:,5]>=140)
        foreground=((seg&69)>0)&~(hard|plant|soil)
        clear=~(wet|foreground)
        gray=(np.ptp(image,axis=1)<np.maximum(12.,.188*bright))&(bright>20)&(bright<237)
        green=(G>R*.994)&(G>B*1.10)&(G-B>5)&(G>14)
        brown=(R>B*1.2)&(R>G*1.065)&(R-G>6)
        h=clear&~plant&~soil&(hard|(aux[:,1]>140))
        v=clear&~hard&~soil&(plant|(aux[:,3]>140))
        b=clear&~hard&~plant&(soil|(aux[:,4]>140))
        require(not ((h&v)|(h&b)|(v&b)).any(),'ambiguous material')
        counts[i]+=np.stack([h,v,b,close&h,close&v,close&b,clear,clear&close,gray&clear,green&clear,brown&clear,wet,foreground,np.ones(len(i),bool)],1).astype('u2')
        strength=clear*c[ok]*(.4+.6*close)
        colors[i]+=strength[:,None]*image;weights[i]+=strength
    rgb=clip8(colors/np.maximum(.01,weights[:,None])).reshape(*q.shape,3);counts=counts.reshape(*q.shape,14)
    per=arrays(q.out/'semantic_votes.npz')['scores'].astype(np.int32)
    per[per<2]=0
    label,reason,direct=labelling(a,per,counts,rgb)
    persist(q.out/'materials.npz',reason=reason,direct=direct,counts=counts,rgb=rgb)
    a['cls']=label;persist(q.out/'land.npz',**a)
    save(q.out/'materials.json',dict(frequencies=np.bincount(label[a['src']>0],minlength=8),road_direct=int(direct.sum()),unknown_observed=int(((label==0)&(a['src']==1)).sum())))
    log('materials',load(q.out/'materials.json'))
if __name__=='__main__':
    root=path_for(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else 'first')
    with exclusive(root,'votes'):
        q=Scene(root);d,p=fuse(q);water(q,p)
