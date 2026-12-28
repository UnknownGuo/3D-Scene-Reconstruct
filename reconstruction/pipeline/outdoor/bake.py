"""Project native registered RGB onto a roof and wall atlas. Occluded and unknown pixels are separate."""
from evidence_tools import *
from collections import defaultdict
def charts(body):
    tri=np.asarray(body.tri);normal=normals(tri)
    groups=defaultdict(list)
    # All upward facets of a single roof form one oriented chart. Individual
    # vertical planes get separate strips, even when they face the same direction.
    for i,n in enumerate(normal):
        if n[2]>.08:groups[('roof',)].append(i)
        elif abs(n[2])<=.08:
            plane=round(float(n@tri[i,0]),3)
            groups[('wall',*np.round(n,5),plane)].append(i)
    ret=[]
    for key,index in groups.items():
        faces=np.array(index);N=norm(normal[index].mean(0))
        if key[0]=='wall':
            u=norm(np.array([-N[1],N[0],0.]));v=np.array([0.,0.,-1.])
        else:
            ring=sh.from_geojson(body.details['ring'])
            c,R,h=orient(ring);u=np.r_[R[:,0],0.];v=-np.r_[R[:,1],0.]
        coord=tri[faces]@np.stack([u,v],1)
        coord-=np.min(coord,axis=(0,1))
        span=coord.max((0,1))
        if min(span)<.005:continue
        ret.append(dict(kind=key[0],indices=faces,uv=coord,span=span))
    return ret
def layout(body,ppm=72,limit=3072,gutter=5):
    parts=charts(body)
    require(parts,'no charts')
    partarea=sum(np.prod(p['span']) for p in parts)
    scale=min(ppm,np.sqrt(.62*limit**2/partarea),(limit-2*gutter-2)/max(np.max(p['span']) for p in parts))
    for unused in range(35):
        uv=np.full((len(body.faces),3,2),np.nan,dtype=float)
        x=y=h=width=0;rects=[]
        for item in sorted(parts,key=lambda p:-p['span'][1]):
            w0,h0=np.ceil(item['span']*scale).astype(int)+2*gutter+1
            if x+w0>limit:x=0;y+=h;h=0
            rects.append(dict(roi=[x,y,x+w0,y+h0],kind=item['kind'],triangles=len(item['indices'])))
            uv[item['indices']]=item['uv']*scale+[x+gutter+.5,y+gutter+.5]
            x+=w0;h=max(h,h0);width=max(x,width)
        height=y+h
        if max(width,height)<=limit:break
        scale*=.86
    require(0<width<=limit and 0<height<=limit and scale>=2,'chart capacity')
    return uv,rects,int(width),int(height),scale
def visible_texels(body,uv,w,h):
    idx=np.flatnonzero(np.isfinite(uv).all((1,2)))
    v=np.ones((len(idx),3,3));v[:,:,:2]=uv[idx]
    z,ii,bc=raster(v,w,h,False)
    y,x=np.where(ii>=0);face=idx[ii[y,x]]
    tri=body.tri[face].astype('f')
    xyz=tri[:,0]+np.sum((tri[:,1:]-tri[:,:1])*bc[y,x,:,None],1)
    return y,x,face,xyz
def raw_reader(q,n,cam):
    """Original camera model of a registered picture; no resampling by JPEG thumbnail."""
    require(n in q.allowed and q.allowed[n]['role']=='model','raw image is not training data')
    path=q.root/'photos'/n
    require(sha(path)==q.allowed[n]['sha256'],'source changed')
    rgb=cv2.imread(str(path),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    require(rgb is not None and (rgb.shape[1],rgb.shape[0])==(cam.width,cam.height),'bad raw resolution')
    return cv2.cvtColor(rgb,cv2.COLOR_BGR2RGB)
def raw_uv(uv,K,cam):
    xy=(uv-K[:2,2])/K.diagonal()[:2]
    if cam.model_name=='SIMPLE_RADIAL':
        J=cam.calibration_matrix()
        return xy*(1+cam.params[3]*(xy*xy).sum(1,keepdims=True))*J.diagonal()[:2]+J[:2,2]
    return cam.img_from_cam(np.c_[xy,np.ones(len(xy))])

def texture_cameras(ev,max_count=26):
    """Include partially clipped oblique views for facades, while protecting the comparison pictures."""
    current=[dict(r) for r in ev.model]
    seen=set(ev.views);r=ev.rec
    poly=ev.poly;coords=sh.get_coordinates(poly)
    mid=np.r_[r['center'],(r['top']+r['bottom'])*.5]
    pts=np.concatenate([np.c_[coords,np.full(len(coords),z)] for z in [r['top'],mid[2],r['bottom']]])
    more=[]
    for name,cam in ev.q.fs.items():
        if name in seen:continue
        f=local(cam,ev.q.o);w,h=f[-2:];d=norm(f[2]-mid);proj=camera_xyz(pts,f)
        good=(proj[:,0]>=2)&(proj[:,0]<w-2)&(proj[:,1]>=2)&(proj[:,1]<h-2)&(proj[:,2]>0)
        if good.mean()<.12 or d[2]<-.08:continue
        sc=.5*max(.5,1-d[2])*f[3][0,0]/np.linalg.norm(f[2]-mid)*good.mean()
        more.append(dict(name=name,score=sc,orientation=d,partial=True,roof_in_frame=.85))
    selected,_=select_views(more,2*max_count)
    extra=[r for r in selected if r['name'] not in seen][:max(0,max_count-len(current))]
    return current+extra


def bake(ev,body,path,ppm=72,limit=2304):
    from scene_pipeline.calibration import verify_metric
    q = ev.q
    verify_metric(q.root / "metric", load(q.root / "alignment.json").get("hashes"))
    atlas_uv,rects,W,H,scale=layout(body,ppm,limit)
    y,x,idx,xyz=visible_texels(body,atlas_uv,W,H)
    require(len(idx)>100,'empty texture')
    tri=body.tri;Norm=normals(tri);centers=tri.mean(1)
    best=np.zeros(len(idx),'f');val=np.zeros((len(idx),3),'u1')
    source=np.full(len(idx),-1,'i2');seen=np.zeros(len(idx),'u1')
    metric=pc.Reconstruction(q.root/'metric')
    rawcams={metric.images[i].name:metric.images[i].camera for i in metric.reg_image_ids()}
    records=[]
    for ordinal,item in enumerate(texture_cameras(ev)):
        name=item['name'];f=local(q.fs[name],q.o);R,t,C,K,w,h=f;cam=rawcams[name]
        # Undistortion leaves pose intact. Check using calibration projections from both models.
        require(name in q.allowed and name in q.fs,'training only')
        zbuf,_,_=raster(camera_xyz(tri,f),w,h)
        D,pic,tags,A=q.video(name)
        cosine=(Norm*norm(C-centers)).sum(1)
        useful=np.flatnonzero(cosine[idx]>.12)
        raw=None;valid_count=0
        for start in range(0,len(useful),210000):
            loc=useful[start:start+210000];world=xyz[loc].astype('d')
            pos=camera_xyz(world,f);uv=pos[:,:2];z=pos[:,2]
            ok=(uv[:,0]>1)&(uv[:,0]<w-1)&(uv[:,1]>1)&(uv[:,1]<h-1)&(z>.05)
            if not ok.any():continue
            i=loc[ok];u=uv[ok];z=z[ok];xx,yy=u.astype(int).T
            front=zbuf[yy,xx];D0=D[yy,xx];support=D0>0;delta=z-D0
            proj=raw_uv(u,K,cam)
            good=(proj[:,0]>1)&(proj[:,1]>1)&(proj[:,0]<cam.width-1)&(proj[:,1]<cam.height-1)
            ncos=cosine[idx[i]];roof=Norm[idx[i],2]>.15
            tol=np.clip(.15+z/K[0,0]*1.65/ncos,.16,.68)
            surface=abs(z-front)<=tol
            blocked=support&((delta>np.where(roof,.62,.85))|(delta<np.where(roof,-.9,-1.25)))
            semantic=tags[yy,xx]
            prob=A[:,yy*A.shape[1]//h,xx*A.shape[2]//w].T
            yes=((semantic&1)>0)|(prob[:,0]>112)
            neg=(((semantic&100)>0)|(prob[:,2]>155)|(prob[:,5]>170)|(prob[:,6]>160))&~yes
            elev=world[ok,2]-body.details['base']
            above=elev>max(.35,.06*(ev.rec['top']-ev.rec['bottom']))
            # Reject oblique ground bleed. A wall pixel has to lie inside the observed
            # facade or agree with a measured range, with a stricter rule at the toe.
            walltest=above&(yes|(support&(abs(delta)<.52)))&(ncos>.19)
            base_guard=(elev>1.45)|(yes&(abs(delta)<.46))
            keep=surface&good&~blocked&~neg&np.where(roof,support|yes,walltest&base_guard)
            if not keep.any():continue
            # View-weighted confidence; take one source per texel to avoid ghosted tile seams.
            pix=cam.calibration_matrix()[0,0]/z
            quality=(ncos**1.4)*np.sqrt(pix)*(1.+.15*yes)*np.where(support,1.-.17*np.minimum(1.,abs(delta)),.58)*item['roof_in_frame']
            seen[i[keep]]+=1;valid_count+=keep.sum()
            win=keep&(quality>best[i])
            if not win.any():continue
            if raw is None:raw=raw_reader(q,name,cam)
            ii=i[win];best[ii]=quality[win]
            source[ii]=ordinal
            val[ii]=sample(raw,proj[win])
        records.append(dict(name=name,area=int(valid_count),raw=[cam.width,cam.height],undistorted=[w,h],model=cam.model_name,partial=bool(item.get('partial')),input=q.allowed[name]['sha256']))
        del raw
    direct=source>=0;observed=np.zeros((H,W),'u1');observed[y,x]=direct
    provenance=np.full((H,W),-1,'i2');provenance[y,x]=source
    atlas=np.full((H,W,3),[189,185,173],'u1');atlas[y[direct],x[direct]]=val[direct]
    ones=np.zeros_like(observed);ones[y,x]=1
    for it in rects:
        a,b,c,d=it['roi'];sl=np.s_[b:d,a:c];arr=atlas[sl];valid=observed[sl]>0
        # Use measured pixels for the texture islands and short gutters only. Farther unobserved walls stay neutral.
        if not valid.any():continue
        dist,ids=nd.distance_transform_edt(~valid,return_indices=True)
        wall=it['kind']=='wall';tol=max(2.,min(.16*scale,9.))
        repair=~valid&(dist<=np.where(ones[sl]>0,tol,7.))
        arr[repair]=arr[ids[0][repair],ids[1][repair]]
        observed[sl][repair&(ones[sl]>0)]=2
    for i,row in enumerate(records):row['chosen']=int((source==i).sum())
    isroof=Norm[idx,2]>.08
    def coverage(kind):
        area=float(kind.sum())
        return None if area==0 else dict(total=int(area),direct=float(direct[kind].mean()),multi=float((seen[kind]>=2).mean()),gap_fill=float((observed[y[kind],x[kind]]==2).mean()))
    ret=dict(width=W,height=H,ppm=float(scale),faces=len(tri),area_texels=len(y),direct=direct.mean(),roof=coverage(isroof),walls=coverage(~isroof),views=records,segments=rects,neutral=[189,185,173])
    textured=Body(body.vertices,body.faces,body.name,dict(body.details,texture=dict(width=W,height=H,ppm=scale,direct=direct.mean())),atlas_uv,atlas)
    if path is not None:
        path.mkdir(exist_ok=True,parents=True)
        save(path/'texture.json',ret)
        persist(path/'atlas_source.npz',source=provenance,method=observed)
        writepic(path/'support.png',np.array([[226,224,216],[28,141,143],[233,174,79]],dtype='u1')[observed])
        textured.export(path)
    return textured,ret
if __name__=='__main__':
    root=path_for(*sys.argv[1:3]);q=Scene(root,check=False)
    key=sys.argv[3] if len(sys.argv)>3 else None
    score,r,cams=candidates(q,key)[0];ev=Evidence(q,r,cams)
    scores,opts=analyze(ev);log('options',{k:v['score'] for k,v in scores['options'].items()})
    key1=min(scores['options'],key=lambda k:scores['options'][k]['score'],default=None)
    model=opts[key1] if key1 and scores['options'][key1]['valid'] else ev.initial
    out=root/'previews'/r['id']
    b,stats0=bake(ev,model,out)
    log('check',r['id'],b.name,stats0['roof'],stats0['walls'],ev.compare(ev.initial)['mae'],ev.compare(b)['mae'])
    writepic(out/'comparison.png',ev.pair(ev.initial,b,3))
    writepic(out/'isometric.png',paint(b.tri,look(b.tri),uv=b.color_uv,atlas=b.atlas,ortho=True)[0])
