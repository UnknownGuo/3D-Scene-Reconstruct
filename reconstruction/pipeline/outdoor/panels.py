"""Optional facade editing. Multi-view rectangular contrasts create selectable,
coplanar regions. Never invent glass depth, window count or a through-hole."""
from bake import *
from roof_tools import trimesh,triangles

def coordinates(body,rc):
    x,y,X,Y=rc
    center=body.color_uv.mean(1)
    ids=np.flatnonzero((center[:,0]>x)&(center[:,0]<X)&(center[:,1]>y)&(center[:,1]<Y))
    if not len(ids):return None
    uv=body.color_uv[ids].reshape(-1,2)
    tri=body.tri[ids];N=normals(tri).mean(0)
    M=np.c_[uv,np.ones(len(uv))]
    B=np.linalg.lstsq(M,tri.reshape(-1,3),rcond=None)[0]
    if np.abs((M@B).reshape(tri.shape)-tri).max()>1e-4:return None
    poly=sh.union_all(sh.polygons(body.color_uv[ids]))
    if poly.geom_type!='Polygon' or not poly.is_valid:return None
    return dict(ids=ids,B=B,N=N,poly=poly)
def identify(im,measured,px):
    g=cv2.cvtColor(np.ascontiguousarray(im),cv2.COLOR_RGB2GRAY).astype('f')
    ok=measured.astype('f')
    if min(g.shape)<.74*px or ok.mean()<.28:return []
    sigma=max(2.,.54*px)
    def low(v):return cv2.GaussianBlur(v,(0,0),sigma)
    diff=low(g*ok)/np.maximum(low(ok),.06)-g
    proposals=[]
    for cut in [15,26,39,53]:
        use=np.uint8((diff>cut)&(ok>0))
        a=round(.11*px)*2+1;b=max(3,round(.026*px)*2+1)
        do=cv2.morphologyEx(use,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_RECT,(a,a)))
        do=cv2.morphologyEx(do,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_RECT,(b,b)))
        rr=cv2.findContours(do,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
        for contour in rr:
            x,y,w,h=cv2.boundingRect(contour)
            if not (.38<w/px<3.3 and .45<h/px<3.6 and .25<w/h<2.7):continue
            solidity=cv2.contourArea(contour)/(w*h)
            if solidity<.54 or ok[y:y+h,x:x+w].mean()<.89:continue
            i=max(3,round(px*.14))
            if min(x,y,g.shape[1]-x-w,g.shape[0]-y-h)<i:continue
            patch=g[y:y+h,x:x+w]
            surround=[g[y:y+h,x-i:x],g[y:y+h,x+w:x+w+i],g[y-i:y,x:x+w],g[y+h:y+h+i,x:x+w]]
            contrast=np.array([float(np.median(u))-float(np.median(patch)) for u in surround])
            if (contrast>13).sum()<3 or min(contrast)<-5:continue
            strength=float(np.clip(contrast.mean()/48,.35,1.25)*solidity*np.sqrt(w*h)/px)
            proposals.append((strength,sh.box(x,y,x+w,y+h)))
    picks=[]
    for s,p in sorted(proposals,key=lambda t:-t[0]):
        if any(p.intersects(g.buffer(6)) for _,g in picks):continue
        picks.append((s,p))
    return picks[:16]
def supports(ev,record,geom,cam_list,images):
    x,y,X,Y=record.bounds
    w=X-x;h=Y-y
    extra=.20
    xyz=np.array([[a,b,1.] for a,b in [[x-extra*w,y-extra*h],[X+extra*w,y-extra*h],[X+extra*w,Y+extra*h],[x-extra*w,Y+extra*h]]])@geom['B']
    evidence=[]
    for item in cam_list:
        n=item['name'];f=local(ev.q.fs[n],ev.q.o)
        cos=norm(f[2]-xyz.mean(0))@geom['N']
        if cos<.20:continue
        u=camera_xyz(xyz,f);patch=u[:,:2]-.5
        if u[:,2].min()<=0 or min(patch.min(0))<1 or (patch.max(0)>=np.array(f[-2:])-1).any():continue
        if cv2.contourArea(patch.astype('f'))<110:continue
        if n not in images:
            images[n]=(read_input(ev.q,n),ev.q.read_depth(n))
        rgb,D=images[n];ctr=np.mean(u,0);d=D[int(ctr[1]),int(ctr[0])]
        if d>0 and abs(d-ctr[2])>1.45:continue
        mat=cv2.getPerspectiveTransform(patch.astype('f'),np.float32([[0,0],[111,0],[111,111],[0,111]]))
        cropped=cv2.warpPerspective(rgb,mat,(112,112))
        gray=cropped.mean(2);inner=np.median(gray[22:90,22:90])
        strips=[gray[22:90,2:15],gray[22:90,97:110],gray[2:15,22:90],gray[97:110,22:90]]
        evidence_sides=[np.median(t)-inner for t in strips]
        if np.median(evidence_sides)>13 and (np.array(evidence_sides)>8).sum()>=3:
            evidence.append((n,float(np.median(evidence_sides)),cropped))
    return sorted(evidence,key=lambda x:-x[1])
def search(ev,body,meta,method):
    views=texture_cameras(ev)
    result=[];frames={};previews=[]
    for j,block in enumerate(meta['segments']):
        if block['kind']!='wall':continue
        roi=block['roi'];x,y,X,Y=roi
        if min(X-x,Y-y)<meta['ppm']*.6:continue
        geom=coordinates(body,roi)
        if geom is None:continue
        local=body.atlas[y:Y,x:X]
        boxes=identify(local,method[y:Y,x:X]==1,meta['ppm'])
        for score,box0 in boxes:
            rect=sh.affinity.translate(box0,xoff=x,yoff=y)
            if not geom['poly'].contains(rect.buffer(1)):continue
            candid=supports(ev,rect,geom,views,frames)
            if len(candid)<2:continue
            xx,yy,a,b=rect.bounds
            e=dict(chart=j,rect=rect.bounds,contrast=score,w=(a-xx)/meta['ppm'],h=(b-yy)/meta['ppm'],views=[t[0] for t in candid])
            result.append(e)
            previews.append(np.hstack([t[2] for t in candid[:2]]))
    order=np.argsort([-r['contrast'] for r in result])[:8]
    return [result[i] for i in order],[previews[i] for i in order]
def subdivide(body,meta,accepted):
    # Replace a wall with its original boundary, panel boundary loops and matching interiors.
    groups=defaultdict(list)
    for rec in accepted:groups[rec['chart']].append(rec)
    mask=np.ones(len(body.faces),bool)
    t=[];uvs=[];loops=[]
    for j,els in groups.items():
        entry=coordinates(body,meta['segments'][j]['roi'])
        require(entry is not None,'nonplanar panel')
        boxes=[sh.box(*r['rect']) for r in els]
        host=entry['poly'].difference(sh.union_all(boxes))
        require(host.is_valid and host.geom_type=='Polygon','invalid wall topology')
        v,f=triangles([host,*boxes])
        coord=v[f];points=np.c_[v,np.ones(len(v))]@entry['B'];tri=points[f]
        if (normals(tri)@entry['N']).mean()<0:tri=tri[:,::-1];coord=coord[:,::-1]
        t.append(tri);uvs.append(coord);mask[entry['ids']]=False
        for rect in boxes:
            source=sh.get_coordinates(rect)[:4]
            loops.append(np.c_[source,np.ones(len(source))]@entry['B'])
    all_tri=np.concatenate([body.tri[mask],*t]);uv=np.concatenate([body.color_uv[mask],*uvs],0)
    q,idx,back=np.unique(np.round(all_tri.reshape(-1,3),5),axis=0,return_index=True,return_inverse=True)
    v=all_tri.reshape(-1,3)[idx];f=back.reshape(-1,3)
    out=Body(v,f,body.name+'_panels',dict(body.details,panels=accepted,panel_xyz=loops),uv,body.atlas)
    a=out.checks();b=body.checks()
    require(abs(a['volume']-b['volume'])<max(.001,b['volume']*1e-6),'panels changed volume')
    return out
if __name__=='__main__':
    q=Scene(path_for(*sys.argv[1:3]),False)
    _,rec,cams=candidates(q)[0];e=Evidence(q,rec,cams)
    p=q.root/'previews'/sys.argv[3];b=Body.read(p);m=load(p/'texture.json');method=np.load(p/'atlas_source.npz')['method']
    found,pre=search(e,b,m,method)
    log('proposed',[(a['w'],a['h'],len(a['views'])) for a in found])
    if found:
        writepic(p/'panel_crop.png',np.vstack(pre));s=subdivide(b,m,found)
        log('panels',len(s.faces));s.export(p/'subdivision')
