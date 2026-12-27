"""Alternative surface installation for a confirmed service opening across a facade step.
A rigid two-track cassette reaches the host through six individually shaped bearing blocks.
No continuous liner, no induced holes or deformation of any earlier surfaces.
"""
from bay_mount4 import *
from shapely.geometry import box
def between(g,b):
    l,u,r,d=[b[k]for k in ['left','upper','right','lower']]
    xy=box(l,d,r,u)
    host=g.host;mat=host['v'][host['f']]
    # Exact upper limit over the entire projected rectangle. Also include narrow perpendicular returns.
    use=(mat[:,:,0].min(1)<r)&(mat[:,:,0].max(1)>l)&(mat[:,:,1].min(1)<u)&(mat[:,:,1].max(1)>d)
    levels=[];covers=[];pieces=[]
    for tri in mat[use]:
        shape=sh.Polygon(tri[:,:2])
        if shape.area<=1.e-10:
            # For an edge-on triangle the front is bounded by the 3D outline.
            for j in range(3):
                a,c=tri[j-1],tri[j]
                delta=c-a
                if np.linalg.norm(delta[:2])<1e-8:
                    if l<a[0]<r and d<a[1]<u:levels.append(max(a[2],c[2]))
                    continue
                seg=sh.LineString([a[:2],c[:2]]).intersection(xy)
                for p in sh.get_coordinates(seg):
                    alpha=delta[:2]@(p-a[:2])/(delta[:2]@delta[:2])
                    levels.append(a[2]+alpha*delta[2])
            continue
        cut=shape.intersection(xy)
        if cut.area<=1.e-10:continue
        n=np.cross(tri[1]-tri[0],tri[2]-tri[0])
        pts=sh.get_coordinates(cut)
        z=tri[0,2]-((pts-tri[0,:2])@n[:2])/n[2]
        levels.append(max(z))
        if n[2]>0 and min(z)>-.67 and max(z)<.38:
            covers.append(cut);pieces.append(np.c_[pts,z])
    need(covers and sh.union_all(covers).area>.99995*xy.area,'lack of continuous back wall')
    top=float(max(levels))
    need(-.225<top<.22,'projecting wall corner')
    return top
def block(g,center,W,H,front):
    c=np.asarray(center)
    poly=c+np.array([[-W,-H],[W,-H],[W,H],[-W,H]])*.5
    b,error=conform(g,poly,'mounting_block','steel',.016,flat=front+.0012)
    points=vertices(b);bottom=points[:len(points)//2]
    need(np.ptp(bottom[:,2])<.063,'mount split across seam')
    z,idx=g.sample(bottom);gap=float(np.max(abs(z-bottom[:,2])))
    need(gap<.001 and g.n[idx,2].min()>.76,'not supported')
    thick=front-min(z)
    need(.012<thick<.41,'unsupported extension')
    return b,dict(xy=c,depth=thick,seat_gap=gap)
def rails(g,b):
    l,u,r,d=[b[k]for k in ['left','upper','right','lower']]
    w,h=r-l,u-d
    front=between(g,b)+.021
    center=np.r_[.5*(l+r),.5*(d+u),front]
    # Clearance is enforced everywhere on the face. Allow short unfilled pockets behind the cover.
    xy=np.stack(np.meshgrid(np.linspace(l,r,147),np.linspace(d,u,13)),-1)
    z,_=g.sample(xy.reshape(-1,2))
    need(np.isfinite(z).all()and np.min(front-z)>.017 and np.max(front-z)<.54 and np.median(front-z)<.255,'bay depth mismatch')
    need(np.mean(front-z>.38)<.26,'excessive unsupported width')
    blocks=[];seats=[];jambs=[]
    for cross in (-1,1):
        # The guides can sit slightly inboard of the two measured edges. Both stay parallel.
        for width in [.051,.074,.096,.114]:
            x=center[0]+cross*(w*.5-width)
            try:posts=[block(g,[x,d+v*h],.065,.113,front)for v in [.084,.51,.918]]
            except ValueError:continue
            jambs.append(x-center[0])
            for p,s in posts:blocks.append(p);seats.append(s)
            break
    need(len(blocks)==6 and len(jambs)==2,'could not anchor both guides')
    a=Assembly('service_panel',dict(width=w,height=h,front=front,seat_error=max(s['seat_gap']for s in seats),
         max_return=max(s['depth']for s in seats),bounds=b,mounts=seats,
         penetration='surface installation on six bearings, no wall cut',usage='service closure; drive and exact pattern unknown'))
    a.parts.extend(blocks)
    def place(name,mat,x,y,z,sx,sy,sz,prior=True):
        a.box(name,mat,center+np.r_[x,y,z],X,Y,sx,sy,sz,prior)
    for j in jambs:place('guide','steel',j,0,.052,.087,h,.105,False)
    head=min(.18,h*.079)
    place('casing','aluminium',0,(h-head)*.5,.078,w,head,.159)
    W=jambs[1]-jambs[0]-.078
    mid=sum(jambs)/2
    place('leaf','steel',mid,-.5*head,.063,W,h-head+.006,.047,False)
    count=int(np.clip(round((h-head)/.46),3,10))
    for i in range(1,count):
        place('segment_seam','dark',mid,-.5*h+i*(h-head)/count,.088,W,.012,.006)
    place('bottom_seal','dark',mid,-.5*h+.024,.088,W,.040,.012)
    a.evidence.update(rows_prior=count,guide_x=jambs)
    return a
def check_blocks(local,g):
    pts=local['parts'];res=geometry(local,g)
    need(len(pts)>=10 and len([b for b in pts if b['name']=='mounting_block'])==6,'missing bracket')
    for m in pts[:6]:
        need(m['name']=='mounting_block','wrong attachment sequence')
        q=vertices(m);v=q[:len(q)//2];z,_=g.sample(v)
        need(np.all(np.isfinite(z))and np.max(abs(v[:,2]-z))<.001,'mount off support')
    b=local['evidence']['bounds']
    top=between(g,b)
    need(min(vertices(o)[:,2].min()for o in pts[6:])-top>.016,'clearance conflict')
    return res
def install(h,a,d,base,serial,receipt):
    need(admissible(a,d),'service use not established')
    need(a['confidence']>=75 and len(d['frame_ids'])>=3 and d['minimum']>.38,'few visible rails')
    g=local_surface(h,np.asarray(a['origin']),np.asarray(a['axes']))
    b=bounds(a,d,g,base,True);model=rails(g,b)
    model.evidence.update(origin=a['origin'],axes=a['axes'],frame_ids=d['frame_ids'],source='inferred',type_source='inferred',candidate=a['tag'],
       crop_source=a['sha'],camera_manifest=receipt,side=a['side'],proposal=a['proposal'],edges=d['bounds'],minimum_score=d['minimum'],
       fit_baseline=d['baseline'],previous_decline=a['original'],independent_accuracy=False,material_basis='prior')
    obj=dict(id='J%04d'%serial,kind=model.kind,parts=model.parts,contacts=[],candidate='rails_'+a['tag'],active=True,evidence=model.evidence,
        priority=0,choice=dict(selected='brackets'),state='bay_candidate',primary=dict(views=len(d['frame_ids'])),source='inferred')
    check_blocks(obj,g)
    return convert(obj,a)
def inspect(label):
    src,seal=read_release(label);perim=D/'perimeter'/label
    cap=load(perim/'proposals.json')
    need(cap['source']==digest(src/'locked.json'),'wrong cap version')
    dest=D/'bays'/label;reg=load(dest/'index.json');fits=load(dest/'edges.json')
    need(fits['index']==digest(dest/'index.json')and reg['source']==cap['source'],'misbound facade')
    hosts={s:{k:sh.from_geojson(r['roof']) for k,r in load(R/(s+'_hosts.json')).items()}for s in {k.split('/')[0]for k in seal['keys']}}
    tally=Counter();reasons=Counter();by={};classes=Counter()
    saved=load(dest/'proposals.json')
    need(saved['input']==digest(dest/'edges.json') and saved['code']==digest(SOURCE/'src/bay_mount4.py'),'primary return mismatch')
    for k,sub in fits['rows'].items():
        folder=dest/k;record=load(folder/'coverage.json')
        need(record['parent']==seal['keys'][k]['assembly'] and sub['receipt']==reg['rows'][k]==digest(folder/'coverage.json'),'wrong shell')
        m,g,active=read_assembly(src,seal,k)
        ref=load(DATA/k/'source.json')
        need(digest(DATA/k/'source.json')==m['inputs']['source.json']and ref['role']=='modeling'and ref['binding']['modeling_only'],'upstream source')
        add=cap['rows'].get(k,{}).get('objs',[])
        near=[interval_poly(o)for o in active+add]
        masks=[poly for key,poly in hosts[k.split('/')[0]].items()if key!=k]
        first=saved['rows'][k]
        placed=copy.deepcopy(first['objs']);blocked=[]
        original={b['uid']:b['reason']for b in first['excluded']}
        for o in placed:near.append(reject_pairs(o,near,masks))
        for uid,d in sorted(sub['items'].items(),key=lambda q:-q[1].get('score',0)):
            a=record['choices'][uid];need(a['sha']==digest(folder/a['file']),'lost rectification')
            if uid not in original:continue
            if a['kind']not in('shutter','garage'):
                reasons[original[uid]]+=1;blocked.append(dict(uid=uid,reason=original[uid]));continue
            try:
                o=install(g,a,d,ref['base'],len(placed)+1,sub['receipt'])
                p=reject_pairs(o,near,masks)
            except ValueError as e:
                reasons[str(e)]+=1;blocked.append(dict(uid=uid,reason=str(e)))
                if len(d.get('positions',[]))>=2:print('declined',k,uid,a['kind'],str(e),flush=True)
                continue
            near.append(p);placed.append(o)
            print('BRACKETED',k,uid,o['kind'],len(o['parts']),[round(float(o['evidence'][p]),3)for p in ['width','height','max_return']],flush=True)
        classes.update(o['kind']for o in placed)
        by[k]=dict(parent=record['parent'],objs=placed,excluded=blocked)
        tally.update(buildings=int(bool(placed)),net=int(bool(placed)and not active and not add),groups=len(placed),parts=sum(len(v['parts'])for v in placed))
    need(sum(reasons.values())+tally['groups']==reg['counts']['candidates'],'facade accounting')
    write(dest/'seated.json',dict(previous=digest(dest/'proposals.json'),source=cap['source'],code=digest(Path(__file__)),coping=digest(perim/'proposals.json'),
        input=digest(dest/'edges.json'),rows=by,counts=tally,classes=classes,declined=reasons))
    print('MOUNTED',tally,classes,reasons)
if __name__=='__main__':inspect(sys.argv[1])
