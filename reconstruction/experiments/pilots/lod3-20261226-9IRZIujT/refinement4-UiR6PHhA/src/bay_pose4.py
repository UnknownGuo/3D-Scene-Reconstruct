"""Re-estimate the orientation of wide openings with primary multi-view depth.
The lens model stays fixed. Never bend a shutter to match the wall or fill a bay without an observed outline.
"""
from brackets4 import *
from bay_grid4 import sample,chart
from bay_fit4 import fit_set
from scipy.optimize import least_squares
def orientation(a,d,p,cam):
    O=np.asarray(a['origin']);M=np.asarray(a['axes'])
    pts=chart(a)
    x,y,b,t=d.get('bounds',[40,40,200,200]);w=b-x;h=t-y
    box=(slice(int(y+.17*h),int(y+.82*h),4),slice(int(x+.126*w),int(x+.87*w),3))
    q=pts[box].reshape(-1,3)
    by=[];hints=[]
    for j,m in enumerate(a['views']):
        name=m['name'];C=cam.cams[name]
        need(views.get_role(name)=='primary'and cam.j['frames'][m['i']]['role']=='modeling'and cam.index[name]==m['i'],'unexpected camera')
        uv,dz=views.project(C,q)
        delta=p['dz'][j][box].ravel()
        xyz=q+(q-C['C'])*(delta/dz)[:,None];xyz=(xyz-O)@M
        mask=np.isfinite(xyz).all(1)&(np.abs(xyz[:,2])<.82)
        xx=xyz[mask]
        if len(xx)<.39*len(q):continue
        X,Z0=xx[:,0],xx[:,2]
        def residual(b):return Z0-b[0]-X*b[1]
        val=least_squares(residual,[np.median(Z0),0.],loss='cauchy',f_scale=.063,max_nfev=18)
        e=residual(val.x);good=abs(e)<.135
        if good.mean()<.52 or np.ptp(X[good])<a['W']*.29:continue
        by.append(val.x);hints.append(m['i'])
    if len(by)<2:return None
    orient=np.median(by,0);error=np.array(by)-orient
    match=(abs(error[:,0])<.19)&(abs(error[:,1])<.083)
    if match.sum()<2:return None
    dist,slope=np.median(np.array(by)[match],axis=0)
    if abs(slope)>.29 or abs(dist)>.57:return None
    return dict(offset=float(dist),slope=float(slope),votes=np.array(hints)[match].tolist(),parameters=np.asarray(by).round(5).tolist())
def new_plane(a,b0,offset,dx,W,tag):
    V=np.asarray(a['axes']);u=unit(V[:,0]+b0*V[:,2]);n=np.cross(u,Z)
    trial=copy.deepcopy(a)
    trial['axes']=np.stack([u,Z,n]).T
    trial['origin']=np.asarray(a['origin'])+V[:,2]*offset+dx*u
    trial['W']=float(W);trial['fit']=tag
    return trial
def project(cam,frame,approved):
    xyz=chart(frame)
    obs=[sample(cam,t['name'],xyz,approved)for t in frame['views']]
    rgb,ok,dz=map(np.stack,zip(*obs))
    return dict(rgb=rgb,valid=ok,dz=dz)
def structure(h,a,d,ref,serial,receipt,near,masks):
    try:
        obj=assembly(h,a,d,ref,serial,receipt)
        polygon=reject_pairs(obj,near,masks)
    except ValueError:
        obj=install(h,a,d,ref,serial,receipt)
        polygon=reject_pairs(obj,near,masks)
    return obj,polygon
def profile_adjustments(a,d,actual,h):
    # One model per registered hint. Agreeing camera planes and the dominant visible
    # support line are independent proposals. An interior repeated opening can borrow
    # only the observed width of its immediate aperture group.
    variants=[]
    x0,x1=(np.asarray(d.get('bounds',[40,40,200,200]))[[0,2]]-120.)*a['W']/160.
    W=x1-x0;dx=(x0+x1)/2
    if 'bounds'in d:
        variants.append((0.,0.,dx,W,'center_image'))
        g=local_surface(h,np.asarray(a['origin']),np.asarray(a['axes']))
        x=np.linspace(x0,x1,133)
        z,idx=g.sample(np.c_[x,np.zeros(len(x))]);good=np.isfinite(z)&(np.abs(z)<.82)&(g.n[idx,2]>.68)
        if good.mean()>.72:
            sx=x[good];sz=z[good]
            B=np.arange(-22,23)*.01
            dist=sz[None]-B[:,None]*sx
            lo,hi=np.percentile(dist,[3,97],axis=1)
            i=int(np.argmin((hi-lo)+.13*np.abs(B)))
            if hi[i]-lo[i]<.61 and abs(hi[i])<.32:
                variants.append((B[i],hi[i]+.024,dx,W,'support_envelope'))
    if actual:
        variants.append((actual['slope'],actual['offset'],dx,W,'depth_fit'))
    return variants
def siblings(a,d,items,allfits):
    q=a['proposal']
    if q['cols']<3 or q['rows']!=1:return []
    group=[(v,allfits[k])for k,v in items.items()if v['proposal']==q and k!=a['tag']and len(allfits[k].get('positions',[]))>=3]
    if len(group)<2:return []
    pos=[];sizes=[]
    for v,e in group:
        L,Y,R,T=e['bounds']
        point=np.array(v['origin'])+np.array(v['axes'])[:,0]*((L+R-240)/320*v['W'])
        pos.append(point);sizes.append(v['W']*(R-L)/160)
    left,right=np.sort((np.array(pos)-a['origin'])@np.asarray(a['axes'])[:,0])[[0,-1]]
    if not left<0<right or max(sizes)>min(sizes)*1.2:return []
    axis=unit(np.asarray(group[0][0]['axes'])[:,0]+np.asarray(group[-1][0]['axes'])[:,0])
    U=np.array(a['axes']);slope=float((axis@U[:,2])/(axis@U[:,0]))
    mid=np.mean(pos,0);dist=float((mid-a['origin'])@U[:,2])
    if abs(slope)>.4 or abs(dist)>.78:return []
    return [(slope,dist,(left+right)/2,np.mean(sizes),'between_matched_neighbors')]
def retry(label):
    src,seal=read_release(label)
    root=D/'bays'/label;seat=load(root/'seated.json');ledge=load(D/'perimeter'/label/'proposals.json')
    fits=load(root/'edges.json')
    need(seat['source']==digest(src/'locked.json') and seat['input']==digest(root/'edges.json') and
        seat['coping']==digest(D/'perimeter'/label/'proposals.json'),'unverified parents')
    recorded={};stats=Counter();result=copy.deepcopy(seat)
    for site in sorted({k.split('/')[0]for k in seal['keys']}):
        cam=None;entries=load(R/(site+'_hosts.json'))
        for k,group in seat['rows'].items():
            if not k.startswith(site+'/'):continue
            f=root/k;rec=load(f/'coverage.json')
            sub=fits['rows'][k];need(digest(f/'coverage.json')==sub['receipt'],'capture changed')
            todo=[b['uid']for b in group['excluded']if rec['choices'][b['uid']]['kind']in('garage','shutter')and rec['choices'][b['uid']]['confidence']>=75]
            if not todo:continue
            if cam is None:cam=host(site)
            m,h,current=read_assembly(src,seal,k)
            base=load(DATA/k/'source.json')['base']
            approved=load(DATA/k/'side_sources.json')
            need(m['inputs']['side_sources.json']==digest(DATA/k/'side_sources.json'),'source change')
            add=ledge['rows'].get(k,{}).get('objs',[])
            placed=result['rows'][k]['objs']
            near=[interval_poly(o)for o in current+add+placed]
            masks=[sh.from_geojson(r['roof'])for key,r in entries.items()if key!=k]
            per={}
            for uid in todo:
                a=rec['choices'][uid];d=sub['items'][uid]
                need(a['sha']==digest(f/a['file']),'invalid patch')
                with np.load(f/a['file'])as p:obs=dict(p)
                actual=orientation(a,d,obs,cam)
                trials=profile_adjustments(a,d,actual,h)+siblings(a,d,rec['choices'],sub['items'])
                keep=[];reasons=[]
                for angle,offset,dx,width,mode in trials:
                    cf=new_plane(a,angle,offset,dx,width,mode)
                    pixels=project(cam,cf,approved);e=fit_set(cf,pixels)
                    try:
                        need('bounds'in e and len(e['frame_ids'])>=3 and e['minimum']>.40,'unstable frame')
                        need(e['extent'][0]>1.87 and .65*width<e['extent'][0]<1.15*width,'unstable width')
                        need(abs((e['bounds'][2]+e['bounds'][0]-240)/320)<.128,'shifted bay')
                        obj,p=structure(h,cf,e,base,len(placed)+1,sub['receipt'],near,masks)
                        need(obj['kind']=='service_panel','unexpected category')
                        movement=abs(angle)*.5*width+abs(offset)+abs(dx)*.14
                        score=e['score']-.75*movement-.56*obj['evidence']['max_return']
                        keep.append((score,obj,p,e,pixels,cf))
                        event='feasible'
                    except ValueError as ex:event=str(ex)
                    reasons.append(dict(mode=mode,result=event,observations=len(e.get('frame_ids',[]))))
                info=dict(mvs=actual,proposals=reasons)
                if keep:
                    _,o,poly,edges0,pixels,cf=max(keep,key=lambda v:v[0])
                    path=f/('resolved_'+uid+'.npz');tmp=path.with_suffix('.part')
                    with tmp.open('wb')as target:np.savez_compressed(target,**pixels)
                    tmp.replace(path)
                    cf.update(sha=digest(path),file=path.name)
                    o['evidence'].update(crop_source=cf['sha'],correction=cf['fit'],previous_crop=a['sha'])
                    near.append(poly);placed.append(o)
                    result['rows'][k]['excluded']=[b for b in result['rows'][k]['excluded']if b['uid']!=uid]
                    info.update(chosen=cf,selection=edges0)
                    stats['success']+=1
                stats.update(retried=1,models=len(trials));per[uid]=info
                print(k,uid,'primary',str((actual['offset'],actual['slope'])if actual else None)[:38],[(c['mode'],c['result'])for c in reasons],flush=True)
            recorded[k]=per
        registered.Cameras.image.cache_clear();registered.Cameras.depth.cache_clear()
    failures=Counter();cnt=Counter();classes=Counter()
    for k,r in result['rows'].items():
        gates=r['objs'];classes.update(o['kind']for o in gates)
        failures.update(b['reason']for b in r['excluded'])
        net=bool(gates)and not seal['keys'][k]['active']and not ledge['rows'].get(k,{}).get('objs')
        cnt.update(buildings=int(bool(gates)),groups=len(gates),parts=sum(len(o['parts'])for o in gates),net=int(net))
    need(cnt['groups']==seat['counts']['groups']+stats['success'] and cnt['groups']+sum(failures.values())==fits['summary']['candidates'],'census')
    result.update(code=digest(Path(__file__)),alternate=digest(root/'seated.json'),retries=recorded,retry_stats=stats,counts=cnt,classes=classes,declined=failures)
    write(root/'resolved.json',result)
    print('PLANE OPTIONS',stats,cnt,classes)
if __name__=='__main__':retry(sys.argv[1])
