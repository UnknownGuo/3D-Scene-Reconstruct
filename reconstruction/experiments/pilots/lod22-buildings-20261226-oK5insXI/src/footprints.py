"""Fit a separate, reversible perimeter hypothesis. Do not alter the controlled comparison."""
from perimeter import *
from scipy.ndimage import median_filter
def spans(y,x,width,threshold=.65):
    # Segment the two supported eave traces along the measured roof direction.
    # Optimize the entire 1-D profile. A short projection between two similar eaves
    # can be invisible to a single greedy split despite strong local support.
    guard=max(int(np.ceil(width)),3)
    n=len(y);sy=np.r_[0.,np.cumsum(y)];sy2=np.r_[0.,np.cumsum(y*y)]
    val=np.full(n+1,np.inf);val[0]=0.;prev=np.zeros(n+1,dtype=int)
    for j in range(guard,n+1):
        i=np.arange(j-guard+1)
        loss=sy2[j]-sy2[i]-(sy[j]-sy[i])**2/(j-i)
        candidate=val[i]+loss+threshold**2*guard*.68
        a=int(candidate.argmin());prev[j]=a;val[j]=candidate[a]
    seg=[];j=n
    while j:
        i=int(prev[j]);seg.insert(0,(i,j,float(np.median(y[i:j]))));j=i
    out=[]
    for i,j,z in seg:
        if out and abs(z-out[-1][2])<threshold*.7:
            a=out.pop()[0];out.append((a,j,np.median(y[a:j])))
        else:out.append((i,j,z))
    return out
def component(G,R):
    h,w=G['shape'];d=float(G['d']);valid=G['support'].reshape(h,w).astype('uint8')
    # A continuous deck at a shared building partition may be partially clipped by the neighbour.
    # Fit its outer edges across observed high support first, then cut at the protected partition.
    if R['kind']=='deck':
        u=G['uv'][:,0]
        shared=G['taken']&G['good']&(u>=0)&(u<=R['T']['extent'][0])
        valid |= shared.reshape(h,w).astype('uint8')
    # A compact upward discontinuity within a hipped eave is frequently a roof fixture.
    # Reconstruct the supported envelope across the local foreground occluder only.
    if R['kind']=='hip':
        raw=G['raw'];e=raw[:,2]-structure.predict(R,raw)
        high=raw[(e>.26)&(e<1.36)]
        if len(high)>3:
            dist=cKDTree(high[:,:2]).query(G['xyz'][:,:2],k=2)[0][:,1]
            cover=(dist<.185)&(G['front']>=1)&(G['beyond']==0)&~G['taken']
            valid |= cover.reshape(h,w).astype('uint8')
    def smooth(q,r,operation):
        n=round(r/d)*2+1
        return cv2.morphologyEx(q,operation,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(n,n)))
    limit=float(G['limit'])
    q=smooth(smooth(valid,.26,cv2.MORPH_CLOSE),min(.88,limit*.26),cv2.MORPH_OPEN)
    _,labels,info,_=cv2.connectedComponentsWithStats(q);q=(labels==1+info[1:,4].argmax())
    return q
def measure(G,R):
    T=R['T'];d=float(G['d']);m=component(G,R);h,w=m.shape
    X=G['uv'].reshape(h,w,2);u=X[0,:,0];v=X[:,0,1]
    width=m.sum(0);pos=width>.38*np.quantile(width[width>0],.9)
    start=np.flatnonzero(pos)[0];end=np.flatnonzero(pos)[-1]+1
    med=np.median(width[pos])*d
    u=u[start:end];m=m[:,start:end]
    interp=lambda x:np.interp(u,u[m.any(0)],x[m.any(0)])
    left,right=u.min()-d/2,u.max()+d/2
    def side(y):
        y=median_filter(interp(y),size=int(.18/d)*2+1)
        row=spans(y,u,max(1.4,.092*med)/d,min(.60,max(.48,med*.04)))
        q=[]
        for i,j,z in row:q.extend([(u[i]-d/2,z),(u[j-1]+d/2,z)])
        return q
    lo,hi=side(v[m.argmax(0)]-d/2),side(v[h-1-m[::-1].argmax(0)]+d/2)
    poly=sh.Polygon(back(T,np.array(lo+hi[::-1])))
    need(poly.is_valid and not poly.interiors,'broken evidence outline')
    return poly
def overlap(p,q):return p.intersection(q).area/p.union(q).area
def support_metrics(P,G):
    ins=sh.contains_xy(P,*G['xyz'][:,:2].T)
    yes,weak=G['good']&~G['taken'],G['weak']&~G['taken']
    return dict(area=P.area,vertices=len(P.exterior.coords)-1,
       compatible=int(sum(ins&yes)),n=int(ins.sum()),clear_beyond=int(sum(ins&weak)),
       unconfirmed=int(sum(ins&~(yes|weak))),grid_area_m2=G['d']**2)
def f32(P):
    return sh.orient_polygons(sh.Polygon(sh.get_coordinates(P).astype('f')))
def calc(c,R,G,extra=(),existing=False):
    from scene import data,boxes
    P=sh.from_geojson(c['roof']);T=R['T'];B=G['raw'];d=float(G['d'])
    shape=P if existing else measure(G,R)
    # Keep a half-sample buffer on the side adjacent to another object. No precision claim is made for the gap.
    neighbors=[sh.from_geojson(b['roof'])for k,b in load('buildings.json').items()if k!=c['target']and 'roof'in b]
    neighbors.extend(extra)
    avoid=sh.union_all([p for p in neighbors if p.distance(shape)<1.])
    allowed=shape.difference(avoid.buffer(d*.5,join_style='mitre'))
    Q=max(sh.get_parts(allowed),key=lambda p:p.area)
    need(not Q.interiors,'hole in separately inferred perimeter')
    trim=Q.simplify(max(.006,d*.9))
    Q=f32(trim if trim.distance(avoid)>d*.20 or avoid.is_empty else Q.simplify(.006))
    obs=B[(B[:,2]>c['base']+.7)&(B[:,2]<structure.predict(R,B)-.68)]
    # Resolve wall setbacks from upright scatter around a supported eave run.
    seg=[];xy=sh.get_coordinates(Q)
    for a,b in zip(xy,xy[1:]):
        L=np.linalg.norm(b-a);t=(b-a)/L;n=np.array([-t[1],t[0]])
        uv=obs[:,:2]-a;u=uv@t;v=uv@n
        m=(u>.08)&(u<L-.08)&(v>-.25)&(v<.72)
        w=np.arange(-.25,.76,.045);hist=np.histogram(v[m],bins=w)[0]
        peak=w[hist.argmax()]+.0225;ii=m&(abs(v-peak)<.095);support=np.unique(np.floor(u[ii]/.35)).size
        quant=np.ptp(np.quantile(obs[ii,2],[.10,.90])) if sum(ii)>3 else 0
        ok=sum(ii)>=10 and support>=4 and support*.35>L*.24 and quant>.65
        seg.append(dict(a=a,b=b,n=n,length=L,n_inliers=int(sum(ii)),supported=ok,wall_offset=float(np.median(v[ii])) if ok else None,tall=quant))
    widths=[s['wall_offset']for s in seg if s['supported']]
    # Only carry a common eave inset if at least two observed wall runs establish positive overhang.
    offset=float(np.clip(np.median(widths),.0,.44)) if sum(x>.10 for x in widths)>=2 else 0.
    if offset<.07:offset=0.
    source=data(c['site'])[4];W=source['src'].shape[1]
    direct=np.flatnonzero(source['road_direct'].ravel()&(source['src'].ravel()==1))
    geo=boxes(direct,W) if len(direct) else []
    near=sh.STRtree(geo).query(Q,predicate='intersects') if len(geo) else []
    road=sh.union_all([geo[i] for i in near])
    # Reuse existing wall guard, including measured street recession. Never add cover over a known roadway.
    intrude=sh.from_geojson(c['roof']).difference(sh.from_geojson(c['wall']))
    # Eliminate submillimetre coplanar serialization slivers before constructing
    # a street guard. Keep all original direct road cells independently.
    intrude=intrude.buffer(-.001,join_style='mitre').buffer(.001,join_style='mitre')
    W0=Q.buffer(-offset,join_style='mitre') if offset else Q
    blocked=sh.union_all([road,intrude])
    W1=W0.difference(blocked.buffer(.017,join_style='mitre')) if W0.intersects(blocked) else W0
    W1=max(sh.get_parts(W1),key=lambda p:p.area)
    need(not W1.interiors,'known opening guard')
    if W1.equals(W0) and not offset:W1=Q
    elif not offset:
        # Inset the upper perimeter from uncertain return edges to avoid a nearly coplanar underside.
        W1=W1.intersection(Q.buffer(-.04,join_style='mitre'))
    W1=f32(W1.simplify(.003))
    need(Q.covers(W1) and W1.is_valid and not W1.intersects(blocked),'overhang or road guard mismatch')
    report=dict(roof=sh.to_geojson(Q),wall=sh.to_geojson(W1),iou_to_control=overlap(Q,P),
         active_neighbor_masks=len(extra),start_from_registered_perimeter=bool(existing),
         prior=support_metrics(P,G),proposal=support_metrics(Q,G),lost_m2=P.difference(Q).area,gained_m2=Q.difference(P).area,
         eave_inset=offset,wall_evidence=seg,infer_basis='adjacent calibrated eave traces, upright returns, original setbacks and neighbouring partitions',
         source='inferred',status='candidate',em=False,guarded_direct_cells=len(near),intersection_direct_road=W1.intersection(road).area,
         neighboring_footprint_overlap=Q.intersection(avoid).area,
         unsupported_wall_m=sum(s['length'] for s in seg if not s['supported']))
    return Q,W1,report
if __name__=='__main__':
 c,j,A=runtime();R=load('shape.json');G=dict(np.load('perimeter.npz'));P,W,r=calc(c,R,G)
 save('outline.json',r);print(c['target'],r['prior'],r['proposal'])
 print('P',np.round(local(R['T'],sh.get_coordinates(P)),2).tolist(),'wall',W.area,[(round(q['length'],1),round(q['wall_offset'],2))for q in r['wall_evidence']if q['supported']],'road',r['guarded_direct_cells'])
