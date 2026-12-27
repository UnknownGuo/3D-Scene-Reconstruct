"""Review internal breaks, narrow gaps and common walls for every original building."""
from topology_base import *
from ownership import gate,disjoint,dissolve
from rhythm import local,back
from roofplanes import normalized
from scipy.spatial import cKDTree
from scipy.ndimage import label
from facade_observations import views_of,wall_grid
import perimeter,registered,views
import time
def gap_candidates(P,c,x,t,ground,src):
    T=normalized(P,axes(P));step=.24
    a,b=np.meshgrid(*[np.arange(step*.5,r,step)for r in T['extent']])
    uv=np.c_[a.ravel(),b.ravel()];q=back(T,uv)
    inside=sh.contains_xy(P.buffer(-.10),*q.T)
    ix=np.floor(q*2).astype(int)
    ok=np.all((ix>=0)&(ix<np.array(src.shape[::-1])),axis=1)
    h=np.full(len(q),np.nan);known=ok.copy()
    idx=ix[ok];h[ok]=ground[idx[:,1],idx[:,0]];known[ok]=(src[idx[:,1],idx[:,0]]==1)&np.isfinite(h[ok])
    low=np.zeros(len(inside),bool);high=low.copy()
    if len(x):
        lh=x[:,2]<c['base']+1.05
        if lh.any():low=cKDTree(x[lh,:2]).query(q)[0]<.36
        hh=x[:,2]>c['base']+1.8
        if hh.any():high=cKDTree(x[hh,:2]).query(q)[0]<.31
    # A missing or inferred terrain cell is never a positive split.
    positive=inside&known&low&~high
    detail=dict(inside=int(inside.sum()),affirmative_low=int(positive.sum()),roof=int((inside&high).sum()),unknown=int((inside&~high&~positive).sum()))
    choices=[]
    for axis in (0,1):
        def sums(z):return z.reshape(a.shape).sum(axis=axis)
        full=sums(inside);support=sums(positive);covered=sums(high&inside)
        valid=(full*step>1.8)&(support>.45*full)&(covered<.18*full)
        runs,n=label(valid)
        for j in range(1,n+1):
            p=np.flatnonzero(runs==j);width=len(p)*step
            if len(p)<2:continue
            first,last=p[0],p[-1];gap=(p.mean()+.5)*step
            if first<6 or last+7>=len(valid):continue
            def adjacent(idx):return bool(covered[idx].sum()>12 and covered[idx].sum()>.55*full[idx].sum())
            sides=adjacent(slice(first-6,first))and adjacent(slice(last+1,last+7))
            stripe=inside&(abs(uv[:,axis]-gap)<=width*.5+1.e-6)
            pts=np.flatnonzero(stripe&positive)
            if not len(pts):continue
            ends=np.array([[0.,-2.],[0.,T['extent'][1-axis]+2.]])
            ends[:,0]=gap;ends=back(T,ends[:,[axis,1-axis]])
            meta=dict(axis=axis,endpoints=ends,width_m=width,n_support=len(pts),n_span=int(stripe.sum()),two_sides=sides,roof_fraction=float(high[stripe].mean()))
            choices.append((meta,np.c_[q[pts],h[pts]]))
    return choices,detail
def assess_split(c,P,candidates,cams):
    results=[]
    if not candidates:return results
    rows=[r for r in cams.rows(c)if r['role']=='primary']
    for info,xyz in candidates:
        q=perimeter.counts(xyz,rows,.3)
        upper=xyz.copy();upper[:,2]+=2.
        v=perimeter.counts(upper,rows,.27)
        good=(q['yes']>=2)&(v['beyond']>=2)&(v['yes']==0)
        info.update(length_fraction=float(good.sum()/info['n_span']),lower_views=int(np.quantile(q['yes'],.25)),
          pass_views=int(np.quantile(v['beyond'],.25)),multi_positive=int(good.sum()))
        decision=gate(info)
        if decision=='separate':
            try:pieces=disjoint(P,info['endpoints'],info['width_m']);info['pieces']=[sh.to_geojson(q)for q in pieces]
            except ValueError as exc:decision='rollback';info['error']=str(exc)
        info['decision']=decision;results.append(info)
    return results
def overlap_segment(P,Q):
    # Derive a reproducible overlap line on the longest facing edge; short
    # corner contacts are not evidence of either a common wall or a merger.
    candidates=[]
    for p,q in [(P,Q),(Q,P)]:
        ring=sh.get_coordinates(sh.orient_polygons(p).exterior)
        lines=sh.linestrings(np.stack([ring[:-1],ring[1:]],axis=1))
        near=sh.intersection(lines,q.buffer(.94))
        take=np.flatnonzero(sh.length(near)>1.4)
        for k in take:
            for seg in sh.get_parts(near[k]):
                if seg.length<1.4:continue
                a,b=sh.get_coordinates(seg)[[0,-1]]
                d=(b-a)/np.linalg.norm(b-a);out=np.r_[d[1],-d[0]]
                grid=a+(b-a)*np.linspace(.04,.96,19)[:,None]
                adjacent=sh.shortest_line(sh.points(grid),q.exterior)
                v=sh.get_coordinates(adjacent).reshape(-1,2,2)
                to=v[:,1]-grid;gap=to@out
                ok=(abs(to@d)<.22)&(gap>-.01)&(gap<.94)
                if ok.sum()<10:continue
                middle=(v[ok,0]+v[ok,1])/2
                candidates.append((seg.length*ok.mean(),middle,out,d,float(np.median(gap[ok]))))
    return max(candidates,key=lambda u:u[0]) if candidates else None
def facade_test(p,q,tangent,outward,plan,ca,cb,cams):
    lo=max(ca['base'],cb['base'])+.65;hi=min(ca['z0'],cb['z0'])-.8
    if hi<lo+.85:return dict(visible=False)
    xyz,n,shape=wall_grid(p,q,lo,min(lo+3.,hi),step=.24)
    if n@outward<0:n=-n
    if len(xyz)<8:return dict(visible=False)
    frames=views_of(ca,cams,xyz,n)
    if len(frames)<2:return dict(visible=False)
    cam_ids=[r['index']for r in frames]
    best=0.;witness=0;count=0;occupied=0
    for offset in [-.15,0,.15,.30,.45]:
        x=xyz.copy();x[:,:2]-=offset*n
        b=perimeter.counts(x,frames,.24);visible=(b['yes']>=2)&(b['yes']>=b['beyond'])
        m=visible.reshape(shape);score=float(m.mean())
        if score<=best:continue
        best=score;witness=int(np.quantile(b['yes'],.20));count=float((m.mean(0)>.55).mean())
        occupied=float((b['beyond']>=2).mean())
    return dict(visible=True,score=best,frames=cam_ids,uninterrupted=bool(best>=.75 and count>=.9 and occupied<.08),votes=witness,trace=count)
def check_join(k,j,inv,poly,cams,base):
    a,b=poly[k],poly[j];distance=a.distance(b)
    info=dict(a=k,b=j,distance=distance,shared_wall=False,common_edge=sh.to_geojson(a.boundary.intersection(b.boundary)))
    l=overlap_segment(a,b)
    if l is None:
        return dict(info,decision='retain',reason='only a short corner')
    score,xy,n,t,gap=l;ca,cb=inv[k],inv[j]
    info.update(length=float(score),crossing=xy,median_gap=gap,shared_wall=bool(distance<.005 and gap<.05))
    if abs(ca['z0']-cb['z0'])>1.6 and distance>.25:return dict(info,decision='retain',reason='unconfirmed bridge between separate heights')
    rows=[q for q in cams.rows(ca)if q['role']=='primary']
    # Compare measured roof heights near both sides of the possible join.
    heights=[]
    for obj,id0 in [(a,k),(b,j)]:
        nearest=sh.get_coordinates(sh.shortest_line(sh.points(xy),obj)).reshape(-1,2,2)[:,1]
        center=np.array(obj.representative_point().coords[0]);v=center-nearest
        points=nearest+.12*v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),.12)
        h=roofs_at(tri(base[id0]['roof']),points)
        heights.append(h)
    heights=np.asarray(heights);valid=np.isfinite(heights).all(0)
    if valid.mean()<.70:return dict(info,decision='group_pending',reason='insufficient roof support')
    links=xy[valid];h=heights[:,valid];delta=abs(h[1]-h[0]);info['step_p90']=float(np.quantile(delta,.9))
    q=perimeter.counts(np.c_[links,h.mean(0)],rows,.27)
    agree=(q['yes']>=2)&(q['yes']>=q['beyond'])
    info.update(continuous_roof=bool(np.quantile(delta,.9)<.24 and agree.mean()>.75),
           bridge_supported=bool(agree.mean()>.80),overhead_support=float(agree.mean()),occluded=bool((q['seen']<2).mean()>.12))
    # Observe the separating face and both *outer* facades. A change in the
    # ridge, eave or grass strip alone never changes an object identity.
    a0,b0=xy[[0,-1]]
    high,low=max(ca['z0'],cb['z0']),min(ca['z0'],cb['z0'])
    traces=[]
    for center,face in [(a0,-t),(b0,t)]:
        u=center-n*1.60;v=center+n*1.60
        traces.append(facade_test(u,v,n,face,(a,b),ca,cb,cams))
    keep=[u for u in traces if u.get('uninterrupted')]
    info.update(outer=traces,same_facade_runs=len(keep),uninterrupted_facade_views=min([p.get('votes',0)for p in keep],default=0))
    if high-low>.9:
        floor=dict(ca,base=low-.45,z0=high+.65)
        w=facade_test(a0,b0,t,n,(a,b),floor,floor,cams)
        info.update(wall=w,wall_views=w.get('votes',0),separation_wall=bool(w.get('uninterrupted')),facade_boundary=bool(w.get('uninterrupted')and not keep))
    decision=gate(info)
    if decision=='join':
        try:
            bridge=sh.LineString(xy).buffer(max(.11,gap/2+.09),cap_style='flat')
            dst=dissolve(a,b,bridge)
            info.update(merged=sh.to_geojson(dst))
        except ValueError as exc:decision='rollback';info['error']=str(exc)
    info['decision']=decision;return info
def run():
    import scene
    site=os.environ['SITE'];validate_checkpoint(site)
    inv=load('inventory.json')
    db=bundles('.');ctrl,base,sc=scene11(site,db)
    p={k:sh.from_geojson(inv[k]['roof'])for k in ctrl}
    out=P2/'analysis/identity'/site;out.mkdir(exist_ok=True,parents=True)
    rec={};joints=[];shared=[]
    if p:
        cams=registered.Cameras();cams.need_rgb=False
        A=scene.data(site)[4];X=scene.fused_cloud(site)[0];tree=cKDTree(X[:,:2]);t=time.monotonic()
        for k,q in p.items():
            mid=np.array(q.centroid.coords[0]);pad=np.linalg.norm(sh.get_coordinates(q)-mid,axis=1).max()+1.
            ix=tree.query_ball_point(mid,pad)
            proposals,summary=gap_candidates(q,inv[k],X[ix],None,A['dtm'],A['src'])
            summary['gaps']=assess_split(inv[k],q,proposals,cams)
            summary['split']=any(t['decision']=='separate' for t in summary['gaps'])
            rec[k]=summary
        print(site,'gaps',sum(len(v['gaps'])for v in rec.values()),sum(r['split']for r in rec.values()),round(time.monotonic()-t,1),flush=True)
        for k,q in p.items():
            for j,u in p.items():
                if j<=k or q.distance(u)>.92:continue
                note=check_join(k,j,inv,p,cams,base)
                joints.append(note)
                if note['shared_wall']:shared.append([k,j])
        save(out/'consumed.json',cams.receipts)
        print(site,'neighbours',len(joints),Counter(row['decision']for row in joints),len(shared),round(time.monotonic()-t,1),flush=True)
    save(out/'checks.json',dict(inside=rec,neighbours=joints,shared_once=shared))
if __name__=='__main__':run()
