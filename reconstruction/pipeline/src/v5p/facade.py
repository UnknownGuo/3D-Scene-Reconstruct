"""Constrained storey-strip facade refinement. Alternating physical height bands for diagnosis."""
from basis import *
from objects import raster,multis
from roof import frame_at
import cv2
def simplify(y,w):
    # Penalized least squares with a physical minimum bay width. Missing cells keep their prior.
    n=len(y);F=np.full(n+1,np.inf);F[0]=0.;pred={};levels={}
    a,b,c=[np.r_[0,np.cumsum(t)] for t in [w,w*y,w*y*y]]
    for t in range(2,n+1):
        k=np.arange(t-1);m=a[t]-a[k];m1=b[t]-b[k];m2=c[t]-c[k]
        err=m2-m1*m1/m
        costs=F[k]+err+1.02
        j=np.argmin(costs)
        F[t]=costs[j];pred[t]=j;levels[t]=m1[j]/m[j]
    t=n;result=y.copy()
    while t>0:
        j=pred[t];result[j:t]=levels[t];t=j
    return result

def localpoly(poly,mid,B):
    return sh.Polygon((np.array(poly.exterior.coords)-mid)@B)
def estimate(poly,xyz,hbase,top,exposed):
    B=frame_at(poly);mid=np.array(poly.centroid.coords[0])
    local=localpoly(poly,mid,B)
    L,U,R,V=local.bounds
    lim=xyz[(xyz[:,2]>hbase+(top-hbase)*.17)&(xyz[:,2]<top-3)]
    x=(lim[:,:2]-mid)@B
    near=(x[:,0]>L-5.)&(x[:,0]<R+5.)&(x[:,1]>U-4.)&(x[:,1]<V+4.)
    z=lim[near,2];x=x[near]
    levels=np.floor((z-hbase)/3.6).astype(int)
    cal=levels%3!=1
    if cal.sum()<850:return
    # Determine both longitudinal ends from repeated, vertically separated facade samples.
    i=(np.floor(x[:,0][cal]*2)).astype(int);lev=levels[cal]
    times={k:len(np.unique(lev[i==k])) for k in np.unique(i)}
    reach=np.array([k for k,n in times.items() if n>=4])*.5
    if len(reach)<6:return
    l=min(L,max(L-4.,reach.min()));r=max(R,min(R+4.,reach.max()+.5))
    edges=np.linspace(l,r,round((r-l)*2)+1);proposals=[]
    for sgn in [-1.,1.]:
        ys=[];weights=[]
        for i0,i1 in zip(edges,edges[1:]):
            x0=np.clip(.5*(i0+i1),L+.35,R-.35)
            cut=local.intersection(sh.LineString([(x0,U-1),(x0,V+1)]))
            if cut.is_empty:return
            prior=sgn*cut.bounds[3 if sgn>0 else 1]
            # Restrict to the exterior side, reject isolated oblique outliers.
            use=cal&(x[:,0]>=i0-.19)&(x[:,0]<i1+.19)&(sgn*x[:,1]>.8)
            y=x[use,1]*sgn;z0=levels[use];meas=None
            if len(y)>=9:
                vals=np.array([np.percentile(y[z0==j],80) for j in np.unique(z0) if (z0==j).sum()>=2])
                if len(vals)>=3:
                    q=np.percentile(vals,65)
                    if np.count_nonzero(abs(vals-q)<.5)>=3 and abs(prior-q)<5.5:meas=q
            if meas is None:
                ys.append(prior);weights.append(.92)
            else:
                ys.append(meas+.045);weights.append(1.8)
        y0=np.array(ys);t=np.array(weights)
        # Edge-preserving median rejects a single narrow facade crossing.
        q=ndi.median_filter(y0,3,mode='nearest')
        proposals.append(sgn*simplify(q,t))
    bottom,upper=proposals
    # Discard unsupported extreme slices at each end, never invent a new wing.
    valid=np.flatnonzero(upper-bottom>=2.4)
    if len(valid)==0:return
    i0,i1=valid[0],valid[-1]+1
    edges=edges[i0:i1+1];bottom=bottom[i0:i1];upper=upper[i0:i1]
    if np.min(upper-bottom)<2.4:return
    # End stops and bays cannot expand over a previously exposed ground centre.
    floor=(exposed[~sh.contains_xy(poly,*exposed.T)]-mid)@B
    for k,(x0,x1) in enumerate(zip(edges,edges[1:])):
        touch=floor[(floor[:,0]>x0-.075)&(floor[:,0]<x1+.075),1]
        touch=touch[(touch>=bottom[k]-.06)&(touch<=upper[k]+.06)]
        if not len(touch):continue
        for val in touch:
            if abs(val-upper[k])<abs(val-bottom[k]):upper[k]=min(upper[k],val-.115)
            else:bottom[k]=max(bottom[k],val+.115)
    take=np.flatnonzero(upper-bottom>2.6)
    if not len(take):return
    i0,i1=take[0],take[-1]+1
    edges=edges[i0:i1+1];upper=upper[i0:i1];bottom=bottom[i0:i1]
    # Avoid thin 0.5m notches. Carry the setback to neighbouring half-metres only if needed.
    bottom=np.round(bottom,2)
    upper=np.round(upper,2)
    if np.min(upper-bottom)<1.8:return
    blocks=sh.union_all([sh.box(x0,a0,x1,a1) for x0,x1,a0,a1 in zip(edges,edges[1:],bottom,upper)]).simplify(.105)
    if blocks.geom_type!='Polygon':return
    new=sh.Polygon(np.array(blocks.exterior.coords)@B.T+mid)
    def residual(polygon,keep):
        loc=x[keep]
        if not len(loc):return dict(n=0)
        dist=sh.distance(sh.points(loc),polygon.boundary)
        return dict(n=len(dist),p=np.round(np.percentile(dist,[50,75,90,95]),4),mean=float(np.minimum(3.,dist).mean()))
    before=residual(local,cal);after=residual(blocks,cal)
    reason=[]
    if after['mean']>=before['mean']*.91:reason.append('weak error reduction')
    if not .87<new.area/poly.area<1.16:reason.append('unsupported footprint change')
    return new,dict(fit_old=before,fit_new=after,test_old=residual(local,~cal),test_new=residual(blocks,~cal),reason=reason)

def run(s):
    out=target(s);original=load(out/'buildings.raw.json');g,p,a=inputs(s)
    H,W=a['src'].shape;ground=(a['src']==1)&(abs(a['r'])<.75)
    points=cellxy(ground,np.zeros(2))
    def count(poly):return int(sh.contains_xy(poly,*points.T).sum())
    xyz=np.load(work(s)/'legacy_masks/votes.npz')['xyz']-np.r_[properties(rect(s))[0],0.]
    records=[];polys={q['id']:sh.from_geojson(q['polygon']) for q in original}
    im=cv2.resize(g['rgb'],None,fx=2,fy=2)
    for q in original:
        key=q['id'];poly=polys[key]
        if q['top']-q['bottom']<16 or q['clipped'] or poly.area<150 or len(poly.interiors)>0:continue
        result=estimate(poly,xyz,q['bottom'],q['top'],points)
        if not result:continue
        new,stats=result
        if not sh.box(0,0,W/2,H/2).covers(new):stats['reason'].append('boundary')
        if any(v.intersection(new).area>1.e-5 for k,v in polys.items() if k!=key):stats['reason'].append('collision')
        if count(new)>count(poly):stats['reason'].append('visible floor')
        if (raster(new,(H,W))&(a['w']>0)).any():stats['reason'].append('water')
        stats.update(id=key,old_area=poly.area,new_area=new.area,old_ground=count(poly),new_ground=count(new),previous=sh.to_geojson(poly),tested=sh.to_geojson(new))
        records.append(stats)
        print(key,stats['reason'],*[round(stats[k].get('mean',0),3) for k in ['fit_old','fit_new','test_old','test_new']],round(new.area/poly.area,3),count(poly),count(new),flush=True)
        for obj,col in [(poly,(255,63,65)),(new,(40,255,221))]:
            cv2.polylines(im,[np.rint(np.array(obj.exterior.coords)*4).astype('i')],True,col,1)
        if stats['reason']:continue
        extras=[]
        for part,h in q['extras']:
            item=sh.from_geojson(part).intersection(new.buffer(-.09))
            for cap in multis(item):
                if cap.area>2:extras.append([sh.to_geojson(cap),h])
        q.update(polygon=sh.to_geojson(new),center=list(new.centroid.coords[0]),area=new.area,extras=extras,facade_bands='every third 3.6m band withheld from refinement only')
        polys[key]=new
    save(out/'facades.json',records);save(out/'buildings.json',original)
    img(out/'wall_check.png',im)
    np.save(out/'built.npy',raster(sh.union_all(list(polys.values())),(H,W)))
if __name__=='__main__':
    for s in get_sites():run(s)
