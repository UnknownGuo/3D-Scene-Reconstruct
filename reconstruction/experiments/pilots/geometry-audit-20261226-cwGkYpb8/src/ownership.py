"""Building identity decisions use affirmative evidence only. The same rules
apply to missing depth, low texture and shadowed samples in all scenes."""
import numpy as np,shapely as sh
from scipy.optimize import linear_sum_assignment
def gate(g):
    if g.get('conflicts'):return 'rollback'
    if g.get('shared_wall',False):
        if g.get('facade_boundary',False) and g.get('separation_wall',False) and g.get('wall_views',0)>=2:
            return 'shared_boundary'
        return 'roof_sections'
    if g.get('intervening_wall',False):return 'retain'
    if g.get('continuous_roof',False):
        if g.get('same_facade_runs',0)>=2 and g.get('uninterrupted_facade_views',0)>=2 and g.get('bridge_supported',False)and not g.get('occluded',True):
            return 'join'
        return 'group_pending'
    if g.get('lower_views',0)<2 or g.get('pass_views',0)<2:return 'unknown'
    if not g.get('two_sides',False):return 'retain'
    if g.get('length_fraction',0)<.76 or g.get('width_m',0)<.55 or g.get('roof_fraction',1)>.05:return 'retain'
    return 'separate'
def pair(ref,hyp,threshold=.5):
    """First maximize the number matched, then total IoU. One-to-one."""
    left,right=sorted(ref),sorted(hyp)
    area=np.zeros((len(left),len(right)))
    if len(left)and len(right):
        a=np.asarray([ref[k]for k in left]);b=np.asarray([hyp[k]for k in right])
        i,j=sh.STRtree(b).query(a,predicate='intersects')
        n=sh.area(sh.intersection(a[i],b[j]));area[i,j]=n/np.maximum(1e-12,sh.area(a[i])+sh.area(b[j])-n)
    score=np.where(area>=threshold,1+min(len(left),len(right))+area,0.)
    i,j=linear_sum_assignment(-score)
    matches=[(left[u],right[v],float(area[u,v])) for u,v in zip(i,j)if area[u,v]>=threshold]
    nr=len(left);nh=len(right);nm=len(matches)
    return dict(reference=nr,predictions=nh,paired=nm,recall=nm/nr if nr else None,precision=nm/nh if nh else None,threshold=threshold,
       pairs=matches,unmatched_reference=sorted(set(left)-{k for k,_,_ in matches}),unmatched_hypotheses=sorted(set(right)-{k for _,k,_ in matches}))
def assign(old,ops):
    """Invertible split/merge relation. Empty original lists indicate additions."""
    relation={k:[k]for k in old};created=set();touched=set()
    for parents,children in ops:
        if not children or not set(parents)<=set(old)or touched.intersection(parents):raise ValueError('conflicting ownership')
        if len(set(children))!=len(children)or created.intersection(children)or (set(children)&set(old))-set(parents):raise ValueError('duplicate new identity')
        for k in parents:relation[k]=list(children)
        touched.update(parents);created.update(children)
    rev={n:[]for n in sorted(created|{n for names in relation.values()for n in names})}
    for k,q in relation.items():
        for name in q:rev[name].append(k)
    return dict(before_to_after=relation,after_to_before=rev)
def disjoint(P,endpoints,width):
    """Remove the independently observed open strip, preserve courtyards and return all pieces."""
    line=sh.LineString(endpoints);strip=line.buffer(width/2,cap_style='square')
    parts=list(sh.get_parts(P.difference(strip)))
    if len(parts)!=2 or any(p.area<8 or not p.is_valid for p in parts):raise ValueError('ambiguous split')
    if P.symmetric_difference(sh.union_all(parts+[P.intersection(strip)])).area>1e-6:raise ValueError('split loss')
    return sorted(parts,key=lambda p:tuple(p.centroid.coords[0]))
def dissolve(left,right,bridge):
    if not left.intersects(bridge) or not right.intersects(bridge):raise ValueError('unsupported bridge')
    q=left.union(right).union(bridge)
    if q.geom_type!='Polygon'or not q.is_valid:raise ValueError('not contiguous')
    for p in [left,right]:
        for ring in p.interiors:
            if sh.Polygon(ring).intersection(q).area>1e-6:raise ValueError('court lost')
    return q
