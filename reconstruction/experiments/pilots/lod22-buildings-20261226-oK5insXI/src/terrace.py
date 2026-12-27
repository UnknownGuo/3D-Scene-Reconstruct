"""Separate a supported low edge volume only when a continuous join has failed for clearance.
Never replace an existing output. No labels, site names or object IDs are used for fitting.
"""
from foundation import *
from meshcraft import Shell,solid
from plane_mesh import join_perimeter,subdivide
from localroof import Function,simplify,sample_grid
from hypothesis import underside
from partition_precision import shrink
from join_policy import self_count,tri
from scipy.spatial import cKDTree

def edge(Q,Y):
    z=np.sort(Y[:,2]);g=np.diff(z);k=int(g.argmax())
    need(g[k]>1.85,'no separate height band')
    low=Y[:,2]<(z[k]+z[k+1])/2
    L=Y[low];H=Y[~low]
    need(len(L)>=24 and len(H)>len(L)*3 and np.ptp(np.quantile(L[:,2],[.05,.95]))<.4,'unstable lower level')
    corners=sh.get_coordinates(Q)[:-1];n=len(corners);center=L[:,:2].mean(0)
    supported_low=cKDTree(L[:,:2]);supported_high=cKDTree(H[:,:2])
    lines=[]
    for i in range(n):
        for j in range(i+2,n):
            if i==0 and j==n-1:continue
            a,b=corners[[i,j]];chord=sh.LineString([a,b])
            if not Q.contains(chord) or chord.length<.3:continue
            lower=sh.Polygon(corners[i:j+1]);upper=sh.Polygon(np.vstack([corners[j:],corners[:i+1]]))
            if upper.area<lower.area:lower,upper=upper,lower
            if lower.area>Q.area*.36 or not lower.is_valid or not upper.is_valid:continue
            if not sh.contains_xy(lower,*center):continue
            count=sh.contains_xy(lower,*L[:,:2].T).sum()
            if count<.7*len(L):continue
            if max(supported_low.query(sh.get_coordinates(lower))[0])>1.6:continue
            if max(supported_high.query(sh.get_coordinates(upper))[0])>1.6:continue
            other=sh.contains_xy(lower,*H[:,:2].T).sum()
            lines.append(((int(len(L)-count+other),float(chord.length),int(i),int(j)),lower,upper,count,other))
    need(lines,'no supported boundary')
    (wrong,width,i,j),lower,upper,count,other=min(lines,key=lambda x:x[0])
    info=dict(n_train=len(Y),low=len(L),gap_m=g[k],area_m2=lower.area,low_supported=count,high_inside_low=other,
          min_level=z[0],height=np.median(L[:,2]),upper_height=np.median(H[:,2]),width=width,endpoints=corners[[i,j]],wrong=wrong)
    need(abs(lower.area+upper.area-Q.area)<.00001 and count>=.8*len(L) and count>=3*max(other,1),'low boundary not supported')
    return sh.orient_polygons(lower),sh.orient_polygons(upper),L,H,info
def solve(c,Q,R,Y):
    lo,hi,L,H,notes=edge(Q,Y)
    F=Function(R,H);v,f,tag,n=simplify(hi,R['T'],F)
    z=notes['height'];need(v[:,2].min()>z+.4,'upper faces below step')
    S=Shell();S.put(v[f],tag)
    join_perimeter(S,hi,hi,z)
    subdivide(S,lambda x:np.full(len(x),z),lo,50)
    cap=z-.17
    join_perimeter(S,Q,Q,cap)
    roof=S.make()
    wall,base=underside(Q,cap,c['base'],merge_nearby=.0001)
    volume=solid(wall,roof)
    dist=cKDTree(L[:,:2]).query(sample_grid(lo,R['T'],.2))[0]
    lowerxy=sh.get_coordinates(lo)[:-1]
    knots=cKDTree(L[:,:2]).query(lowerxy)[0]
    hi_outer=cKDTree(H[:,:2]).query(v[:,:2])[0]
    notes.update(low_polygon=sh.to_geojson(lo),high_polygon=sh.to_geojson(hi),low_max_m=max(dist),upper_max_m=n['max_distance'],
         max_knot_m=max(max(knots),max(hi_outer)),upper_distant=n['distant'],lower_distant=sum(dist>1.25),
         upper_faces=len(f),candidate_unit=volume,foundation=base)
    need(self_count(np.vstack([tri(wall),tri(roof)]))==0,'terrace self contact')
    notes['max_distance']=max(notes['max_knot_m'],notes['upper_max_m'],notes['low_max_m'])
    need(notes['max_distance']<=1.6,'insufficient split support')
    xy=sample_grid(lo,R['T'],.2)
    loose=np.vstack([n['unsupported_grid'],xy[dist>1.25],lowerxy[knots>1.25],v[hi_outer>1.25,:2]])
    notes.update(unsupported_grid=loose.astype('f'),distant=len(loose),triangles=len(roof[1]),unknown_limit_m=1.25)
    class Profile:
        # Raster proxy for the unmodified upstream screen. The actual mesh
        # includes a vertical step. Its scores are kept separate from this proxy.
        r=R
        def __call__(self,xy):
            return np.where(sh.contains_xy(lo,*xy[:,:2].T),z,F(xy))
    return roof,{'.wall':wall[:2]},dict(display=volume),notes,Profile()
def outline(c,inv):
    P=sh.from_geojson(c['roof']);W=sh.from_geojson(c['wall'])
    mates={n:sh.from_geojson(r['roof'])for n,r in inv.items()if n!=c['target'] and r.get('roof')and sh.from_geojson(r['roof']).distance(P)<.001}
    need(W.equals(P),'existing eave inset')
    if mates:
        avoid=sh.union_all(list(mates.values()))
        need(P.intersection(avoid).area<.0002,'shared partition ownership')
        Q=sh.orient_polygons(shrink(P,avoid,.00012))
        need(Q.intersection(avoid).area<1.e-9,'residual overlap')
    else:Q=sh.orient_polygons(P)
    diff=P.hausdorff_distance(Q);area=P.symmetric_difference(Q).area
    need(max(diff,P.boundary.hausdorff_distance(Q.boundary))<.0006 and area<.00005*P.area and Q.difference(P).area<.00001,'not a numerical seam')
    return Q,dict(shift_m=diff,mates=list(mates),delta_m2=area,polygon=sh.to_geojson(Q))
