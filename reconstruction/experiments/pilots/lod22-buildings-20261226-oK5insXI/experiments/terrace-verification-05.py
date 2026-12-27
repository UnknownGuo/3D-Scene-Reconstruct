"""Separate a supported low edge volume only when a continuous join has failed for clearance.
Never replace an existing output. No labels, site names or object IDs are used for fitting.
"""
from foundation import *
from audit import bundles,part,tris,clip_pairs
from meshcraft import Shell,solid,edges
from plane_mesh import join_perimeter,subdivide
from localroof import Function,simplify,sample_grid
from hypothesis import underside
from partition_precision import shrink
from join_policy import Scene,self_count,tri
from scipy.spatial import cKDTree
from registered import Cameras,collapse,render,measures,rays
from proof import parts,merged
from collections import Counter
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
    return roof,wall,notes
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
def verify(c,inv,db,docs,store,cams):
    k=c['target'];d=Path('objects')/k
    Q,edgecheck=outline(c,inv)
    source=load(d/'adjacent.json')
    X=np.load(d/'samples.npz');U=X['U'];F=X['fold']
    a=np.load(d/'oof.npz');need(np.array_equal(fold(U),F)and np.array_equal(a['U'],U)and np.array_equal(a['fold'],F),'different holdout')
    pred=np.full(len(U),np.nan);folds=[];values=[]
    reject=[]
    for i in [0,1,2,-1]:
        Y=U[F!=i];R=load(d/('fit.json'if i<0 else f'fit_fold{i}.json'))
        need(R['kind']=='deck','not a flat main deck')
        rf,wa,n=solve(c,Q,R,Y)
        values.append(n)
        t=np.vstack([tri(wa),tri(rf)])
        own=self_count(t)
        if own:reject.append('self contact')
        if max(n['low_max_m'],n['upper_max_m'],n['max_knot_m'])>1.6:reject.append('too far from supporting level')
        if i<0:break
        test=U[F==i];z=roofs_at(tri(rf),test);pred[F==i]=z;err=stats(z-test[:,2])
        if err['median']>.125 or err['p90']>.3:reject.append('holdout limit')
        folds.append(dict(fold=i,n=len(test),test=err,shape=n,self_pairs=own))
        print('STEP_FOLD',k,i,len(test),round(err['p90'],4),flush=True)
    need(sum(q['n']for q in folds)==len(U)and np.isfinite(pred).all(),'incomplete scoring')
    if not all(np.array_equal(v['endpoints'],n['endpoints'])for v in values):reject.append('unstable step endpoints')
    unit=stats(pred-U[:,2]);prior=stats(a['old']-U[:,2]);first=stats(a['z']-U[:,2])
    if unit['p90']>=first['p90'] or unit['p90']>prior['p90']-.035 or unit['median']>prior['median']:reject.append('no paired gain')
    # Count all interceptions against both the main view and every independent combination already delivered.
    comparisons={}
    for label,layer in [('01',0),('08',7),('10',9)]:
        scene=Scene(db,layer)
        baseline=scene.contacts(k,scene.bodies[k]);hits=scene.contacts(k,t)
        comparisons[label]=dict(frozen=baseline,trial=hits)
        if hits:reject.append('intersects '+label)
    rows=cams.rows(c)
    frames=[];base=load(d/'display_check.json')
    for i,row in enumerate(rows):
        cam,_=cams.read(row)
        y,x,z,inner=rays(c,cam)
        ref=base['frames'][i]
        need(ref['name']==row['raw'] and ref['role']==row['role'] and len(z)==ref['n'],'registration drift')
        dep,idx=render(cam,*merged([('wall',*wa[:2]),('roof',*rf[:2])]))
        score=measures(abs(dep[y,x]-z))
        frames.append(dict(role=row['role'],name=row['raw'],n=len(z),scores=dict(step=score,actual=ref['scores']['actual'],frozen=ref['scores']['frozen'])))
    scores=collapse(frames)
    for mode,v in scores.items():
        if not v or not v['step']['n']:reject.append('missing camera comparisons');continue
        for tag in ['actual','frozen']:
            need(v[tag]==base['summary'][mode][tag],'nonidentical baseline')
            for h in (30,50,80):
                f='within'+str(h)
                if v['step'][f]<v[tag][f] or (h==30 and v['step'][f]==v[tag][f]):
                    reject.append('camera '+mode+' vs '+tag+' '+str(h))
    cnt=int(X['N'])
    store.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(store/'oof.npz',U=U,fold=F,step=pred,coarse=a['old'],first=a['z'])
    np.savez_compressed(store/'geometry.npz',wall_v=wa[0],wall_f=wa[1],wall_tag=wa[2],roof_v=rf[0],roof_f=rf[1],roof_tag=rf[2])
    record=dict(site=c['site'],id=k,reason=source['guard'],method='separate locally connected height bands across a shared eave chord',scope='Additional development-only diagnostic. This does not change the 01 through 10 records or the electromagnetic geometry.',
                basis='Only local samples on each side of an empty vertical interval. Select two existing perimeter nodes using training points from each fold. Every lower cell remains in the holdout.',
                origin_sha=digest(d/'adjacent.json'),source='inferred',em=False,promoted=False,independent_acceptance=False,
                fits=folds,outline=edgecheck,upper=cnt,lower=len(U)-cnt,lower_score=stats(pred[cnt:]-U[cnt:,2]) if cnt<len(U)else None,
                previous=prior,first=first,proposed=unit,full=n,contacts=comparisons,self_pairs=own,cameras=scores,frames=frames,
                geometry_sha=digest(store/'geometry.npz'),scores_sha=digest(store/'oof.npz'),rejected=sorted(set(reject)),candidate_eligible=not reject)
    save(store/'trial.json',record)
    print('STEP_CHECK',k,unit['p90'],comparisons,record['rejected'],flush=True)
    print('DEPTH_CHECK',[(m,[[round(t['pct'+str(h)],3) for h in [30,50,80]] for t in v.values()])for m,v in scores.items()],flush=True)
    return record
def main():
    root=ROOT/'checks'/'terrace';root.mkdir(exist_ok=True,parents=True)
    report={}
    for site in load(ROOT/'result.json')['scenes']:
        path=ROOT/'batch'/site;os.chdir(path)
        cases=load('adaptive.json')
        failures=[k for k,v in cases.items() if v.get('guard')=='insufficient local clearance']
        if not failures:continue
        inv=load('inventory.json');base=load('review_view.json')
        need(digest('review.blend')==base['sha256'],'unverified copy')
        db=bundles(ROOT/'checks'/'review'/site)
        cams=Cameras()
        for k in failures:
            need(not load('join.json')[k]['alt']and not load('join.json')[k]['main'],'not a retained diagnostic')
            st=root/site/k
            case=verify(inv[k],inv,db,None,st,cams)
            report[site+'/'+k]=dict(receipt=digest(st/'trial.json'),eligible=case['candidate_eligible'])
        used=load('consumed.json')
        need(all(used[k]['depth']==v['depth']and 'image'not in v for k,v in cams.receipts.items()),'new camera used')
    save(root/'cases.json',report)
if __name__=='__main__':main()
