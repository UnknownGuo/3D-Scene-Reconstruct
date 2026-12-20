"""Fuse camera evidence at the object level and check the contact on both mesh triangulations."""
from basis import *
from transport import pavement,transform,CHOICES,LIB,footprint,ring
from seat import corners
from align import eval_height
from objects import raster
from cars import delta

def footprint3(q):
    return footprint(np.array(q['center']),np.array(q['R'])*q.get('template_scale',[1.,1.,1.]),q['template'])

def seat(q,c,yaw,scale,a,z,block,polys):
    # Adjust only within a small fraction of the width. Do not fit against the 3–8m diagnostic annulus.
    c=np.asarray(c);scale=np.asarray(scale);proto=q['template']
    tire=np.load(LIB/(proto+'.npz'))['contacts']*scale
    dxy=np.array([[x,y] for x in range(-6,7) for y in range(-6,7) if x*x+y*y<=36])*.04
    theta=np.radians(yaw+np.repeat([0.,2.,-2.,4.,-4.],len(dxy)))
    U=np.c_[np.cos(theta),np.sin(theta)]
    V=np.c_[-np.sin(theta),np.cos(theta)]
    centres=c+np.tile(dxy,(5,1));local=tire[None,:,0,None]*U[:,None]+tire[None,:,1,None]*V[:,None]
    A,B,ok=eval_height(a,z,centres[:,None]+local)
    G=np.concatenate([local,np.ones_like(local[:,:,:1])],2)
    grade=(np.linalg.pinv(G)@((A+B)*.5)[:,:,None])[:,:2,0]
    prior=pavement(a,c)
    if prior is None:prior=np.r_[0.,0.,np.median((A+B)*.5)]
    grade*=np.minimum(1.,.155/np.maximum(np.linalg.norm(grade,axis=1,keepdims=True),.0001))
    R=transform(U,grade);D=tire[None]@R.transpose(0,2,1)
    W=centres[:,None]+D[:,:,:2]
    u,v,valid=eval_height(a,z,W)
    heights=np.stack([u,v])-D[:,:,2]
    mn=heights.min(axis=(0,2));mx=heights.max(axis=(0,2)); Z=(mx+mn)/2
    err=(mx-mn)/2
    norm=np.linalg.norm(grade-prior[:2],axis=1)
    loss=err+.32*norm+.17*abs(prior[2]+(centres-c)@prior[:2]-Z)+.23*np.linalg.norm(centres-c,axis=1)+.36*abs(theta-np.radians(yaw))
    allow=ok&valid&(err<.145)
    for ix in np.argsort(np.where(allow,loss,np.inf)):
        if not allow[ix]:break
        poly=footprint(centres[ix],R[ix]*scale,proto)
        if not block['boundary'].covers(poly):continue
        if block['blocked'].intersects(poly) and block['blocked'].intersection(poly).area>.014:continue
        if any(item.intersects(poly) and poly.intersection(item).area>.018 for item in polys):continue
        if (raster(poly,a['src'].shape)&(a['w']>0)).any():continue
        cells=tuple(np.floor(2*W[ix]).astype(int).T[::-1])
        q.update(center=centres[ix],R=R[ix],bottom=float(Z[ix]),top=float(Z[ix]+CHOICES[proto]['dims'][2]*scale[2]),yaw=float(np.degrees(theta[ix])),
                 template_scale=scale,residual=D[ix,:,2]+Z[ix]-(u[ix]+v[ix])*.5,wheel_source=a['src'][cells],
                 placement={'error_bound':err[ix],'shift':centres[ix]-c,'angle':np.degrees(theta[ix])-yaw})
        return True
    return False

def choose(q,near,small,judge):
    # Distinct views of the same projected contour. Confidence numbers are triage signals only.
    b=judge.get('pos',0);c=judge.get('median',-99.)
    geom=max([near,small],key=lambda item:item.get('n',0))
    if not geom:return {},'no repeated regional shape'
    length,width=geom['measured']
    compact=1.98<length<3.55 and width<2.15
    mult=geom['n']>=2 and geom['angle_span']>3.
    plausible=mult and 1.98<length<7.8 and .86<width<3.25
    if q is None:
        if not plausible or geom['angle_span']<10:return {},'insufficient second look'
        if not (b>=2 and c>-.9 or (c>=4 and length>3.5)):return {},'unresolved extra'
        return geom,'extra'
    if q['status']!='candidate':
        if near.get('n',0)>=2 and (b>=1 or c>2.):return near,'old car'
        if plausible and compact and c>-.25 and q['views']>=3 and q['raised']>=6:return geom,'compact'
        return {},'not corroborated in metric crops'
    if not plausible:
        if b>=2 and c>.9 and q['raised']>=8 and judge['extra']>=1 and q['views']>=1 and geom['shift']<.6:
            return geom,'sparse contour'
        return {},'no robust silhouette pair'
    if geom['angle_span']<7 or geom['shift']>1.45:return {},'unresolved projection'
    if near.get('n',0)>=2 and b>=2 and c>.1:return near,'new contour'
    if compact and ((near.get('n',0)>=3 and q['views']>=3 and q['raised']>=7) or (c>-.1 and geom['n']>=2 and q['raised']>=7)):
        return geom,'compact'
    return {},'weak or contradictory class support'

def run(s):
    root=target(s);a=dict(np.load(root/'land.npz'));z=corners(a)
    before=load(root/'vehicles.pose.json')
    inv={q['id']:q for q in before}
    near=load(root/'near_shapes.json');small=load(root/'small_shapes.json');triage=load(root/'triage.json')
    nams=set(load(root/'domain.json')['views'])
    conf={r['key']:r for r in load(root/'proposal_index.json')}
    current={q['id']:q for q in before if q['status']!='candidate'}
    H,W=a['h'].shape
    block=dict(boundary=sh.box(0,0,W/2,H/2),blocked=sh.union_all([sh.from_geojson(q['polygon']) for q in load(root/'buildings.json') if q['status']!='candidate']))
    log=[];admitted=[];polys=[];defer=[]
    for key,cand in conf.items():
        q=inv.get(key);decision=triage.get(key,{})
        fit,reason=choose(q,near.get(key,{}),small.get(key,{}),decision)
        row=dict(key=key,original=cand['status'],n=fit.get('n',0),rule=reason)
        log.append(row)
        if not fit:
            if q:
                if q['status']!='candidate':q['review'].append(reason)
                q['status']='candidate'
            continue
        # Shape witnesses must be traceable to the approved camera list, not merely image crops.
        confirmed=set(fit['frames'])
        if reason=='sparse contour':confirmed.update(r['name'] for r in decision['frames'])
        assert confirmed<=nams and len(confirmed)>=2
        L,B=fit['measured']
        compact=L<3.55 and B<2.14
        if key in current and (not compact or q['measured'][0]>=4.05):
            c=np.array(q['center']);R=np.array(q['R']);poly=footprint3(q)
            if block['blocked'].intersection(poly).area<.014 and not (raster(poly,(H,W))&(a['w']>0)).any():
                q.update(frames=sorted(set(q['frames'])|confirmed),near_views=len(confirmed),existence_rule=reason)
                admitted.append(key);polys.append(poly);row['outcome']=q['status']
                continue
        defer.append((key,q,fit,reason,compact,confirmed,row))
    nextid=len(before)+1
    for key,q,fit,reason,compact,confirmed,row in defer:
        c=np.array(fit['center']);yaw=fit['yaw'];lng,wid=fit['measured']
        if any(np.linalg.norm(c-np.array(inv[k]['center']))<1.62 for k in admitted):
            row['outcome']='duplicate or adjacent';continue
        if not block['boundary'].covers(sh.Point(c)):
            row['outcome']='outside';continue
        if q is None:
            typ='sedan' if not compact else 'van'
            q=dict(id='V%03d'%nextid,cls='vehicle',template=typ,review=[],measured=fit['measured']+[None],frames=sorted(confirmed),
                status='candidate',score=max(k['det'] for k in fit['src']),views=len(confirmed),origin_hypothesis=key)
        q0=q.copy()
        if compact:q0['template']='van'
        dims=np.array(CHOICES[q0['template']]['dims'])
        if compact:
            # A measured bounding proxy, no assertion of a particular wheel count or vehicle type.
            scale=np.array([np.clip(lng/dims[0],.48,.85),np.clip(wid/dims[1],.58,1.05),.82])
        else:scale=np.r_[np.clip(np.array([lng,wid])/dims[:2],.89,1.03),1.]
        if not seat(q0,c,yaw,scale,a,z,block,polys):
            row['outcome']='footprint, border or contact conflict'
            if key in current:
                q['status']='candidate';q['review'].append(row['outcome'])
            continue
        q0.update(status='review',frames=sorted(set(q['frames'])|confirmed),near_views=len(confirmed),existence_rule=reason,
            review=['compact proxy, dimensions and contacts to verify' if compact else 'template and contacts to verify'],actual_type_unverified=True)
        if not np.isin(q0['wheel_source'],[1,2]).all():q0['review'].append('temporary support')
        if key.startswith('E'):nextid+=1
        inv[q0['id']]=q0;admitted.append(q0['id']);polys.append(footprint3(q0));row['outcome']='review';row['id']=q0['id']
    final=list(inv.values())
    assert set(admitted)=={q['id'] for q in final if q['status']!='candidate'}
    residual=ring(a,final)
    for q in final:
        if q['status']=='candidate':continue
        if not np.isin(q['wheel_source'],[1,2]).all() and 'temporary support' not in q['review']:q['review'].append('temporary support')
        err=residual[q['id']]
        if (err is None or abs(err)>.2) and 'road height unverified' not in q['review']:q['review'].append('road height unverified')
        if q['review']:q['status']='review'
    qstat=dict(old=load(baseline(s)/'vehicle_audit.json'),proposals=len(conf),verified=len(admitted),
            new=[k for k in admitted if k not in current],demoted=sorted(set(current)-set(admitted)),visits=log,rings=residual)
    print(s,len(admitted),qstat['new'],qstat['demoted'],'contact flags',[(k,None if v is None else round(v,2)) for k,v in residual.items() if v is None or abs(v)>.2])
    print('resolved extra',[(r['key'],r['outcome']) for r in log if r['key'][0]=='E' and r.get('outcome')])
    save(root/'vehicles.json',final);save(root/'vehicle_audit.json',qstat)
if __name__=='__main__':
    for s in get_sites():run(s)
