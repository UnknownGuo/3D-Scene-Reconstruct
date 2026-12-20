"""Measure facade offsets below a roof edge, then add a connected eave, soffit and wall."""
from roof_tools import *
from view import camera_xyz
def detect_setback(body,pts):
    meta=body.details
    if not all(k in meta for k in ('xy','basis','half')):return None
    c,R,w=map(np.array,[meta['xy'],meta['basis'],meta['half']])
    poly=sh.from_geojson(meta['ring'])
    if len(poly.interiors) or abs(poly.area/np.prod(2*w)-1)>.005:return None
    z0=meta['base'];z1=np.percentile(body.vertices[body.vertices[:,2]>z0+.1,2],8)
    f=(pts[:,2]>z0+.25*(z1-z0))&(pts[:,2]<z1-.17*(z1-z0))
    p=pts[f];q=(p[:,:2]-c)@R
    if len(p)<30:return None
    observed=[];limit=min(.95,min(w)*.32)
    for k,sign in [(0,-1),(0,1),(1,-1),(1,1)]:
        delta=w[k]-sign*q[:,k]
        ok=(delta>-.30)&(delta<limit)&(abs(q[:,1-k])<w[1-k]*.92)
        if ok.sum()<25:continue
        nb=np.arange(-.3,limit+.05,.04)
        hist=np.histogram(delta[ok],nb)[0]
        m=np.argmax(ndi.gaussian_filter1d(hist.astype(float),1.6))
        use=ok&(abs(delta-(nb[m]+.02))<.17)
        if use.sum()<23 or use.sum()<ok.sum()*.38:continue
        bend=np.ptp(q[use,1-k])/(w[1-k]*2)
        tall=np.ptp(p[use,2])/(z1-z0)
        t=np.median(delta[use]);mad=np.median(abs(delta[use]-t))
        if bend>.24 and tall>.16 and (.085<t<limit) and mad<.11:
            observed.append(dict(axis=k,sign=sign,offset=t,samples=int(use.sum()),across=bend,vertical=tall,mad=mad))
    if not observed:return None
    # A common setback is inferred on unobserved sides. Direct evidence and extrapolation are recorded separately.
    fallback=float(np.median([x['offset'] for x in observed]))
    if len(observed)<2 and (observed[0]['samples']<70 or observed[0]['across']<.48):return None
    inset=np.full((2,2),fallback)
    for row in observed:inset[row['axis'],int(row['sign']==1)]=row['offset']
    if np.max(inset)>.34*w.min():return None
    return dict(measured=observed,imputed_sides=4-len(observed),setback=inset,thickness=.105)
def trim(body,obs):
    c,R,h=map(np.array,[body.details['xy'],body.details['basis'],body.details['half']])
    base=body.details['base'];dx=np.array(obs['setback'])
    V=body.vertices;select=V[:,2]>base+.15
    faces=body.faces[select[body.faces].all(1)]
    require(len(faces)>0,'no roof faces')
    ids,ft=np.unique(faces,return_inverse=True);ft=ft.reshape(-1,3)
    U=V[ids];n=len(U)
    e=np.concatenate((ft[:,[0,1]],ft[:,[1,2]],ft[:,[2,0]]))
    _,ix,count=np.unique(np.sort(e,axis=1),axis=0,return_index=True,return_counts=True)
    border=e[ix[count==1]]
    fascia=U.copy();fascia[:,2]-=obs['thickness']
    under=fascia.copy();xy=(U[:,:2]-c)@R
    under[:,:2]=(xy*(1.-dx.sum(1)*.5/h)+.5*(dx[:,0]-dx[:,1]))@R.T+c
    floor=under.copy();floor[:,2]=base
    vertices=np.vstack([U,fascia,under,floor])
    faces=[ft,ft[:,::-1]+3*n]
    for step in range(3):
        a,b=border.T+step*n
        faces.extend([np.stack([a,a+n,b+n],1),np.stack([a,b+n,b],1)])
    mesh=trimesh.Trimesh(vertices,np.concatenate(faces),process=False)
    mesh.remove_unreferenced_vertices()
    new=Body(mesh.vertices.copy(),mesh.faces.copy(),body.name+'_eaves',dict(body.details,cornice=obs))
    check=new.checks()
    require(.60<check['volume']/body.mesh().volume<1.,'excessive inset')
    return new
def evidence_wall(ev,body):
    results=[]
    for item in ev.review:
        a=ev.pool[item['name']];D=a['D'];idx=a['outer']
        uvz=camera_xyz(body.tri,a['cam']);z,tri,_=raster(uvz,*a['cam'][-2:])
        wall=(tri>=0)&(np.abs(normals(body.tri)[tri,2])<.15)
        view=wall&(D>0)&(np.abs(z-D)<2.)
        if view.sum()>=50:
            results.append(dict(name=item['name'],overlap=int(view.sum()),depth=stats(np.abs(z[view]-D[view])),agreement=float(((abs(z-D)<.6)&wall).sum()/max(1,wall.sum()))))
    return results
def propose_wall(ev,body):
    pts=data_subset(ev.q,ev.rec)
    obs=detect_setback(body,pts)
    if not obs:return None,dict(valid=False,reason='insufficient vertical plane support')
    new=trim(body,obs)
    a,b=ev.compare(body),ev.compare(new)
    before=evidence_wall(ev,body);after=evidence_wall(ev,new)
    good=b['loss']<=a['loss']+.04 and b['hit']>=a['hit']-.025
    if before and after:
        good=good and np.median([q['depth']['p50'] for q in after])<=np.median([q['depth']['p50'] for q in before])+.03
    else:good=False
    return new,dict(valid=bool(good),measured=obs,roof_loss_before=a['loss'],roof_loss_after=b['loss'],previous=before,edited=after)
