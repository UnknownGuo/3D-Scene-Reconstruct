"""Learn the axis, spacing, facing and elevation of repeated assemblies from camera rays, not site names."""
from probes4 import *
from scipy.signal import find_peaks
from collections import defaultdict
def critiques(q):
    if not (q/'verdict.json').exists():return {}
    findings=load(q/'verdict.json')['findings'];qs=load(q/'probes.json')['rows']
    ret={}
    for o in findings:
        if 0<=o['index']<len(qs):
            t=qs[o['index']]
            for link in t['link']:
                ret[link]=dict(o,frames=[v['frame']for v in t['views']],views=min(len(t['views']),o['views']))
    return ret
def certain(o):
    return (o and o['kind']=='solar_thermal' and o['barrel']=='horizontal'
            and o['nearby'] in ('sloped_tube_bank','flat_collector') and o['confidence']>=73 and o['views']>=2)
def axis(g):
    # Fit directions only to aligned pairs. Parallel banks may have different offsets.
    u=canonical(unit(sum(t['u']*(1 if t['u']@g[0]['u']>=0 else -1) for t in g)))
    vec=[]
    for a in g:
        for b in g:
            d=a['xy']-b['xy']
            if d@u>1.2 and abs(d@left(u))<.24+length(d)*.024:vec.append(unit(d))
    if vec:u=canonical(unit(np.median(vec,axis=0)))
    return u
def get_pitch(g,u):
    dist=[]
    for a in g:
        for b in g:
            d=a['xy']-b['xy']
            if .94<d@u<2.7 and abs(d@left(u))<.22 and .91<d@u/a['w']<1.68:dist.append(d@u)
    return np.median(dist)if len(dist)else None
def templates(site):
    out=[]
    for key in readlist():
        if not key.startswith(site+'/'):continue
        q=DATA/key
        if not (q/'verdict.json').exists():continue
        c=critiques(q)
        if not any(certain(x)for x in c.values()):continue
        for g in series(tracks(q)):
            v=[('ray'+str(t['index']),c.get('ray'+str(t['index']))) for t in g]
            ids=[k for k,m in v if certain(m)]
            if len(ids)<2:continue
            r=Roof(q);u=axis(g);step=get_pitch(g,u)
            if step is None:continue
            votes=[]
            for t in g:
                m=c.get('ray'+str(t['index']))
                if certain(m)and m['toward']in ('up','down'):
                    votes.append((1 if m['toward']=='down'else -1)*np.sign(t['u']@u))
            face=None
            if sum(votes)!=0:face=np.sign(sum(votes))*left(u)@r.R.T
            out.append(dict(key=key,ties=ids,total=len(g),u=u,axis=u@r.R.T,face=face,spacing=step,
                            width=np.median([t['w']for t in g]),z=np.median([t['z']for t in g]),floor=r.zz,cam=digest(q/'verdict.json')))
    return out
def row_model(r,cohort):
    if not cohort:return
    direct=[t for t in cohort if t['key']==r.key]
    wlong=canonical(unit(np.median([t['axis']*(1 if cohort[0]['axis']@t['axis']>0 else -1)for t in cohort],0)))
    faces=[t['face']for t in cohort if t['face'] is not None]
    if not direct and len(faces)<2:return
    sense=unit(np.median(faces,0)) if faces else None
    if direct:
        tr=max(direct,key=lambda t:t['total'])
        z=tr['z'];w=tr['width'];u=tr['u'];step=tr['spacing']
        if tr['face'] is not None:sense=tr['face']
    else:
        if np.mean(np.abs(r.Z[r.mask]-r.zz)<.16)<.49 or (r.mask.sum()*r.s**2)<43:return
        high=np.median([p['z']-p['floor']for p in cohort])
        z=r.zz+high;w=np.median([p['width']for p in cohort]);step=np.median([p['spacing'] for p in cohort])
        u=canonical(wlong@r.R)
        candidates=[p for p in tracks(r.q)if abs(p['z']-z)<.54 and abs(p['u']@u)>.989 and .72<p['w']/w<1.22]
        if len(candidates)>=2:
            z=np.median([p['z']for p in candidates])
            u=axis(candidates)
    if sense is None:return
    V=left(u)*np.sign(sense@r.R@left(u))
    return dict(u=u,v=V,z=z,w=w,spacing=step,matched=bool(direct),context=[p['key']for p in cohort])
def cluster(obs,z):
    if not obs:return []
    pts=np.array([o['p']+(z-o['ref'])*o['slope']for o in obs])
    centers=[];used=set()
    for inds in sorted(cKDTree(pts).query_ball_point(pts,.32),key=lambda a:-len(a)):
        remaining=sorted(set(inds)-used)
        if not remaining:continue
        p=np.median(pts[remaining],axis=0)
        best={}
        for i in remaining:
            key=obs[i]['fid']
            if key not in best or obs[i]['score']>obs[best[key]]['score']:best[key]=i
        a=list(best.values());p=np.mean(pts[a],0);used.update(remaining)
        centers.append((p,sorted(best),np.median([obs[i]['w'] for i in a])))
    return centers
def cue(C,r,P,model):
    """Photometric test of bright body, short ends and contrast either side."""
    U,V,w,z,step=(model[k] for k in ('u','v','w','z','spacing'))
    xs=np.linspace(-.6,.6,25)*step
    ys=np.linspace(-.53,.53,15)
    local=xs[None,:,None]*U+ys[:,None,None]*V
    q=(np.asarray(P)[:,None,None,:]+local).reshape(-1,2)
    uv,depth=views.project(C,np.c_[r.world(q),np.full(len(q),z)])
    h,b=C['shape'];visible=(uv[:,0]>0)&(uv[:,1]>0)&(uv[:,0]<b-1)&(uv[:,1]<h-1)&(depth>0)
    patch=cv2.remap(C['rgb'],uv.astype('f').reshape(-1,len(xs),2),None,cv2.INTER_LINEAR)
    A=patch.reshape(len(P),len(ys),len(xs),3).astype('f')
    G=A.min(-1)*.63+A.mean(-1)*.37
    core=G[:,6:9,6:19].mean((1,2))
    cross=G[:,[0,1,13,14],6:19].mean((1,2))
    ends=G[:,6:9][:,:,[1,2,22,23]].mean((1,2))
    cap=(A[:,6:9,:,-1]-A[:,6:9,:,1]).mean(1)
    red=np.minimum(cap[:,1:6].max(1),cap[:,19:24].max(1))
    align=np.abs(G[:,7,6:19].mean(1)-G[:,[5,9],6:19].mean((1,2)))
    strength=core*.44+(core-cross)*.61+(core-ends)*.19+np.clip(red,0,140)*.25-align*.15
    good=(core>144)&((core-cross)>49)&(strength>130)&(visible.reshape(len(P),-1).mean(1)>.95)
    return np.where(good,strength,0)
def extract(r,cohort):
    m=row_model(r,cohort)
    if not m:return dict(machines=[],reason='no peer row')
    obs=[];cams=[]
    U,V,W,H,S=[m[k]for k in ('u','v','w','z','spacing')]
    for f,C in primary(r.q,False):
        cams.append((f['i'],C))
        obs.extend(o for o in patches(r,C,f['i'],3.9) if abs(o['u']@U)>.978 and .64<o['w']/W<1.34 and o['score']>.61 and o['level']>168)
    pts=cluster(obs,H)
    pts=[(p,ids,size)for p,ids,size in pts if r.distance(p)<.15 and abs(r.roof(p)-r.zz)<.2]
    if not pts:return dict(machines=[],model=m,reason='no aligned units')
    P=np.stack([p for p,_,_ in pts]);xy=np.c_[P@U,P@V]
    partners=[]
    for i in range(len(P)):
        delta=abs(xy-xy[i])
        ok=(delta[:,1]<.27)&(delta[:,0]>.8*S)&(delta[:,0]<1.21*S)
        partners.append(np.where(ok)[0].tolist())
    # Probe every gap, but require local image support even when a regular grid is perfect.
    hypotheses=[]
    for j,(p,ids,size) in enumerate(pts):
        hypotheses.append((p,j,ids))
        if partners[j] or len(ids)>=2:
            for sign in (-1,1):
                for k in (1,2):
                    cand=p+sign*k*S*U
                    if r.distance(cand)<.08 and min(length(P-cand))>.37:
                        hypotheses.append((cand,None,[]))
    start=np.array([a for a,_,_ in hypotheses]);n=len(start)
    delta=np.array([i*U+j*V for j in [0,-.12,.12]for i in [0,-.09,.09]])
    samples=(start[:,None,:]+delta).reshape(-1,2)
    values=np.array([cue(C,r,samples,m) for i,C in cams]).reshape(len(cams),n,-1)
    total=values.sum(0)
    best=(total-110*length(delta)[None,:]).argmax(1)
    solutions=[]
    for i,(p,j,ids) in enumerate(hypotheses):
        votes=values[:,i,best[i]]
        hit=[cams[k][0]for k in np.where(votes>0)[0]]
        if not hit or (len(hit)==1 and not ids):continue
        if len(hit)==1 and not partners[j] and len(ids)<2:continue
        if max(votes)<147:continue
        pp=p+delta[best[i]]*(.37 if ids else 1.)
        if r.distance(pp)>.01 or abs(r.roof(pp)-r.zz)>.25:continue
        score=sum(votes)+60*len(ids)
        solutions.append(dict(xy=pp,frames=hit,detected=ids,multiview=len(hit),score=score))
    chosen=[]
    for s in sorted(solutions,key=lambda x:-x['score']):
        if any(length(s['xy']-old['xy'])<.65*S for old in chosen):continue
        chosen.append(s)
    # Check whether the proposal participates in a repeated sequence or has independent, high-quality rays.
    matches=[]
    for s in chosen:
        delta=np.array([t['xy']-s['xy']for t in chosen])
        nb=(abs(delta@V)<.29)&(abs(abs(delta@U)-S)<.245*S)
        more=(abs(delta@V)<.30)&(abs(delta@U)>S*.75)&(abs(delta@U)<S*4.5)
        s['neighbours']=int(nb.sum())
        if s['neighbours']>=1 or (m['matched']and s['multiview']>=2 and (len(s['detected'])>=2 or more.any())):
            matches.append(s)
    # Unsupported scene transfer without any line of three distinct objects is disallowed.
    if not m['matched'] and not any(s['neighbours']>=2 for s in matches):
        return dict(machines=[],model=m,reason='singletons only')
    return dict(machines=matches,model=m,observations=len(obs),candidate_points=len(pts))
def diagnostic(r,res):
    if 'model' not in res:return
    image=cv2.imread(str(r.q/'roof.png'));m=res['model']
    for i,t in enumerate(res['machines']):
        p=t['xy'];u=m['u'];v=m['v'];w=m['w']
        col=(61,234,108) if t['multiview']>=2 else (55,200,254)
        a,b=r.pixels([p-.48*w*u,p+.48*w*u])
        cv2.line(image,tuple(a),tuple(b),col,4)
        cv2.line(image,tuple(r.pixels(p)),tuple(r.pixels(p+v*1.16)),col,1)
        cv2.putText(image,str(i),tuple(r.pixels(p+v*.73)),cv2.FONT_HERSHEY_SIMPLEX,.47,col,1)
    cv2.imwrite(str(r.q/'rows.png'),image)
def run(site):
    ctx=templates(site);commit(D/'inventory'/(site+'_equipment.json'),ctx)
    print(now(),site,'templates',[(t['key'],t['total'],round(float(t['spacing']),2)) for t in ctx])
    for k in readlist():
        if not k.startswith(site+'/'):continue
        q=DATA/k
        if not ctx:commit(q/'rows.json',dict(machines=[],reason='no scene pattern'));continue
        r=Roof(q);res=extract(r,ctx)
        diagnostic(r,res)
        commit(q/'rows.json',res)
        print(now(),k,res.get('candidate_points'),len(res['machines']),Counter(t['multiview']for t in res['machines']))
if __name__=='__main__':
    for name in sys.argv[1:]:run(name)
