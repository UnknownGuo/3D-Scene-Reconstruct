"""Checks against native readback. Keeps old issues, the development and registered coverage denominators."""
from foundation import *
import checks
from meshcraft import solid,wall_loop,edges,remove_lid
def clip_pairs(T,B):
    def near(X,Y):
        a=Y.min(axis=(0,1));b=Y.max(axis=(0,1))
        return X[((X.max(1)>=a)&(X.min(1)<=b)).all(axis=1)]
    if len(T)==0 or len(B)==0:return 0
    a=near(T,B)
    if not len(a):return 0
    b=near(B,a)
    if not len(b):return 0
    return len(checks.intersect(a,b)[0])
def bundles(f):
    f=Path(f)
    return load(f/'readback.json'),dict(np.load(f/'readback.npz')),load(f/'readlayers.json')
def part(db,uid):
    meta,d,_=db
    return world(d[uid+'_v'],meta[uid]['M']).astype('f'),d[uid+'_f']
def tris(db,uid):
    v,f=part(db,uid)
    return v[f].astype(float)
def check_model(db,k,layer,full=False):
    meta,d,l=db
    body=k+('.core'if layer==1 else '.wall')
    roof=k+'.roof'
    T=tris(db,body);U=tris(db,roof)
    ground=[];other=[]
    for uid in l[layer]:
        s=meta[uid]
        if s['role'] in ['ground','visible_veg','riser']:ground.append(tris(db,uid))
        elif s['cls']=='building' and s['parent_id']!=k:other.append(tris(db,uid))
    g=np.vstack(ground) if ground else []
    t=np.concatenate([T,U])
    pairs=dict(wall_ground=clip_pairs(T,g),roof_ground=clip_pairs(U,g),neighbours=clip_pairs(t,np.vstack(other) if other else []))
    if full:
        pairs['shell']=solid(part(db,body),part(db,roof))
        pairs['self_pairs']=len(checks.intersect(t,t,selftest=True)[0])
    return pairs
def main():
    c,j,A=runtime();R=load('fit.json');k=c['target'];G=src(c['coarse'])
    old=bundles(G);new=bundles('.')
    need(set(old[0])<=set(new[0]),'missing old object')
    for i in range(7):need(old[2][i]==new[2][i],('old layer membership',i))
    identical=[]
    for uid,d in old[0].items():
        if d['parent_id']==k:continue
        m=new[0][uid]
        need(d==m,'other metadata changed '+uid)
        for a in ['v','f','mat',*d['attributes']]:
            key=uid+'_'+a
            need(np.array_equal(old[1][key],new[1][key]),'array drift '+key)
        identical.append(uid)
    bound=load('binding.json')
    for rel,q in bound.items():need(digest(src(rel))==q,('input drift',rel))
    check=load('blender_check.json');loadck=load('rt/load_check.json')
    need(check['sha256']==digest('model.blend')==load('rt/manifest.json')['blend_sha256'],'different saved file')
    rt=load('verified_rt.json')['rt'];need(rt['loaded_mesh_buffers_exact'] and rt['checked_against_native'] and not rt['solver_calls'],'rt verification')
    before={};after={}
    for i,a in enumerate(['display','em']):
        before[a]=check_model(old,k,i)
        after[a]=check_model(new,k,i,True)
        for tag,n in before[a].items():need(after[a][tag]<=n,('new collision',a,tag,n,after[a][tag]))
        need(not after[a]['self_pairs'],'self intersections')
        # Compare every original retained triangle, including those with a non-horizontal
        # eave. A global height threshold would misclassify sloping eave vertices as feet.
        name=k+('.core'if i==1 else '.wall')
        v0,f0=part(old,k+'.core');e0=v0[wall_loop(v0,f0)]
        va,fa=part(old,name);vb,fb=part(new,name)
        if not len(edges(fa)):fa=remove_lid(va,fa,e0)
        ra=wall_loop(va,fa);rb=wall_loop(vb,fb)
        need(set(map(tuple,va[ra]))==set(map(tuple,e0)),'display or EM eave mapping changed')
        need(set(map(tuple,va[ra,:2]))==set(map(tuple,vb[rb,:2])),'wall XY moved')
        x=va[fa];y=vb[fb]
        changed=np.isin(fa,ra);tracked=np.isin(fb,rb)
        need(np.array_equal(changed,tracked) and np.array_equal(x[:,:,:2],y[:,:,:2]),'wall topology or XY drift')
        need(np.array_equal(x[~changed],y[~tracked]),'wall foot, opening or joint drift')
        after[a]['lower_unchanged_faces']=int(np.sum(~changed.any(1)))
        after[a]['all_wall_corners_checked']=int(changed.size)
        after[a]['wall_eave_z_changes']=int(np.sum(changed))
    q=load('native_qa.json');joints=q['joints'].get(k,{})
    seam={a:b for a,b in joints.items()if a not in ('raw','index','refs','edges') and len(str(b))<220}
    oldq=load(G/'native_qa.json')
    need(q['joints']==oldq['joints'],'attachment changed')
    screen=load('lowrise_screen.json').get(k,{})
    support={a:screen[a] for a in ('support_m','behind_m','conflict_m','ground_observable_m','unknown_m','perimeter','clipped')if a in screen}
    h=tris(new,k+'.roof');f=load('frames.json')
    ev=dict(target=k,from_readback=True,unit='m',immutable_upstream=True,other_identical=identical,prior=before,after=after,display_contact=seam,lower_wall_evidence=support,blender=check,edit=load('local_edit.json'),rt=rt,
        source='inferred',note='fitted surfaces. Candidate layer is excluded from the main and electromagnetic checks.',
        view_ids={t:[r['id'] for r in f['frames'] if r['role']==t]for t in ('primary','review')},
        range=[h[:,:,2].min(),h[:,:,2].max()],hypotheses=R.get('optional',[]),geometry_sha=digest('readback.npz'))
    if len(A['U']):
        u=A['U'];newz=roofs_at(h,u);b=roofs_at(tris(old,k+'.roof'),u)
        ev['fixed_points']=dict(prior=stats(b-u[:,2]),fitted_all=stats(newz-u[:,2]))
    print(k,'other unchanged',len(identical),'after',[(acc,res['wall_ground'],res['neighbours'],res['self_pairs']) for acc,res in after.items()],'seam',seam.get('matched'),'ground unknown',support.get('unknown_m'))
    save('evidence.json',ev)
if __name__=='__main__':main()
