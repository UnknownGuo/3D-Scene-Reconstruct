"""Propose independent thermal assemblies and trays on a reversible host."""
from scene_prior4 import *
from physical4 import *
from deck4 import propose,change
from bases4 import base
from thermal_frame4 import heater
def decline(denied,name,cause,support=None):
    denied.append(dict(candidate=name,reason=str(cause),evidence=support))
def row_candidates(q,s,c,denied):
    m=s['model'];U=np.array(m['u']);V=np.array(m['v']);S=m['spacing'];W=m['w']
    items=[('row'+str(i),t)for i,t in enumerate(s['machines'])]
    sw=load(q/'sweep.json')
    items+=[('gap'+str(i),t)for i,t in enumerate(sw['raw']) if t['status']!='matched']
    marked=[];p=[]
    votes=[]
    for key,t in items:
        v=c.get(key,{})
        if checked(v) and v['rack'] in ('above','below'):votes.append(1 if v['rack']=='below'else -1)
        if checked(v) and len(v['barrel_columns'])>=2:marked.append(np.array(t['xy']))
    # Geometry and a majority vote resolve occasional flips in rotated chips.
    flip=sum(votes)<-.46*len(votes) and len(votes)>=4
    if flip:V=-V
    for name,t in items:
        xy=np.array(t['xy']);v=c.get(name,{})
        near=any(abs((j-xy)@V)<.36 and .76*S<abs((j-xy)@U)<1.23*S for j in marked)
        seen=len(v.get('barrel_columns',[]));rack=len(v.get('collector_columns',[]))
        cnt=len(set(t['frames']+t.get('detected',[])+v.get('barrel_columns',[])))
        thermal=checked(v)
        ambiguous=(v.get('kind')in ('tank','solar_thermal')and seen>=2 and t['multiview']>=2 and near and v['confidence']>=60)
        corroborated=(cnt>=2 and (seen>=2 or t['multiview']>=3))
        weak=not corroborated and t['multiview']==1 and seen==1 and near and rack>=1 and v['confidence']>=78
        inferred=not thermal and ambiguous
        pattern=(v.get('kind')=='unknown'and t['multiview']>=4 and len(t.get('detected',[]))>=2 and near and
                 any(b['status']=='matched'and b['red']>=2 and length(np.array(b['xy'])-xy)<.28 for b in sw['raw']))
        if not ((thermal and (corroborated or weak)) or ambiguous or pattern):
            decline(denied,name,'no confirmed cylinder and bank, or insufficient image evidence',v);continue
        if len(marked)<3:decline(denied,name,'unconfirmed peer pattern',v);continue
        grade=('pattern_completion' if inferred or pattern or weak else 'single_collector_view'if rack==1 else 'multiple_collector_views')
        rank=130+(20 if grade=='multiple_collector_views'else 4 if grade=='single_collector_view'else -10)+min(9,cnt)+.01*v.get('confidence',0)
        ev=dict(phase='bank_sweep' if name.startswith('gap') else 'bank',frame_ids=sorted(set(t['frames']+t.get('detected',[])+v.get('barrel_columns',[]))),
            local=v,tie=t,prior=m['context'],peer_match=m['matched'],physical_anchor='shared_ray_plane',facing='bank majority'if flip else 'scene or row',
            visible_collector_views=rack,contents='unknown',collector_inferred=bool(inferred or pattern or weak))
        p.append(dict(name=name,xy=xy,u=U,v=V,z=m['z'],w=W,span=S,evidence=ev,grade=grade,rank=rank,frames=ev['frame_ids']))
    kept=[]
    for o in sorted(p,key=lambda a:-a['rank']):
        if any(length(o['xy']-u['xy'])<.77*S for u in kept):decline(denied,o['name'],'same row slot');continue
        kept.append(o)
    for o in kept:
        a=o['xy']
        gaps=[abs((b['xy']-a)@U) for b in kept if b is not o and abs((b['xy']-a)@V)<1.5 and abs((b['xy']-a)@U)>.55]
        o['w']=min(W,min(gaps or [S])-.19,S-.168)
    return kept
def single_candidates(r,c,prior,denied):
    q=r.q;opinions=critiques(q);items=[]
    for t in tracks(q):
        key='ray'+str(t['index']);v=opinions.get(key,{});b=c.get(key,{})
        if v.get('kind')!='solar_thermal'and b.get('kind')!='solar_thermal':continue
        n=t['n'];z=t['z'];w=t['w'];p=t['xy']
        confirm=checked(b);specific=certain(v)
        hard=(b and b['kind']in ('duct','hvac','wire','roof','wall','window','skylight','vent','chimney')and b['confidence']>=73)
        if hard or not (specific or (confirm and (len(b['barrel_columns'])>=2 and b['confidence']>=75))):
            decline(denied,key,'alternative classification or no visible collector pair',[v,b]);continue
        if not(.89<w<2.95 and .215<t['above']<2.95 and t['rms']<.16 and t['baseline']>.15 and n>=2 and t['contrast']>=130):
            decline(denied,key,'weak, displaced or unphysical stereo fit');continue
        if n==2 and not (t['rms']<.103 and t['baseline']>.31 and specific and (confirm or v['confidence']>=84)):
            decline(denied,key,'two-camera fit lacks independent local support');continue
        u=t['u'];v0=left(u);sv=0
        if specific and v['toward']in ('up','down'):sv+=1 if v['toward']=='down'else -1
        if confirm and b['rack']in ('above','below'):sv+=1 if b['rack']=='below'else -1
        face='local'
        if prior['sense']is not None and abs(prior['sense']@r.R@v0)>.74:
            use=np.sign(prior['sense']@r.R@v0)
            face='local+regional'if sv*use>0 else 'regional consensus'
            sv=use
        if sv==0:decline(denied,key,'collector direction ambiguous');continue
        dirs=v0*np.sign(sv)
        state='multiview_stereo'if n>=3 and specific else 'stereo_and_recheck'
        ev=dict(phase='triangulation',frame_ids=[s['frame']for s in t['support']],tie=t,local=v,second=b,
            physical_anchor='multi-view barrel axis',facing=face,contents='unknown',collector_inferred=False,
            visible_collector_views=len(b['collector_columns'])if confirm else None)
        items.append(dict(name=key,xy=p,u=u,v=dirs,z=z,w=w,frames=ev['frame_ids'],evidence=ev,grade=state,
                          rank=143+min(10,n)+6*int(confirm and bool(specific))+min(2,t['baseline'])))
    return sorted(items,key=lambda a:-a['rank'])
def model_one(r,t,surface):
    center=r.xyz(t['xy'],t['z']);U=worlddir(r,t['u']);V=worlddir(r,t['v']);w=t['w'];ev=t['evidence']
    span=np.clip(w*.84,.88,1.56)
    if 'span' in t:span=np.clip(.79*(t['z']-surface(center)),1.05,1.49)
    need(w>.82,'narrow spacing')
    errors=[]
    # Shorten a prior span before moving a measured cylinder. Never reverse a collector just to fit.
    for L in np.unique(np.round([span,span*.919,span*.82,span*.716],3))[::-1]:
        if L<.766:continue
        try:
            a=Mounted('solar_thermal',ev.copy());T=center.copy()
            count=int(np.clip(round(.86*w/.083),7,36))
            heater(a,T,U,V,w,L,surface,count)
            need(abs(T[2]-center[2])<=.138,'implausible displacement above support')
            need(max(p[1][2]-p[0][2]for p in a.contacts)<2.61,'support too tall')
            a.evidence.update(width=w,span=L,fit_delta_z=T[2]-center[2],facing_vector=V,mechanical_detail='prior',tank_and_tubes='inferred')
            obj=to_object(a,t['grade'],t['name'],t['rank'])
            gap=audit_contacts(obj,surface);clear=clearance(obj,surface,strict=False)
            poly=body(obj);view=surface.sample(np.array(poly.exterior.coords))[0]
            if not np.isfinite(view).all():
                v=surface.host['v'];f=surface.host['f'];tri=v[f];tri=tri[upward(tri)]
                patch=sh.union_all(sh.polygons(tri[:,:,:2]));need(poly.difference(patch).area<.16*poly.area,'excessive cantilever')
                obj['evidence']['overhang_fraction']=poly.difference(patch).area/poly.area
            need(clear>-.016,'body intersects roof')
            obj['evidence'].update(max_contact_gap=gap,clearance=clear)
            return obj
        except ValueError as e:errors.append(str(e))
    raise ValueError('; '.join(sorted(set(errors)))or 'cannot mount collector')
def collect(r,h,denied):
    q=r.q;name=q.parent.name
    s=result(q);c=answers(q)
    pri=R/(name+'_priors.json')
    prior=load(pri)if pri.exists()else dict(clearance=None,sense=None)
    if s['machines']:units=row_candidates(q,s,c,denied)
    else:units=single_candidates(r,c,prior,denied)
    if not units:return [],None,Surface(h)
    deck=None;body_polys=[];models=[];accepted=[]
    # Recompute the inferred terrace after support failures, so an excluded row never leaves a cut.
    for turn in range(len(units)+1):
        models=[];accepted=[];body_polys=[];deck=None
        if units and s['machines']:
            a=units[0]
            deck=propose(r,h,units,a['u'],a['v'],a['span'],a['z'],peer=prior['clearance'])
            if deck and deck['floor']['source']=='sparse_depth_with_peer_prior':
                deck['floor']['proxy_sources']=[x['key']for x in prior['deck_sources']]
        g=Surface(change(h,deck))
        for t in units:
            try:
                obj=model_one(r,t,g)
                poly=body(obj)
                need(not any(conflict(poly,a) for a in body_polys),'nearby duplicate or overlap')
                models.append(obj);accepted.append(t);body_polys.append(poly)
            except ValueError as e:decline(denied,t['name'],e)
        if not deck or len(accepted)==len(units):break
        units=accepted
    if deck:
        need(len(models)>=3,'unjustified cut')
        for o in models:o['evidence']['terrace']=deck['floor']['source']
    return models,deck,g
def test(k):
    q=DATA/k;h=base(k);r=Roof(q);denied=[]
    items,d,s=collect(r,h,denied)
    if items or denied or result(q)['machines']:
        print(k,len(items),Counter(o['evidence']['quality']for o in items),d['floor']['source'] if d else '-',str(round(d['area'],1))if d else'-',[(a['candidate'],a['reason'][:28])for a in denied])
        commit(q/'heat_preview.json',dict(items=items,deck=d,declined=denied))
if __name__=='__main__':
    for k in (sys.argv[1:] or readlist()):
        if '/' in k:test(k)
        else:
            for n in readlist():
                if n.startswith(k+'/'):test(n)
