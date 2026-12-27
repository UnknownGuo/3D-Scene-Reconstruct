"""Freeze the new scene and mapping *before* any spatial reference is read."""
from topology_base import *
from ownership import assign
import csv
from time import monotonic
OUT=P2/'assessment'
BRANCHES=['extent','recession']
def changes(s):
    attempts=defaultdict(list);pairs=[]
    for br in BRANCHES:
        near=load(P2/'analysis'/('neighbours'if br=='extent'else 'neighbours_'+br)/s/'checks.json')
        for dst,z in near.items():
            for src,v in z.items():
                pairs.append(dict(site=s,variant=br,proposed=src,neighbour=dst,**v))
        for p in sorted((P2/br/s).glob('B*/result.json')):
            v=load(p);k=v['id']
            guard=[dst for dst,z in near.items()if k in z and z[k]['guard']]
            attempts[k].append(dict(tag=br,record=v,neighbour_guard=guard))
    return attempts,pairs
def guard_geometry(scene,old,polys,proposed):
    # Start with no changes and check both the proposed joint state and the
    # restored state after any failure. All conflicting owners rollback.
    fail=defaultdict(list)
    now=dict(proposed)
    while now:
        for k,sets in old.items():
            scene.put(k,tris_of(now[k][0] if k in now else sets))
        rollback=set()
        for k,(items,q) in now.items():
            hits=scene.contacts(k,tris_of(items))
            for j,p in polys.items():
                if j==k:continue
                other=now[j][1]if j in now else p
                if other.intersection(q).area>.00001:hits[j]=hits.get(j,0)+1
            if hits:
                rollback.add(k);rollback.update(set(hits)&set(now));fail[k].append(hits)
        if not rollback:break
        for k in rollback:now.pop(k);fail[k].append('conflict group restored')
    return set(now),fail
def prepare(s):
    a=monotonic();validate_checkpoint(s)
    inv=load(ROOT/'batch'/s/'inventory.json');rows,old,sc=scene11(s,bundles(ROOT/'batch'/s))
    identity=load(P2/'analysis/identity'/s/'checks.json');entry=load(P2/'analysis/entry'/s/'checks.json')
    need(set(identity['inside'])==set(rows)==set(entry),'unreviewed identity or entry')
    changes0,pairs=changes(s)
    need(set(changes0)==set(rows),'missing original')
    # Positive identity events must go through a joint mesh trial before any
    # change to inventory. No unverified split/merge may slip through.
    need(not any(o['split'] for o in identity['inside'].values())and not any(o['decision']=='join' for o in identity['neighbours']),'unresolved positive boundary')
    targets={};selected={};options=[];extras=[];polys={k:sh.from_geojson(inv[k]['roof'])for k in rows}
    for k,r in rows.items():
        for proposal in changes0[k]:
            tag=proposal['tag'];z=proposal['record'];choice=z['choice']
            op=dict(site=s,id=k,tag=tag,single=choice,local_status=z['status'],why=z.get('why'),neighbour_guard=proposal['neighbour_guard'])
            for branch,w in z['variants'].items():
                key=branch+'_status';op[key]=w.get('status')
                op[branch+'_failures']=w.get('error')or w.get('reason')
                op[branch+'_fail_cameras']=w.get('check',{}).get('failed',[])
            options.append(op)
            if not choice or proposal['neighbour_guard']or k in targets:continue
            prop=z['variants'][choice];e=P2/prop['artifact'];shape=load(e.parent/'outline.json');items=read_parts(e)
            need(check_geometry(items)['regular']and not prop['contacts'] and prop['check']['passed'],'geometry acceptance')
            need(compare_to(prop['depth'],selected_inputs(s,k),r['high_group']=='high')['passed'],'camera acceptance')
            need(shape['intersection_direct_road']==0 and shape['neighboring_footprint_overlap']<1.e-7,'witnessed road or neighbour')
            q=sh.from_geojson(shape['roof'])
            targets[k]=(items,q)
            selected[k]=dict(tag=tag,choice=choice,artifact=prop['artifact'],geometry_sha256=digest(e/'geometry.npz'),
              polygon=shape['roof'],wall=shape['wall'],evidence=str(e.parent.relative_to(P2)),gain=z['added'],loss=z['lost'],iou=z['iou'],d_extent=z['extent_delta'])
    ok,fail=guard_geometry(sc,old,polys,targets)
    for k in set(selected)-ok:selected.pop(k)
    for d in ['entry','accessory']:
        for path in sorted((P2/'proposals'/d/s).glob('*/result.json')):
            t=load(path)
            if t['status']=='unavailable':continue
            k=t['id'];artifact=t['artifact']
            need(t['status']=='diagnostic','unresolved positive change')
            check=check_geometry(read_parts(P2/artifact))
            need(check['regular'],'irregular diagnostic')
            extras.append(dict(id=k,type=d,source=str(path.relative_to(P2)),artifact=artifact,sha256=digest(P2/artifact/'geometry.npz'),
                issues=t.get('issues',t.get('flags')),candidate_only=True))
    need(len(extras)==len({t['id']for t in extras}),'duplicate alternatives on one layer')
    # Retain unresolved shared edges *once* in an editable seam ledger. The
    # original complete closed shells stay intact, no new party wall is inserted.
    edges=[t for t in identity['neighbours'] if t['shared_wall']]
    need(len(edges)==len(set((t['a'],t['b'])for t in edges)),'duplicate wall relation')
    mask=assign(rows,[])
    scene=dict(site=s,selected=selected,restored=fail,diagnostics=extras,identity=mask,common_boundaries=edges,
       unchanged_01=True,unchanged_02=True,parent_model=digest(IN/'scenes'/s/'development.blend'))
    dest=OUT/s;dest.mkdir(parents=True,exist_ok=True)
    save(dest/'state.json',scene)
    result=[]
    for k,r in rows.items():
        f=selected_inputs(s,k);y=selected.get(k)
        T=changes0[k];z=T[0]['record'];second=T[1]['record'] if len(T)>1 else None
        if y:
            v=load(P2/y['evidence']/'result.json')['variants']
            prop=v[y['choice']]
        for role in ROLES:
            d=f[role];d['review13']=prop['depth'][role]if y else d['review11']
            d['only_fixed']=d['review13']if y and y['choice']=='fixed'else d['review11']
            d['only_linked']=d['review13']if y and y['choice']=='linked'else d['review11']
            d['shadow_fixed']=v['fixed']['depth'][role]if y and v['fixed'].get('depth')else d['review11']
        rollbacks=[t0['id']for t0 in extras if t0['id']==k]
        guard=sorted(set(name for t in T for name in t['neighbour_guard']))
        if y:decision=y['tag']+'_'+y['choice']
        elif k in fail:decision='joint_conflict'
        elif guard:decision='neighbour_guard'
        else:decision=z.get('why')or z['status']
        h=bool(r['high_group']=='high')
        rec=dict(site=s,id=k,shape=r['shape'],protected='with' if h and r['old_candidate']else 'without' if h else '',
            parent11='trial'if r['inspect11']else 'main',decision=decision,applied=bool(y),mode=y['choice'] if y else 'retain',
            source=y.get('artifact')if y else None,first_eligible=z['choice'],second_eligible=second['choice']if second else None,
            first_trial=bool(z['variants']),second_trial=bool(second),neighbours=guard,extra=rollbacks,issues=fail.get(k,[]),
            splits=identity['inside'][k]['split'],gap=identity['inside'][k]['affirmative_low'],unknown=identity['inside'][k]['unknown'],
            open_sides=sum(t['check'] for t in entry[k]),opening_proposed=sum(t['trial']for t in entry[k]),
            unchanged=not y,relation=mask['before_to_after'][k],has_fixed_variant=bool(y and v['fixed'].get('depth')),
            prior_outline=inv[k]['roof'],outline=y['polygon']if y else inv[k]['roof'])
        for role in ROLES:
            d=f[role];g=d['review13'];rec[role+'_n']=g['n'] if g else 0
            for h in CUTS:
                key='within'+str(h)
                rec[role+'_before'+str(h)]=d['review11'][key]if g else None
                rec[role+'_after'+str(h)]=g[key]if g else None
                rec[role+'_gain'+str(h)]=g[key]-d['review11'][key]if g else None
                if g:need(g[key]>=max(d[n][key]for n in ['main','frozen','review11']),'unhandled regression')
        save(dest/(k+'.json'),dict(row=rec,cameras=f))
        result.append((rec,f))
    print(s,len(rows),'changed',[(k,t['tag'],t['choice'])for k,t in selected.items()],'rollback',dict(fail),'diagnostic',len(extras),round(monotonic()-a,1),flush=True)
    return result,options,pairs,scene
def run():
    OUT.mkdir(parents=True,exist_ok=True)
    data=[];attempts=[];pairs=[];extras=[];neighbours=[]
    for s in load(ROOT/'result.json')['scenes']:
        result,opt,near,state=prepare(s);data+=result;attempts+=opt;pairs+=near
        extras.extend(dict(site=s,**v)for v in state['diagnostics'])
        neighbours.extend(dict(site=s,**q)for q in load(P2/'analysis/identity'/s/'checks.json')['neighbours'])
    rows=[r for r,g in data];population=[r for r in rows if r['protected']]
    need(len(data)==180 and Counter(r['protected']for r in population)=={'without':23,'with':15},'population')
    need(sum(r['review_n']for r in rows)==54892806 and sum(r['review_n']>0 for r in rows)==178,'pixel totals')
    totals=aggregate(data,['frozen','main','old10','review11','only_fixed','only_linked','shadow_fixed','review13'])
    save(OUT/'rows.json',rows);save(OUT/'comparisons.json',totals)
    for file,table0 in [('fixed180',rows),('protection',population),('comparisons',totals),('attempts',attempts),('neighbours',pairs),('identity',neighbours),('diagnostic',extras)]:
        table(OUT/(file+'.csv'),table0)
    groups=[]
    for key in ['with','without','fixed','linked','retain']:
        cohort=[(r,f)for r,f in data if r['protected']==key or r['mode']==key]
        for row in aggregate(cohort,['review11','review13','shadow_fixed']):
            if row['site']=='all':groups.append(dict(group=key,**row))
    table(OUT/'cohorts.csv',groups)
    for r in totals:
        if r['site']=='all' and r['role']=='review' and r['cm']==30:print(r['mode'],r['hits'],r['weighted_pct'],r['equal_pct'],flush=True)
    files=['rows.json','comparisons.json','fixed180.csv']+[s+'/state.json'for s in load(ROOT/'result.json')['scenes']]
    bound={f:digest(OUT/f)for f in files}
    for s in load(ROOT/'result.json')['scenes']:
        state=load(OUT/s/'state.json')
        for row in list(state['selected'].values())+state['diagnostics']:
            geom=P2/row['artifact']/'geometry.npz';bound[str(geom.relative_to(P2))]=digest(geom)
    save(OUT/'locked.json',dict(policy=digest(META/'policy.json'),source=digest(Path(__file__)),parent=load(META/'pinned.json')['snapshot'],files=bound))
if __name__=='__main__':run()
