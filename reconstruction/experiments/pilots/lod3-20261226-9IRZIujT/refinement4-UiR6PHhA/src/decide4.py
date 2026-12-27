"""Primary-only planning. Fit, compare physically distinct alternatives, trim safe walls,
and make immutable per-building decisions before any comparison with review cameras."""
from project4 import *
from physical4 import *
from scene_prior4 import critiques,answers
from probes4 import v3
from frames4 import compose
from heat4 import decline
from machinery4 import collect_machines
from pv4 import solve as panel_groups
from glazed4 import collect_glass
from reveal4 import cut_planes,recess
from measure_refined import alternate
import fcntl,copy,time,traceback,sys
WALL={'door','window','guarded_bay','shutter','clerestory'}
def write(path,data):
    p=path.with_name(path.name+'.'+str(os.getpid())+'.writing')
    p.parent.mkdir(parents=True,exist_ok=True)
    def npdefault(x):
        if isinstance(x,(np.ndarray,np.generic)):return x.tolist()
        if isinstance(x,Path):return str(x)
        raise TypeError(type(x))
    with open(p,'w') as stream:
        json.dump(data,stream,ensure_ascii=False,allow_nan=False,default=npdefault,separators=(',',':'))
    p.replace(path)
def working(tag):
    need(re.fullmatch('[A-Za-z0-9_-]+',tag),'invalid run tag')
    return D/'runs'/tag
def stage(q):
    raw=load(q/'heating.json')
    if raw['comparison']and not raw['comparison']['selected']:
        o=load(q/'recovered.json');need(o['first_pass']==digest(q/'heating.json'),'unbound repair')
        return o
    return raw
def inputs_available(q):
    if not all((q/t).is_file()for t in ('openings.json','heating.json','rescue.json','volumes.json','pvmaps.json')):return False
    v=load(q/'heating.json')
    if v['comparison']and not v['comparison']['selected']and not(q/'recovered.json').exists():return False
    return all((q/p['file']).with_suffix('.json').exists()for p in load(q/'volumes.json')['pages'])
def carry(q,g,votes,denied):
    links=load(q/'equipment.json')['candidates'];op=critiques(q)
    out=[]
    for o in v3(q):
        k=o['kind'];name='old'+o['id']
        if k in ('window','door','solar_thermal','pv_array'):continue
        ev=o['evidence']
        if k=='clerestory':
            out.append(dict(o,candidate=name,priority=142));continue
        # Prior geometry is just another hypothesis. Positive counter-evidence can supersede it.
        found=[votes[m['id']]for m in links if name in m['links']and m['id']in votes]
        c=op.get(name,{})
        rival=any(b['kind']!=k and b['kind']not in ('other','unknown')and b['confidence']>=75 and len(b['frames'])>=2 for b in found)
        if rival or (c and c['kind']not in ('unknown',k) and c['confidence']>=77 and c['views']>=2):
            decline(denied,name,'reclassified on local crops',found);continue
        if k=='tank' or (k!='duct'and not any(v['kind']==k and v['confidence']>=64 for v in found)and c.get('kind')!=k and ev.get('proposal',{}).get('confidence',0)<79):
            decline(denied,name,'no localized class support');continue
        try:
            gap=audit_contacts(o,g,.026);cl=clearance(o,g)
            need(cl>-.022,'host changed below equipment')
            ev.update(phase_prior=ev['phase'],phase='prior_geometry',quality='original_observation',max_contact_gap=gap,clearance=cl,local_checks=found)
            out.append(dict(o,candidate=name,priority=82+ev.get('proposal',{}).get('confidence',0)*.1))
        except ValueError as e:decline(denied,name,e)
    return out
def compete(objects,denied):
    from canopy4 import compatible
    chosen=[];physical=[]
    for o in sorted(objects,key=lambda z:-z['priority']):
        if o['kind']in WALL:chosen.append(o);continue
        p=body(o);need(p.is_valid and p.area>.002,'zero body area')
        match=next((a for a,prev in physical if conflict(p,prev,.009)and not compatible(o,a)),None)
        if match:
            decline(denied,o['candidate'],'footprint conflict',dict(winner=match['candidate'],kind=match['kind'],loser=o['kind'],score=o['priority']))
            continue
        physical.append((o,p));chosen.append(o)
    need(len({o['candidate']for o in chosen})==len(chosen),'duplicate proposal key')
    return chosen
def supplement(k):
    q=DATA/k;path=D/'reconsider'/k/'checked.json'
    if not path.exists():return None,[]
    data=load(path)
    need(data['key']==k and data['primary']==digest(q/'primary.json')and data['equipment']==digest(q/'equipment.json') and data['base_heat']==digest(q/'heating.json'),'unbound thermal reconsideration')
    frames={row['i']for row in load(q/'primary.json')['rows']}
    links=set()
    for check in data['checks']:
        name=check['observation']['key']
        need(re.fullmatch(r'ray[0-9]+',name) and set(check['ids'])<=frames and len(set(check['ids']))==len(check['ids']),'unbound reconsideration views')
        need(check['sha']==digest(path.parent/(name+'.png')),'check image drift')
        links.add((name,check['sha']))
    for o in data['extra']:
        need(o['kind']=='solar_thermal' and (o['candidate'],o['evidence']['appeal'])in links,'unbound equipment')
    return digest(path),data['extra']
def raw(k,visual=False):
    q=DATA/k;r=Roof(q);h=base(k);hot=stage(q)
    if hot['deck']:
        better=q/'court.json'
        need(better.exists(),'missing open terrace challenge')
        hot=load(better);ref=D/'roofstudy'/k
        need(hot['survey']==digest(ref/'outline.json')and hot['variants']==digest(ref/'alternates.json')and hot['crossings']==digest(ref/'crossings.json')and hot['key']==k,'roof evidence mismatch')
    deck=hot['deck']
    candidate=change(h,deck);g=Surface(candidate)
    denied=hot['denied'].copy()
    pv=panel_groups(q,g,denied)+collect_glass(r,g,denied)
    mech,votes=collect_machines(r,g,denied)
    old=carry(q,g,votes,denied)
    walls=compose(q,h,denied,True,visual)
    from gates4 import recover as alternate_shutters
    extra_walls,wall_notes=alternate_shutters(k,walls,denied,h)
    walls+=extra_walls
    _,extras=supplement(k)
    objects=compete(hot['models']+extras+pv+mech+old+walls,denied)
    for i,o in enumerate(objects):
        o['id']='F%04d'%(i+1);validate_object(o)
    return h,candidate,deck,objects,denied
def evaluate(q,host,objs):
    if not objs:return [],[],dict(),[]
    # The alternatives share a per-pixel group owner and the same visibility-dependent denominator.
    shallow=alternate(objs)
    cut,regions,dropped=cut_planes(host,objs)
    keys={n for o in regions for n in o['keys']}
    trim=[recess(o)if o['candidate'] in keys else o for o in objs]
    scenes=[make(host,objs),make(host,shallow)]
    if keys:scenes.append(make(cut,trim))
    bare=make(host,[])
    stats=Sums(len(objs),len(scenes)+1);frames=[]
    for row,C in primary(q):
        z=C['z'];depth,_=render(C,bare)
        projection=[render(C,t)for t in scenes]
        owner=projection[0][1].copy()
        for _,ids in projection[1:]:owner=np.where(owner<0,ids,owner)
        m=(owner>=0)&hits(z)
        if m.any():stats.add(owner[m],[err(d[m],z[m])for d in [depth]+[s[0]for s in projection]])
        frames.append([row['i'],int(m.sum())])
    out=[];verify={};variants=Counter()
    for i,o in enumerate(objs):
        options={1:('original',o)}
        if shallow[i]['evidence'].get('variant'):options[2]=(shallow[i]['evidence']['variant'],shallow[i])
        if o['candidate']in keys:options[3]=('trimmed_wall',trim[i])
        costs=stats.cost(i)
        def ranking(ix):
            r=stats.row(i,0,ix)
            return (int(demote(r)or equipment_risk(o,r)),round(costs[ix],5),ix)
        best=min(options,key=ranking)
        label,version=options[best];picked=copy.copy(version);score=stats.row(i,0,best)
        ok=not(demote(score) or equipment_risk(picked,score))
        picked.update(primary=score,choice=dict(cost={name:costs[ix]for ix,(name,_)in options.items()},selected=label,baseline=costs[0]),
            active=bool(ok),state='primary_regression'if not ok else ('limited_depth'if score['views']<2 or score['pixels']<100 else 'development'))
        if label=='trimmed_wall':verify[picked['candidate']]=(i,options)
        variants[label]+=1;out.append(picked)
    # A rejected neighbour must never leave an unfilled void or invalidate a surviving aperture.
    if verify:
        while True:
            todo=[o for o in out if o['active'] and o['choice']['selected']=='trimmed_wall']
            _,kept,_=cut_planes(host,todo);supported={k for p in kept for k in p['keys']}
            broken=[o for o in todo if o['candidate']not in supported]
            if not broken:break
            for o in broken:
                i,options=verify[o['candidate']];best=min([j for j in options if j!=3],key=lambda j:stats.cost(i)[j])
                label,version=options[best];score=stats.row(i,0,best)
                o['parts']=version['parts'];o['evidence']=version['evidence'];o['primary']=score;o['choice']['selected']=label
                o['choice']['trim_roll_back']='incompatible adjacent openings'
                o['active']=not (demote(score) or equipment_risk(o,score));o['state']='development'if o['active']else 'primary_regression'
    selected=[o for o in out if o['active']]
    _,cuts=apply_reveals(host,selected)
    return out,cuts,dict(primary_pixels=frames,attempted_reveals=len(keys),cut_exceptions=dropped,choices=variants),dropped
def plan(k,run,force=False):
    q=DATA/k;path=run/k/'plan.json';path.parent.mkdir(exist_ok=True,parents=True)
    with open(path.parent/'.lock','a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if path.exists()and not force:return
        need(inputs_available(q),'pending primary inputs')
        h,cap,d,objs,rejected=raw(k)
        picked,cuts,stats,_=evaluate(q,cap,objs)
        active=[o for o in picked if o['active']]
        n=sum(o['kind']=='solar_thermal'for o in active)
        if d and n<3:
            # The terrace itself depends on a repeated installation. No cut without that evidence.
            for o in picked:
                if o['kind']in ('solar_thermal','roof_beam'):o.update(active=False,state='unstable_terrace')
                elif o['active']and o.get('contacts'):
                    try:audit_contacts(o,Surface(h),.026)
                    except ValueError:o.update(active=False,state='support_changed')
            d=None;active=[o for o in picked if o['active']]
        mesh,cuts=final_host(h,d,active)
        for o in active:validate_object(o)
        seals={p.name:digest(p)for p in q.glob('*.json')}
        record=dict(key=k,formal=False,modeling_only=True,cohort=digest(R/'cohort.json'),inputs=seals,appeal=supplement(k)[0],deck=d,cuts=cuts,
             stats=stats,objects=picked,rejected=rejected,group_count=len(active),kinds=Counter(o['kind']for o in active),
             parts=sum(len(o['parts'])for o in active),mesh=dict(wall_faces=int(mesh['wall_count']),faces=len(mesh['f'])),created=now())
        write(path,record)
        if d or cuts:
            path0=path.parent/'visible_host.npz'
            with open(path0,'wb')as f:np.savez(f,v=mesh['v'],f=mesh['f'],mat=mesh['mat'],wall_count=int(mesh['wall_count']))
        print(now(),k,'done',len(picked),len(active),'cuts',sum(len(c['keys'])for c in cuts),record['kinds'],record['parts'])
def process(tag,keys):
    root=working(tag);pending=list(keys);failed=[];done=0
    while pending:
        n=0
        for k in pending[:]:
            if not inputs_available(DATA/k):continue
            try:
                plan(k,root);done+=1
            except Exception as exc:
                print(now(),k,'failed',exc,traceback.format_exc());failed.append(k)
            pending.remove(k);n+=1
        if not n and pending:
            if all((D/'logs'/(x+'.exit')).exists()for x in ('front','frontTail','volumes','repair')):
                print('incomplete',pending);failed+=pending;break
            time.sleep(9)
    print(now(),'complete',done,'failed',failed)
    need(not failed,'incomplete batch')
if __name__=='__main__':process(sys.argv[1],sys.argv[2:]or readlist())
