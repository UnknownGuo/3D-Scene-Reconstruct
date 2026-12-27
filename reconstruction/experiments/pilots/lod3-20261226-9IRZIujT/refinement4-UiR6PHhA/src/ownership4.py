"""Primary-only assembly, closest-host audit, cross-building duplicate suppression and global freeze."""
from decide4 import working,write,WALL,supplement
from project4 import *
from physical4 import Surface,body,vertices,clearance,audit_contacts
import traceback
def output(tag):
    need(re.fullmatch('[A-Za-z0-9_-]+',tag),'bad label')
    return D/'delivery'/tag
def check_inputs(k,a,cam):
    s,b=check_key(k);q=DATA/k
    need(a['cohort']==digest(R/'cohort.json')and a['key']==k and not a['formal']and a['modeling_only'],'case source '+k)
    need(a['inputs']=={p.name:digest(p)for p in q.glob('*.json')},'changed candidate inputs '+k)
    need(a.get('appeal')==supplement(k)[0],'thermal evidence mismatch '+k)
    original=load(q/'input_lock.json')
    for n,h in original['files'].items():need(digest(q/n)==h,'input drift '+k+'/'+n)
    info=load(q/'source.json')
    need(info['job']==digest(ROOT/'batch'/s/'job.json')and info['role']=='modeling','job')
    trusted=set(info['receipts'])
    for n in ('side_sources.json','rescan_inputs.json'):
        if (q/n).exists():trusted.update(load(q/n))
    book=load(q/'primary.json')
    need(digest(q/'input_lock.json')==book['source'],'wrong primary')
    primary_names=set()
    for row in book['rows']:
        n=row['name'];primary_names.add(n)
        need(row['source']==info['receipts'][n]and cam.index[n]==row['i']and digest(q/'primary'/row['file'])==row['sha'],'primary crop')
    need(primary_names==set(info['receipts']),'crop set')
    for n in trusted:need(views.get_role(n)=='primary'and cam.j['frames'][cam.index[n]]['role']=='modeling','unexpected view')
    eligible={cam.index[n]for n in trusted}
    for ob in a['objects']:
        validate_object(ob)
        ids=set(ob['evidence']['frame_ids'])
        need(ids<=eligible,'frame lineage %s %s %s'%(k,ob['candidate'],ids-eligible))
    identity=load(R/(s+'_hosts.json'))[k]
    need(identity['mesh']==digest(q/'base.npz')and identity['primary']==digest(q/'primary.json'),'base drift')
    return dict(eligible=len(trusted),primary=len(primary_names),used=len({i for o in a['objects'] if o['active']for i in o['evidence']['frame_ids']}),mesh=identity['mesh'])
def item(k,o):
    axis=o['kind'] in WALL
    xyz=np.vstack([vertices(p)for p in o['parts']])
    p=body(o) if not axis else sh.convex_hull(sh.multipoints(xyz[:,:2]))
    need(p.is_valid and p.area>0,'invalid body')
    return dict(ob=o,key=k,uid=k+'/'+o['id'],geom=p,area=p.area,z=[xyz[:,2].min(),xyz[:,2].max()],kind=o['kind'],wall=axis)
def overlapped(a,b):
    if a['wall']!=b['wall']:return None
    z=min(a['z'][1],b['z'][1])-max(a['z'][0],b['z'][0])
    intersection=sh.area(sh.intersection(a['geom'],b['geom']))
    if z<=.006 or intersection<=.0001:return None
    coverage=intersection/min(a['area'],b['area'])
    vertical=z/min(q['z'][1]-q['z'][0]for q in (a,b))
    return dict(area=intersection,height=z,share=coverage,height_share=vertical,
          collision=bool(coverage>.009 and not a['wall'] or coverage>.48 and vertical>.54 and a['wall']))
def dominance(obj):
    o=obj['ob'];p=o['primary'];ev=o['evidence']
    gain=0 if not p['pixels'] else min(.5,max(-.5,p['preMAE2']-p['postMAE2']))
    return (-float(o['priority'])-gain*17-min(6,len(set(ev['frame_ids'])))*.72,-p['pixels'],obj['uid'])
def decide(items):
    objects=sorted(items,key=dominance)
    tree=sh.STRtree([o['geom']for o in objects]);active=set();pairs=[];suppressed={}
    for i,t in enumerate(objects):
        wins=[]
        for j in sorted(tree.query(t['geom'],predicate='intersects')):
            if j not in active:continue
            other=objects[j];e=overlapped(t,other)
            if e:
                pairs.append(dict(a=other['uid'],b=t['uid'],same_building=other['key']==t['key'],**e))
                if e['collision']:wins.append(other)
        if not wins:active.add(i);continue
        winner=wins[0];suppressed[t['uid']]=winner['uid']
        t['ob'].update(active=False,state='owned_elsewhere'if winner['key']!=t['key']else'local_duplicate',winner=winner['uid'])
    return dict(tested=len(items),pairs=pairs,removed=suppressed)
def reassemble(k,record):
    keep=[o for o in record['objects']if o['active']]
    if record['deck']:need(sum(o['kind']=='solar_thermal'for o in keep)>=3,'lost bank '+k)
    model,holes=final_host(base(k),record['deck'],keep)
    expected={o['candidate']for o in keep if o['choice']['selected']=='trimmed_wall'}
    need({n for hole in holes for n in hole['keys']}==expected,'aperture ids')
    need(len(model['mat'])==len(model['f'])and np.isfinite(model['v']).all()and np.min(model['f'])>=0 and np.max(model['f'])<len(model['v']),'host topology')
    floor=Surface(model);contacts=[];gaps=[];minima=[]
    for o in keep:
        e=o['evidence']
        if o['kind'] in WALL or o['kind']=='glazed_roof':continue
        if o['kind']=='roof_beam':
            from canopy4 import support_ok
            support_ok(o,record['deck']);continue
        need(len(o.get('contacts',[]))>0,'no supports '+k+'/'+o['id'])
        tolerance=.026 if e.get('phase')=='prior_geometry'else .008
        gap=audit_contacts(o,floor,tolerance)
        low=clearance(o,floor,False)
        expected_min=-.022 if tolerance==.026 else dict(solar_thermal=-.016,pv_array=-.003).get(o['kind'],-.014)
        need(low>expected_min,'intersection '+k+' '+o['candidate']+' '+str(low))
        e.update(max_contact_gap=gap,clearance=low)
        gaps.append(gap);minima.append(low);contacts.extend(o['contacts'])
    if record['deck']:
        from porch4 import sun_fraction
        heaters=[o for o in keep if o['kind']=='solar_thermal']
        beams=[o for o in keep if o['kind']=='roof_beam']
        study=load(DATA/k/'court.json')
        need(study['survey']==digest(D/'roofstudy'/k/'outline.json')and study['variants']==digest(D/'roofstudy'/k/'alternates.json')and study['crossings']==digest(D/'roofstudy'/k/'crossings.json'),'platform evidence drift')
        record['court']=dict(previous=study['previous_sky'],assembled=sun_fraction(heaters,record['deck'],beams),overhead_members=len(beams),
             decision=study['decision'],previous_units=study['previous_units'],units=len(heaters),beam_failures=study['span_issues'])
    record.update(group_count=len(keep),parts=sum(len(o['parts'])for o in keep),kinds=Counter(o['kind']for o in keep),
        cuts=holes,quality=Counter(o['evidence'].get('quality','prior_aperture')for o in keep),mesh=dict(wall_faces=int(model['wall_count']),faces=len(model['f'])),
        support=dict(n=len(contacts),min_clearance=min(minima,default=None),max_gap=max(gaps,default=None)),status='candidate'if keep else 'host_only')
    return model
def save_host(p,model):
    p.parent.mkdir(parents=True,exist_ok=True)
    with open(p.with_suffix('.part'),'wb') as stream:
        np.savez(stream,v=model['v'],f=model['f'],mat=model['mat'],wall_count=model['wall_count'])
    p.with_suffix('.part').replace(p)
def process(tag,label,partial=False,stream=False):
    out=output(label);source=working(tag)
    need(not(out/'locked.json').exists(),'release already frozen')
    rows=readlist()
    if not partial and not stream:need(all((source/k/'plan.json').is_file()for k in rows),'incomplete cohort')
    sites=sorted({k.split('/')[0]for k in rows})
    keys={};results={};failures=[];status=Counter();kind=Counter()
    for site in sites:
        if stream:
            import time
            # Run against complete site batches only. Interrupted solves cannot publish a partial cohort.
            while not all((source/k/'plan.json').exists()for k in rows if k.startswith(site+'/')):
                if (D/'logs/confirmedStandard.exit').exists()and (D/'logs/webs.exit').exists():raise RuntimeError('Incomplete site '+site)
                time.sleep(8)
        cam=host(site);models={};volumes=[]
        for k in rows:
            if check_key(k)[0]!=site:continue
            plan=source/k/'plan.json'
            if not plan.exists():continue
            a=load(plan)
            try:
                evidence=check_inputs(k,a,cam)
                a['source_plan']=dict(tag=tag,sha=digest(plan),lineage=evidence)
                local=[item(k,o)for o in a['objects']if o['active']]
                models[k]=a;volumes.extend(local)
            except Exception as exc:print('input',k,exc,flush=True);failures.append([k,str(exc)])
        resolution=decide(volumes);results[site]=resolution
        for k,a in models.items():
            try:
                model=reassemble(k,a)
                if not partial:
                    dest=out/k;host_file=dest/'geometry.npz';save_host(host_file,model)
                    a['geometry']=digest(host_file);write(dest/'assembly.json',a)
                    keys[k]=dict(assembly=digest(dest/'assembly.json'),geometry=a['geometry'],status=a['status'],active=a['group_count'],parts=a['parts'])
                status[a['status']]+=1;kind.update(a['kinds'])
            except Exception as exc:print('final',k,exc,flush=True);failures.append([k,str(exc)])
        print(now(),site,len(models),'groups',len(volumes),'overlap pairs',len(resolution['pairs']),'removed',len(resolution['removed']),flush=True)
    print(now(),status,kind,'failures',len(failures))
    if partial:
        write(D/'docs'/('preflight_'+label+'.json'),dict(summary=status,ownership=results,errors=failures))
        return
    need(not failures and set(keys)==set(rows),'incomplete release')
    write(out/'ownership.json',results)
    plan_sources={p.name:digest(p)for p in (SOURCE/'src').glob('*.py')}
    write(out/'prelock.json',dict(source=tag,cohort=digest(R/'cohort.json'),keys=keys,kind=kind,status=status,plan_sources=plan_sources,ownership=digest(out/'ownership.json')))
    if (R/'tanks.json').exists():lock(label)
def lock(label):
    out=output(label);pre=load(out/'prelock.json')
    need(not(out/'locked.json').exists()and pre['cohort']==digest(R/'cohort.json')and pre['ownership']==digest(out/'ownership.json'),'prelock drift')
    keys=pre['keys'];kind=Counter(pre['kind']);status=Counter(pre['status']);tag=pre['source'];plan_sources=pre['plan_sources'];rows=readlist()
    need(len(keys)==len(rows),'coverage')
    for k,receipt in keys.items():
        need(receipt['assembly']==digest(out/k/'assembly.json')and receipt['geometry']==digest(out/k/'geometry.npz'),'output drift')
    need((R/'tanks.json').exists(),'upright review incomplete')
    tank=load(R/'tanks.json')
    if tank['consider']:need(kind['tank'] or (R/'tank_verdicts.json').exists(),'unresolved tank candidates')
    seal=dict(cohort=digest(R/'cohort.json'),source=tag,source_hashes=plan_sources,keys=keys,kinds=kind,status=status,
        ownership=digest(out/'ownership.json'),tank_checks=digest(R/'tanks.json'),modeling_only=True,formal=False,
        denominator=len(rows),primary_frozen=now(),evaluation_policy='All registered modeling review cameras after geometric freeze; report baseline, V3, deck and final on common change rays. Missing prediction costs 2 m. No sealed test.')
    write(out/'locked.json',seal)
    print('FROZEN',out,digest(out/'locked.json'))
def read_release(label):
    out=output(label);seal=load(out/'locked.json')
    need(seal['cohort']==digest(R/'cohort.json')and set(seal['keys'])==set(readlist())and seal['modeling_only']and not seal['formal'],'wrong release')
    need(seal['ownership']==digest(out/'ownership.json')and seal['tank_checks']==digest(R/'tanks.json'),'global checks changed')
    return out,seal
def read_assembly(out,seal,k):
    loc=out/k;row=seal['keys'][k]
    need(digest(loc/'assembly.json')==row['assembly']and digest(loc/'geometry.npz')==row['geometry'],'delivery drift')
    a=load(loc/'assembly.json');need(a['key']==k and a['geometry']==row['geometry'],'source mismatch')
    with np.load(loc/'geometry.npz')as f:g=dict(f)
    return a,g,[o for o in a['objects']if o['active']]
if __name__=='__main__':
    if sys.argv[1]=='lock':lock(sys.argv[2])
    else:process(sys.argv[1],sys.argv[2],'--partial'in sys.argv,'--stream'in sys.argv)
