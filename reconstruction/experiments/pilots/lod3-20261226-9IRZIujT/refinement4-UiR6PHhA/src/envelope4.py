"""Freeze the optional perimeter and rigid-facade candidate on top of the verified detailed release.
No changes to the parent assembly, no access to photo comparison scores.
"""
from registry4 import *
from ownership4 import read_release,read_assembly,output,write
from project4 import validate_object
from physical4 import vertices
from bay_mount4 import interval_poly
from partcheck4 import Hull
import copy,shutil
import shapely as sh
def names(parent='detailed'):
    return {'copings':D/'perimeter'/parent/'proposals.json','frames':D/'bays'/parent/'resolved.json'}
def sources():
    files=['parapet4','perimeter_cameras4','perimeter_fit4','coping_depth4','coping4','bay_study4','bay_grid4','bay_fit4','bay_mount4','brackets4','bay_pose4','envelope4']
    return {n:digest(SOURCE/'src'/(n+'.py'))for n in files}
def linked(parent):
    src,seal=read_release(parent)
    stamp=load(src/'verified.json')
    book=names(parent);cap,bays=[load(x)for x in book.values()]
    need(stamp['lock']==digest(src/'locked.json')==cap['source']==bays['source'] and not stamp['formal'],'parent binding')
    need(bays['coping']==digest(book['copings']),'joint decision order')
    p=book['copings'].parent;f=book['frames'].parent
    first=load(p/'crowns.json')['fit']
    routes=[(p,'proposals','input','crowns'),(p,'crowns','source',first+'_index'),(p,first+'_index','src','strips_index'),
            (p,'strips_index','source','survey'),(f,'resolved','alternate','seated'),(f,'seated','previous','proposals'),
            (f,'proposals','input','edges'),(f,'edges','index','index')]
    for folder,p1,field,p2 in routes:need(load(folder/(p1+'.json'))[field]==digest(folder/(p2+'.json')),'detached '+p1)
    code=sources()
    for folder,records in [(p,{'survey':'parapet4','strips_index':'perimeter_cameras4',first+'_index':'perimeter_fit4','crowns':'coping_depth4','proposals':'coping4'}),
                           (f,{'index':'bay_grid4','edges':'bay_fit4','proposals':'bay_mount4','seated':'brackets4','resolved':'bay_pose4'})]:
        for fname,script in records.items():need(load(folder/(fname+'.json'))['code']==code[script],'source binding '+script)
    for subset in (cap,bays):need(set(subset['rows'])<=set(seal['keys']),'unregistered key')
    return src,seal,stamp,cap,bays,code
def member(k,entry,cap,bays):
    additions=[]
    for side in (cap,bays):
        if k not in side['rows']:continue
        r=side['rows'][k];need(r.get('parent',r.get('base'))==entry['assembly'],'wrong assembly')
        additions+=r['objs']
    return additions
def freeze(parent,label):
    src,seal,stamp,cap,bays,code=linked(parent)
    out=output(label)
    need(out!=src and not(out/'locked.json').exists(),'label conflict')
    out.mkdir(exist_ok=True,parents=True)
    shutil.copyfile(src/'ownership.json',out/'ownership.json')
    result=copy.deepcopy(seal)
    stats=Counter();classes=Counter();rows={};by_stage=Counter()
    previous=defaultdict(list)
    for k,entry in seal['keys'].items():
        add=member(k,entry,cap,bays);dest=out/k;dest.mkdir(exist_ok=True,parents=True)
        need(digest(src/k/'assembly.json')==entry['assembly']and digest(src/k/'geometry.npz')==entry['geometry'],'modified assembly')
        if add:
            m=load(src/k/'assembly.json')
            need(len({o['id']for o in m['objects']+add})==len(m['objects'])+len(add),'non-unique group id')
            for o in add:
                validate_object(o)
                need(o['source']==o['evidence']['source']=='inferred' and all(Hull(v).closed for v in o['parts']),'source or closedness')
                poly=interval_poly(o)
                for other,prior in previous[k.split('/')[0]]:
                    if other==k:continue
                    if poly['lo']>prior['hi']+.03 or prior['lo']>poly['hi']+.03:continue
                    need(poly['foot'].distance(prior['foot'])>.03,'neighbor overlap')
                previous[k.split('/')[0]].append((k,poly))
                classes[o['kind']]+=1;by_stage[o['choice']['selected']]+=1
            n=sum(len(o['parts'])for o in add);stats.update(groups=len(add),parts=n,changed=1,new_buildings=int(not m['group_count']))
            rows[k]=[dict(id=o['id'],kind=o['kind'],parts=len(o['parts']),frames=o['evidence']['frame_ids'],mode=o['choice']['selected'])for o in add]
            m.update(envelope=dict(parent=entry['assembly'],groups=len(add),parts=n),parts=m['parts']+n,objects=m['objects']+add,
                     group_count=m['group_count']+len(add),status='candidate')
            m.update(kinds=Counter(o['kind']for o in m['objects']if o['active']),quality=dict(Counter(m['quality'])+Counter(primary_views_and_host=len(add))))
            write(dest/'assembly.json',m)
            result['keys'][k].update(assembly=digest(dest/'assembly.json'),active=m['group_count'],parts=m['parts'],status=m['status'])
            print(k,'+',len(add),'parts',n,flush=True)
        else:shutil.copyfile(src/k/'assembly.json',dest/'assembly.json')
        shutil.copyfile(src/k/'geometry.npz',dest/'geometry.npz')
        need(digest(dest/'assembly.json')==result['keys'][k]['assembly']and digest(dest/'geometry.npz')==entry['geometry'],'output mismatch')
    stats.update(covered=sum(bool(r['active'])for r in result['keys'].values()),total_groups=sum(r['active']for r in result['keys'].values()),
                 total_parts=sum(r['parts']for r in result['keys'].values()))
    need(stats['groups']==cap['counts'].get('groups',0)+bays['counts'].get('groups',0),'group inventory')
    p=names(parent)['copings'].parent;f=names(parent)['frames'].parent
    edges=load(p/'survey.json')['counts'];strips=load(p/'strips_index.json')['stats']
    front=load(f/'index.json');trials=load(f/'edges.json')['summary']
    need(sum(cap['declined'].values())+cap['counts'].get('groups',0)==strips.get('rails',0) and
         sum(bays['declined'].values())+bays['counts'].get('groups',0)==trials['candidates'],'incomplete denominator')
    ledger=dict(parent=stamp['lock'],files={n:digest(x)for n,x in names(parent).items()},code=code,summary=stats,classes=classes,
                modes=by_stage,accepted=rows,perimeter=dict(scanned=edges,projected=strips,rejected=cap['declined']),
                bays=dict(scanned=front['counts'],omitted=front['tally'],projected=trials,retries=bays['retry_stats'],rejected=bays['declined']),
                formal=False,modeling_only=True)
    write(out/'envelope.json',ledger)
    result.update(kinds=Counter(seal['kinds'])+classes,status=Counter(v['status']for v in result['keys'].values()),
        envelope_parent=stamp['lock'],envelope_data=digest(out/'envelope.json'),exterior=stats,envelope_at=now(),
        evaluation_policy='Auxiliary closed exterior details, fixed before paired modeling diagnostics. Earlier primary scores remain untouched.')
    write(out/'locked.json',result)
    print('EXTERIOR FROZEN',stats,classes,by_stage,flush=True)
if __name__=='__main__':freeze(*sys.argv[1:3])
