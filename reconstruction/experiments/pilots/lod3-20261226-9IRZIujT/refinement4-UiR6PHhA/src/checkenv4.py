"""Verify the sealed exterior experiment. Replay the precise primary camera charts that support each retained part.
Preserve the full earlier shells, including every prior rejection. No feedback from comparison cameras.
"""
from envelope4 import *
from audit4 import verify_file
from checkextra4 import geometry
from coping4 import signed_profile
from physical4 import Surface
from perimeter_cameras4 import chart,measure
from perimeter_fit4 import solve
from coping_depth4 import crest_support
from brackets4 import check_blocks,local_surface,convert
from bay_grid4 import chart as facade_points,sample
from bay_fit4 import fit_set
from lowmesh4 import footprint
import numpy as np
import json
def identical(a,b):
    def normalize(v):
        if isinstance(v,(np.ndarray,np.generic)):return v.tolist()
        raise TypeError(type(v))
    return json.loads(json.dumps(a,allow_nan=False,default=normalize))==b
def canon(k):
    return k.split('/')[0]
def guard(ref,tag,shrink,src,ledger):
    need(ledger['parent']==tag['lock']==shrink['envelope_parent']and not ledger['formal']and ledger['modeling_only'],'foreign stamp')
    need(ledger['files']=={n:digest(x)for n,x in names(src).items()}and ledger['code']==sources(),'unbound inputs')
    need(set(ref['keys'])==set(shrink['keys']),'denominator change')
def top_evidence(k,base,kinds,h1,folder,fits,crowns):
    raw=load(folder/'scan.json');photos=load(folder/'strips.json')
    q=DATA/k;book=load(q/'primary.json');allowed=load(q/'source.json');use={};checks=[]
    need(allowed['role']=='modeling'and allowed['binding']['modeling_only'] and base['inputs']['source.json']==digest(q/'source.json') and
         book['source']==digest(q/'input_lock.json')and base['inputs']['primary.json']==digest(q/'primary.json'),'source view registry')
    need(photos['source']==digest(folder/'scan.json')and fits['manifest']==digest(folder/'strips.json'),'chart link')
    lookup={row['i']:row for row in book['rows']}
    for o in kinds:
        meta=o['evidence'];seq=meta['sequence']
        i=next(j for j,c in enumerate(photos['records'])if c['seq']==seq)
        roi=photos['records'][i];record=raw['rows'][seq];source=meta['source_hashes']
        need(roi['sha']==source['pixels']==digest(folder/roi['file']) and source['strips']==fits['manifest']and
             source['segment']==photos['source']and source['fit']==crowns['measurements'],'perimeter profile source')
        mm=fits['rails'][i];p=crowns['profiles'][i]
        frames,depth=signed_profile(mm,p,photos)
        need(frames==meta['frame_ids']and depth==meta['depth_frames'],'missing profile rays')
        grid,origin,step=chart(record)
        need(identical(origin,roi['offset'])and identical(step,roi['step']),'rectification change')
        with np.load(folder/roi['file'])as z:pack=dict(z)
        for j,c in enumerate(photos['views']):
            fid=c['i'];e=lookup[fid]
            n=e['name'];need(views.get_role(n)=='primary' and allowed['receipts'][n]==e['source'] and c['sha']==e['sha'],'non-primary observation')
            if fid not in use:
                file=q/'primary'/e['file'];need(digest(file)==e['sha'],'crop hash')
                with np.load(file)as z:use[fid]=dict(z)
            eye,pixels,ok,cloud=measure(use[fid],record,grid)
            need(np.array_equal(eye,pack['eye'][j])and np.array_equal(pixels,pack['pixels'][j])and np.array_equal(ok,pack['valid'][j]),'perimeter re-projection drift')
            old=pack['points'][pack['points'][:,3]==j,:3]
            need(np.array_equal(cloud,old),'MVS local drift')
        result=solve(folder,photos,record,roi)
        need(identical(result,mm),'upper photometric fit')
        top=crest_support(record,mm,roi,pack);top['sequence']=seq
        need(identical(top,p),'upper depth fit')
        report=geometry(o,h1)
        checks.append(dict(id=o['id'],kind=o['kind'],charts=len(photos['views']),inliers=frames,depth=depth,**report))
    return checks
def wall_evidence(k,base,wall,objects,folder,cam,bays):
    q=DATA/k;approved=load(q/'side_sources.json');c=load(folder/'coverage.json')
    need(digest(q/'side_sources.json')==base['inputs']['side_sources.json']and base['modeling_only']and not base['formal'],'facade identity')
    rows=[]
    for o in objects:
        ev=o['evidence'];uid=ev['candidate'];a=c['choices'][uid]
        if 'correction'in ev:
            choice=bays['retries'][k][uid]
            need(a['sha']==ev['previous_crop']and choice['chosen']['fit']==ev['correction'],'unregistered reconsideration')
            a=choice['chosen'];record=choice['selection']
        else:record=load(folder.parents[1]/'edges.json')['rows'][k]['items'][uid]
        need(ev['camera_manifest']==digest(folder/'coverage.json') and ev['crop_source']==a['sha']==digest(folder/a['file']),'facade capture identity')
        pts=facade_points(a)
        with np.load(folder/a['file'])as data:f=dict(data)
        for j,t in enumerate(a['views']):
            n=t['name'];ix=t['i']
            need(views.get_role(n)=='primary'and cam.index[n]==ix and cam.j['frames'][ix]['role']=='modeling'and
                 approved[n]==t['source']and 'depth'in approved[n]and 'image'in approved[n],'camera is not an authorized facade source')
            rgb,valid,depth=sample(cam,n,pts,approved)
            need(np.array_equal(f['rgb'][j],rgb)and np.array_equal(f['valid'][j],valid)and
                 np.array_equal(f['dz'][j],depth,equal_nan=True),'facade ray drift')
        current=fit_set(a,f);need(identical(current,record)and record['frame_ids']==ev['frame_ids'],'contour vote')
        local=convert(o,a,inverse=True);sensor=local_surface(wall,np.array(a['origin']),np.asarray(a['axes']))
        report=check_blocks(local,sensor)if o['choice']['selected']=='brackets'else geometry(local,sensor)
        rows.append(dict(id=o['id'],kind=o['kind'],charts=len(a['views']),inliers=ev['frame_ids'],depth=ev['frame_ids'],**report))
    return rows

def audit(parent='detailed',label='envelope',files=True):
    src,seal,stamp,cap,bays,code=linked(parent)
    out,lock=read_release(label);ledger=load(out/'envelope.json')
    need(digest(out/'envelope.json')==lock['envelope_data'],'exterior release binding')
    guard(seal,stamp,lock,parent,ledger)
    identity=digest(out/'locked.json');grid=D/'perimeter'/parent;frame=D/'bays'/parent
    book=load(grid/'crowns.json');results={};receipts=[];tally=Counter();kinds=Counter();modes=Counter()
    fields={'objects','status','parts','kinds','quality','group_count','envelope'}
    for s in sorted({canon(k)for k in lock['keys']}):
        group=[k for k in lock['keys'] if canon(k)==s];cam=None
        for k in group:
            entry=lock['keys'][k];old=seal['keys'][k]
            add=member(k,old,cap,bays)
            need(entry['geometry']==old['geometry']==digest(src/k/'geometry.npz')==digest(out/k/'geometry.npz')and
                 old['assembly']==digest(src/k/'assembly.json') and entry['assembly']==digest(out/k/'assembly.json'),'parent or child file drift')
            if files:receipts.append(verify_file(out/k/'Building.blend',lock,identity,[k]))
            tally.update(total_parts=entry['parts'],total_groups=entry['active'],covered=int(bool(entry['active'])))
            if not add:
                need(old==entry and k not in ledger['accepted'],'unexpected change')
                continue
            m,g,objects=read_assembly(out,lock,k);prev=load(src/k/'assembly.json')
            need({a:b for a,b in m.items()if a not in fields}=={a:b for a,b in prev.items()if a not in fields},'unrelated change')
            need(m['objects']==prev['objects']+add and len({o['id']for o in m['objects']})==len(m['objects']),'edited or duplicated object')
            need(entry['parts']==m['parts']==sum(len(o['parts'])for o in objects)and entry['active']==m['group_count']==len(objects)
                 and m['kinds']==Counter(o['kind']for o in objects)and m['status']==entry['status']=='candidate','count mismatch')
            n=sum(len(o['parts'])for o in add)
            need(m['envelope']==dict(parent=old['assembly'],groups=len(add),parts=n)and m['quality']==Counter(prev['quality'])+Counter(primary_views_and_host=len(add)),'source linkage')
            expected=[]
            for o in add:
                validate_object(o);ev=o['evidence']
                need(o['active']and o['source']==ev['source']=='inferred'and len(set(ev['frame_ids']))>=2,'unsupported evidence')
                expected.append(dict(id=o['id'],kind=o['kind'],parts=len(o['parts']),frames=ev['frame_ids'],mode=o['choice']['selected']))
                kinds[o['kind']]+=1;modes[o['choice']['selected']]+=1
            need(expected==ledger['accepted'][k],'entry mismatch')
            roofs=[u for u in add if u['id'].startswith('P')];walls=[u for u in add if u['id'].startswith('J')]
            rows=[];print(now(),k,len(roofs),len(walls),flush=True)
            if roofs:
                rows+=top_evidence(k,m,roofs,Surface(g),grid/k,load(grid/k/(book['fit']+'.json')),book['rows'][k])
            if walls:
                if cam is None:cam=host(s)
                rows+=wall_evidence(k,m,g,walls,frame/k,cam,bays)
            need([o['id']for o in rows]==[o['id']for o in add]and sum(o['parts']for o in rows)==n,'unaccounted part')
            results[k]=rows
            tally.update(groups=len(add),parts=n,changed=1,new_buildings=int(not old['active']))
        if files:receipts.append(verify_file(out/s/'Scene.blend',lock,identity,group))
    need(set(results)==set(ledger['accepted'])and ledger['summary']==tally==lock['exterior']and
        kinds==ledger['classes'] and modes==ledger['modes'] and Counter(seal['kinds'])+kinds==lock['kinds'],'overall statistics drift')
    allrows=[r for rr in results.values()for r in rr]
    cert=dict(lock=identity,source=stamp['lock'],summary=ledger['summary'],classes=kinds,modes=modes,files=len(receipts),
        max_part_io_m=max((r['max_part_io_m']for r in receipts),default=None),max_seat_gap_m=max((r['seat_gap_m']for r in allrows),default=None),
        charts=sum(r['charts']for r in allrows),inliers=sum(len(r['inliers'])for r in allrows),rows=results,primary_only=True,formal=False)
    write(out/('verified.json' if files else'contacts.json'),cert)
    print('EXTERIOR VERIFIED',tally,cert['charts'],cert['inliers'],cert['max_seat_gap_m'],len(receipts),flush=True)
if __name__=='__main__':audit(sys.argv[1],sys.argv[2],'--no-files'not in sys.argv)
