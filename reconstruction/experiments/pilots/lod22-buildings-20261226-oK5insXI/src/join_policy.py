"""Compare collisions against the same full scene, never isolated bounding boxes only."""
from foundation import *
from audit import bundles,part,tris,clip_pairs
from meshcraft import solid,compact
import checks
from collections import defaultdict,Counter
def face(a,key):return a[key+'_v'],a[key+'_f']
def tri(m):return m[0][m[1]].astype(float)
def bound(t):return t.min((0,1)),t.max((0,1))
def overlap(a,b):return bool(np.all((a[0]<=b[1])&(b[0]<=a[1])))
def self_count(t):return len(checks.intersect(t,t,True)[0])
class Scene:
    def __init__(self,db,channel):
        meta,arr,views=db
        self.bodies={};self.static={};self.box={}
        gather=defaultdict(list)
        for name in views[channel]:
            r=meta[name]
            if r['cls']=='building':gather[r['parent_id']].append(tris(db,name))
            elif r['role'] in ('vehicle','ground','riser','visible_veg','water','column'):
                t=tris(db,name);self.static[name]=t;self.box[name]=bound(t)
        for k,ts in gather.items():self.put(k,np.vstack(ts))
    def put(self,k,t):
        self.bodies[k]=t;self.box[k]=bound(t)
    def contacts(self,k,t):
        box=bound(t);hits={}
        for n,b in self.box.items():
            if n==k or not overlap(box,b):continue
            other=self.bodies[n]if n in self.bodies else self.static[n]
            count=clip_pairs(t,other)
            if count:hits[n]=count
        return hits
def add_hits(prior,now):return {q:n-prior.get(q,0)for q,n in now.items()if n>prior.get(q,0)}
def layers(q,scope):
    l=[]
    for k,r in q.items():
        if r.get(scope):l.append(k)
    return l
def try_partition(c,score,db,typ,additional,cams):
    from registered import sample_views,old_parts,trial_parts
    from evaluate_scene import build_alternative
    root=Path('objects')/c['target'];d=root/'partition';d.mkdir(exist_ok=True)
    shutil.copyfile(root/'fit.json',d/'fit.json')
    rows=cams.rows(c)
    mesh,record=build_alternative(c,score,d,rows,cams,[sh.from_geojson(v)for v in additional.values()],typ=='same_boundary')
    record['neighbours']=list(additional)
    if mesh is not None:
        info=load(d/'proposal.json')
        models=dict(coarse=old_parts(db,c['target']),main=trial_parts(np.load(root/'geometry.npz')),boundary=mesh)
        result=sample_views(c,models,rows,d)
        raw=load(root/'views.json')['summary']
        need(all(result[role][k]==raw[role][k]for k in ['coarse','main']for role in result),'comparison denominator changed')
        valid=all(q['coarse']['n']>0 and q['coarse']['nonempty']>0 and q['boundary']['pct30']>=q['coarse']['pct30'] for q in result.values())
        record['depth']=result
        if valid and record['score_delta']['review']>=0 and info['intersection_direct_road']==0:
            record['status']='retested'
        else:record['status']='camera_guard'
    save(d/'result.json',record)
    return record
def choose(db,inv,review,fit):
    need(set(inv)==set(review)==set(fit),'inventory disagreement')
    previews=Scene(db,0);radio=Scene(db,1);r={}
    from copy import copy
    original=copy(previews)
    original.bodies=previews.bodies.copy();original.box=previews.box.copy()
    recovery=load('adaptive.json')
    for k,c in inv.items():
        delta=review[k];score=fit[k];root=Path('objects')/k
        need(delta==load(root/'review.json') and score==load(root/'fit_report.json'),'incomplete receipt')
        item=r[k]=dict(main=False,alt=None,kind=c['category'],mesh=score['mesh_complete'],main_requested=delta['action'],
             alt_requested=delta['alt'],reasons=delta['reasons'],issues=delta['issues'],assembly=[],pilot=c['pilot'])
        if k in recovery:
            record=recovery[k]
            need(record==load(root/'adjacent.json')and not record['em'],'incomplete local retry')
            item['secondary_reasons']=record['reasons']
            if record['allowed']:
                need(not delta['alt'] and not record['reasons'] and not record['candidate_contact'] and record['source']=='inferred','secondary isolation')
                item['alt_requested']='adjacent'
        if delta['action']!='replace':continue
        need(not delta['reasons']and not delta['issues'] and score['screen_pass'] and c['registered']and score['mesh_complete'],'promotion policy')
        a=np.load(root/'geometry.npz')
        new={};status={}
        for s,group in [('wall',previews),('core',radio)]:
            wall=face(a,s);roof=face(a,'roof');solid(wall,roof)
            t=new[s]=np.vstack([tri(wall),tri(roof)])
            before=group.contacts(k,group.bodies[k]);after=group.contacts(k,t);inc=add_hits(before,after)
            own=self_count(t)
            status[s]=dict(before=before,after=after,added=inc,self=own)
            if own or inc:item['assembly'].append('new_'+s+'_conflict')
        item['contacts_main']=status
        if not item['assembly']:
            previews.put(k,new['wall']);radio.put(k,new['core']);item['main']=True
    # Candidate priority is deterministic. The fixed pilot comparisons are registered
    # before unregistered transfers. Every later proposal checks all earlier overlays.
    keys=sorted(inv,key=lambda k:(not bool(inv[k]['pilot']),k))
    additional={};cams=None
    for k in keys:
        item=r[k];typ=item['alt_requested']
        if not typ:continue
        root=Path('objects')/k
        if item['issues']:
            item['assembly'].append('no_candidate_after_partial_fit');continue
        if typ=='modules':
            if not item['main']:item['assembly'].append('module_base_not_admitted');continue
            a=np.load(root/'geometry.npz');extra=tri(face(a,'extra'));orig=previews.bodies[k]
            t=np.vstack([orig,extra]);own=self_count(extra)+clip_pairs(orig,extra)
            hits=previews.contacts(k,extra)
            # Existing lower conflicts do not become module contacts.
            prior=previews.contacts(k,orig)
        else:
            need(typ in ('boundary','same_boundary','adjacent'),'unsupported overlay')
            a=np.load(root/'adaptive/geometry.npz') if typ=='adjacent' else np.load(root/('proposal.npz'if typ=='boundary'else 'geometry.npz'))
            if typ=='boundary':
                p=load(root/'proposal.json')
                need(p['source']=='inferred' and not p['em'] and p['intersection_direct_road']==0,'road crossing')
            roof=face(a,'roof');wall=face(a,'wall');solid(wall,roof)
            t=np.vstack([tri(wall),tri(roof)])
            own=self_count(t);hits=previews.contacts(k,t);prior=previews.contacts(k,previews.bodies[k])
        item['contacts_alt']=dict(before=prior,candidate=hits,self=own)
        if hits and typ in ('boundary','same_boundary') and not own:
            from registered import Cameras
            if cams is None:cams=Cameras()
            area=sh.from_geojson(inv[k]['roof'])
            local={q:p for q,p in additional.items() if area.distance(sh.from_geojson(p))<5 or q in hits}
            rec=try_partition(inv[k],fit[k],db,typ,local,cams)
            item['retry']=rec['status']
            if rec['status']=='retested':
                a=np.load(root/'partition'/'proposal.npz')
                roof=face(a,'roof');wall=face(a,'wall');solid(wall,roof)
                t=np.vstack([tri(wall),tri(roof)])
                own=self_count(t);hits=previews.contacts(k,t)
                item['contacts_retry']=dict(candidate=hits,self=own)
                if not hits and not own:
                    typ='boundary';item['repartitioned']=True
            print(k,'PARTITION',rec['status'],hits,flush=True)
            if hits and not own and typ=='same_boundary':
                from partition_precision import retest
                initial=original.contacts(k,original.bodies[k])
                item['original_contacts']=initial
                repaired,record=retest(inv[k],inv,db,previews,cams,{**initial,**prior,**hits})
                item['precision_result']=record['status']
                print(k,'SEAM',record['status'],record['trials'],flush=True)
                if repaired is not None:
                    t=repaired;hits=previews.contacts(k,t);own=self_count(t)
                    need(not hits and not own and record['status']=='verified','precision retest')
                    item.update(precision_repair=True,contacts_final=dict(candidate=hits,self=own),
                        seam_max_m=record['max_hausdorff_m'],seam_changed_m2=record['area_changed'])
        if hits or own:
            item['assembly'].append('candidate_collision')
            continue
        previews.put(k,t);item['alt']=typ
        if typ=='boundary':
            path=root/'partition' if item.get('repartitioned') else root
            additional[k]=load(path/'proposal.json')['roof']
    if cams is not None:
        h=load('consumed.json')
        for n,v in cams.receipts.items():h.setdefault(n,{}).update(v)
        save('consumed.json',h)
    print('MAIN',layers(r,'main'),'OPTIONAL',Counter(u['alt']for u in r.values()),'guarded',[(k,u['assembly'])for k,u in r.items()if u['assembly']],flush=True)
    return r
if __name__=='__main__':
    s=load('scene.json')
    db=bundles(src(s['coarse']))
    out=choose(db,load('inventory.json'),load('review.json'),load('transfer.json'))
    save('join.json',out)
