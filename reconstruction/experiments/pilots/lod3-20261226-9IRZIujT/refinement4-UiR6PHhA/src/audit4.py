"""Offline re-verification of the locked development release, all inputs, scores, geometry, Blender receipts and display media."""
from aggregate4 import *
from ownership4 import check_inputs
from machinery4 import volume_decisions
from PIL import Image
from pathlib import Path
import os,sys,json
def embedded(report):
    t=report.read_text(encoding='utf-8');key='<script id="dataset" type="application/json">'
    need(t.count(key)==1,'offline reports')
    return json.loads(t.split(key,1)[1].split('</script>',1)[0])
def verify_file(p,seal,tag,keys):
    ack=load(p.with_suffix('.receipt.json'));proof=load(p.with_suffix('.verified.json'))
    need(ack['lock']==tag and ack['sha']==digest(p)==proof['sha']and proof['keys']==keys,'file binding '+str(p))
    need(proof['groups']==sum(seal['keys'][k]['active']for k in keys)and proof['parts']==sum(seal['keys'][k]['parts']for k in keys),'counts '+str(p))
    need(proof['registered']and proof['independent_meshes']and not proof['formal']and max(proof['max_part_io_m'],proof['max_host_io_m'])<.00024,'Blender geometry '+str(p))
    return proof
def check(label,deep=True,with_page=True):
    out,seal=read_release(label);tag=digest(out/'locked.json');keys=list(seal['keys'])
    rows=readlist();cases=Counter(o['tag'] for o in rows.values())
    need(len(keys)==len(set(keys))==len(rows)==180 and sorted(cases.values())==[9,171],'registration denominator')
    sites=sorted({k.split('/')[0]for k in keys})
    summary=load(D/'review'/label/'summary.json');global_m=summary['summary'];need(summary['release']==tag,'stale score')
    filled={(o['key'],o['index'])for o in load(R/'volume_retries.json')}
    typed=load(R/'answers_audit.json');need(not typed['extra']and sum(typed['rows'].values())==1107,'visual indexing')
    for q,idf,idx,n in typed['unanswered']:
        k='/'.join(q.split('/')[-2:]);need((k,idx)in filled and idx in volume_decisions(DATA/k),'unresolved classification '+k+idf)
    t=load(R/'tanks.json')
    need(t['missing']==0 and not t['consider']and t['total']==len(t['records'])==249,'upright coverage changed')
    for k,records in t['sources'].items():
        for fn,sha in records.items():need(digest(D/'round'/k/fn)==sha,'upright inputs')
    book={};status=Counter();stack=Counter();classes=Counter();fresh=Counter();sites_seen=Counter()
    def image_ok(p,h,shape=None):
        need(p.suffix=='.webp'and p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(D/'report'),'bad media path')
        need(digest(p)==h,'display drift '+str(p))
        name=p.relative_to(D/'report').as_posix();need(name not in book,'duplicate '+name)
        if shape or deep:
            with Image.open(p)as im:
                need(im.format=='WEBP'and (not shape or im.size==shape)and im.width>0 and im.height>0,'picture size '+str(p))
                if deep:im.load()
        book[name]=h
    if with_page:
        page=embedded(D/'report/index.html')
        need(page['release']==tag and len(page['rows'])==180,'wrong page')
        catalog={x['key']:x for x in page['rows']};need(set(catalog)==set(keys),'incomplete HTML')
    for s in sites:
        cam=host(s);subset=[k for k in keys if k.split('/')[0]==s]
        ref=verify_file(out/s/'Scene.blend',seal,tag,subset);stack['scene']+=1
        kindsite=Counter()
        for k in subset:
            record,mesh,objs=read_assembly(out,seal,k);n=len(objs);count=sum(len(o['parts'])for o in objs)
            verify=verify_file(out/k/'Building.blend',seal,tag,[k])
            need(verify['groups']==n==record['group_count']and verify['parts']==count==record['parts'],'missing components')
            ids=[o['id']for o in objs]
            need(len(set(ids))==len(ids),'repeated component id')
            if deep:need(check_inputs(k,record,cam)==record['source_plan']['lineage'],'input drift')
            need(record['source_plan']['sha']==digest(D/'runs'/seal['source']/k/'plan.json'),'source plan changed '+k)
            need(Counter(o['kind']for o in objs)==verify['kinds']==record['kinds'],'class ledger '+k)
            for o in objs:validate_object(o)
            need({e for c in record['cuts']for e in c['keys']}=={o['candidate']for o in objs if o['choice']['selected']=='trimmed_wall'},'holes and frames disagree')
            need(all(abs(c['before']-c['after']-c['area'])<=.0001 for c in record['cuts']),'surface area conservation')
            if not n:
                origin=base(k)
                for field in ('f','mat','v'):need(np.array_equal(mesh[field],origin[field]),'changed empty host')
            status[record['status']]+=1;classes.update(record['kinds']);kindsite.update(record['kinds'])
            stack.update(dict(groups=n,parts=count,buildings=1,contacts=record['support']['n'],holes=sum(len(q['keys'])for q in record['cuts'])))
            review_path=locations(label,k)/'assessment.json';m=load(review_path);atr=load(locations(label,k)/'attribution.json')
            need(m['release']==tag and m['methods']==list(METHODS)and not m['formal']and atr['measurement']==digest(review_path),'result identity')
            need([o['id']for o in m['per_object']]==ids and m['count4']==n and m['count3']==len(old_assembly(k)),'candidate comparison')
            e=load(DATA/k/'source.json');views0={i['i'] for i in e['framebook']if i['role']=='review'}
            need(views0=={r['i']for r in m['views']}and len(views0)==m['nviews']==len(m['views']),'missing review')
            for r in m['views']:
                entry=cam.j['frames'][r['i']];need(entry['role']=='modeling'and entry['name']==r['name']and views.get_role(entry['name'])=='review'and cam.j['files'][entry['depth']]==r['depth'],'review receipt')
            for i,b in enumerate(BINS):need(sum(f['pixels'][i]for f in m['views'])==m['metrics'][b]['pixels'],'inconsistent denominator')
            need(sum(v['measure']['pixels']for v in m['per_object'])==m['metrics']['visible_now']['pixels'],'object pixel accounting')
            stack.update(dict(review=len(views0),pixels=m['metrics']['union']['pixels']))
            need(atr['pixels']==m['metrics']['union']['pixels'],'different evidence')
            dst=asset(k);v=load(dst/'views.json');orbit=load(dst/'orbit.json');sheets=load(dst/'units/units.json')
            extra=load(dst/'units/additional.json');need(extra['initial']==digest(dst/'units/units.json')and extra['key']==k,'side photo lineage')
            stamp=seal['keys'][k]['assembly'];need(v['decision']==orbit['sha']==sheets['assembly']==stamp and v['focus']==orbit['ids'],'figure registration')
            need([item['id']for item in sheets['rows']]==ids and len(sheets['files'])==n,'part sheet registration')
            need(set(['host.webp','v3.webp','v4.webp','plan.webp','top.webp','card.webp'])<=set(v['media']),'missing views')
            need(not n or set(['detail.webp','isolated.webp','opposite.webp'])<=set(v['media']),'missing local closeups')
            for group in (v['media'],m['media']):
                for fn,h in group.items():image_ok(dst/fn,h)
            if atr['image']:
                need(atr['frame']in views0 and atr['pixels']==sum(atr['change'].values())==sum(t['pixels']for t in atr['by_kind'].values()),'residual partition')
                image_ok(dst/'residual.webp',atr['image'])
            need(len(orbit['sets'])==1+int(bool(n)),'missing turntable')
            for vr in orbit['sets']:
                need(vr['frames']==16 and vr['min_foreground']>0,'empty view')
                image_ok(dst/vr['file'],vr['sha'],tuple(4*m for m in vr['frame']));stack['angles']+=16
            for ledger in [sheets['files'],extra['files']]:
                for file,h in ledger.items():image_ok(dst/'units'/file,h,(1240,236))
            for item in sheets['rows']:
                refs=item['photos']+extra['extras'].get(item['id'],[])
                cited=[o['i']for o in refs if 'i'in o]
                need(0<len(refs)<=3 and len(set(cited))==len(cited),'duplicate photos')
                for ix in cited:
                    fr=cam.j['frames'][ix];need(fr['role']=='modeling' and views.get_role(fr['name'])=='primary','not a primary photo')
                stack['unit_photos']+=len(refs)
            if with_page:
                r=catalog[k];need([o['id']for o in r['details']]==ids and r['parts']==count and r['groups']==n and r['review']==len(views0)and r['measure']['pixels']==atr['pixels'],'page differs '+k)
                need(r['objects']==record['kinds']and r['old_objects']==m['old_kinds']and r['effect']==change_class(m['metrics']['union']),'HTML summary')
                for o,t0 in zip(r['details'],sheets['rows']):
                    need(o['shots']==t0['photos']+extra['extras'].get(o['id'],[]),'HTML evidence list')
        need(kindsite==ref['kinds'],'merged site differs')
        print(now(),'OK',s,len(subset),'assemblies',sum(kindsite.values()),flush=True)
    need(classes==seal['kinds']==global_m['objects']and status==seal['status'],'aggregates')
    for name in ['groups','parts','review','holes','contacts']:need(stack[name]==global_m[name],name+' wrong')
    need(stack['pixels']==global_m['metrics']['union']['pixels'],'pixel mismatch')
    if with_page:
        need(page['unitshots']==stack['unit_photos']and page['turns']==stack['angles'],'page totals')
        for k,v in load(D/'docs/proof_links.json').items():
            need(digest(D/v['origin'])==v['sha'],'proof source')
            image_ok(D/'report'/'proofs'/(k+'.webp'),v['display'])
        need(set(book)=={f.relative_to(D/'report').as_posix()for f in (D/'report').rglob('*.webp')},'unlisted media')
        book['index.html']=digest(D/'report/index.html')
    tag0='audit_complete' if with_page else 'audit_models'
    certificate=dict(release=tag,checked=now(),verified=stack,status=status,kinds=classes,media=len(book),deep=deep,documents=with_page,formal=False)
    write(D/'docs'/(tag0+'.json'),certificate)
    if with_page:
        dest=D/'docs'/'report.sha256';temp=dest.with_suffix('.partial')
        temp.write_text(''.join(sha+'  '+key+'\n'for key,sha in sorted(book.items())));temp.replace(dest)
    print('VERIFIED',certificate)
if __name__=='__main__':check(sys.argv[1],'--fast'not in sys.argv,'--models-only'not in sys.argv)
