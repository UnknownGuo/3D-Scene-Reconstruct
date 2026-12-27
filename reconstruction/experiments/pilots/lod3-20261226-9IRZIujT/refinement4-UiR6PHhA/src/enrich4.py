"""Extend the validated private HTML with independently signed auxiliary reports."""
from pathlib import Path
import hashlib,json,shutil,os
root=Path(__file__).resolve().parents[1]
report=root/'report'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,data):tmp=p.with_suffix('.tmp');tmp.write_text(data);tmp.replace(p)
def require(ok,why):
    if not ok:raise ValueError(why)
def packed(payload):return json.dumps(payload,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<','\\u003c')
def link_proofs(records):
    f=root/'docs/proof_links.json'
    data=read(f)
    for key,p in records.items():
        dest=report/'proofs'/(key+'.webp')
        digest=sha(p)
        if not dest.exists()or sha(dest)!=digest:shutil.copyfile(p,dest)
        data[key]=dict(origin=p.relative_to(root).as_posix(),sha=digest,display=digest)
    write(f,packed(data))
def add_details(data):
    path=root/'delivery/detailed';flags=root/'docs/views_detailed'
    if not (path/'verified.json').is_file() or not (flags/'rows.json').is_file():return
    checks=read(path/'verified.json');seal=read(path/'locked.json');ledger=read(path/'additions.json')
    views=read(flags/'rows.json')
    require(checks['source']==data['hardware']['lock']==ledger['original']and views['lock']==checks['lock']==sha(path/'locked.json'),'detail identity')
    require(checks['files']==data['verify']['count']and seal['additions']==sha(path/'additions.json') and not ledger['scored']and not checks['formal']and checks['primary_only'],'detail stamp')
    summary=checks['summary'];classes=checks['classes']
    require(classes==ledger['classes']and all(summary[k]==v for k,v in ledger['summary'].items()),'extra count mismatch')
    rows=views['rows'];parents={x['key']:x for x in data['rows']}
    require(set(rows)==set(ledger['accepted'])==set(checks['rows']) and set(seal['keys'])==set(parents),'detail keys')
    albums={};photos=0
    def take(item,expected):
        key=item['file'];target=flags/(key+'.webp')
        require(key==expected and key not in albums and target.is_file() and sha(target)==item['sha'],'untracked image '+key)
        albums[key]=target
    for k,r in rows.items():
        require(r['assembly']==seal['keys'][k]['assembly'] and r['key']==k and r['base']==parents[k]['groups'],'stale overview')
        slug='n_'+k.replace('/','_')
        take(r['overview'],slug)
        entries=ledger['accepted'][k]
        require(len(r['extra'])==len(entries)and set(r['markers'])=={u['id']for u in entries},'extra markers')
        for u,entry in zip(r['extra'],entries):
            require(all(u[t]==entry[t]for t in ('id','kind','parts','frames'))and len(set(u['frames']))>=3,'extra item')
            key=slug+'_'+u['id']
            take(u['model'],key)
            require(len(u['photos'])==len(set(v['i']for v in u['photos']))==3 and all(v['i']in u['frames'] for v in u['photos']),'photo trace')
            for j,pic in enumerate(u['photos'],1):take(pic,key+'_p'+str(j));photos+=1
    require(len(albums)==len(rows)+summary['groups']+photos and len(rows)==summary['changed'],'missing views')
    new=[k for k,r in rows.items()if not r['base']]
    only_ridge=[k for k in new if all(v['kind']=='ridge_cover' for v in rows[k]['extra'])]
    require(len(new)==summary['new_buildings']and sum(q['active']for q in seal['keys'].values())==summary['total_groups'],'coverage')
    other={k:q for k,q in seal['keys'].items()if not parents[k]['early']}
    wide=dict(count=len(other),covered=sum(bool(q['active'])for q in other.values()),groups=sum(q['active']for q in other.values()))
    data['extras']=dict(files=checks['files'],summary=summary,classes=classes,lock=checks['lock'],rows=rows,
                        photos=photos,new=new,wide=wide,only_ridge=only_ridge,maxgap=checks['max_seat_gap_m'])
    print('EXTRAS',len(rows),wide,photos,len(albums),new,only_ridge,flush=True)
    link_proofs(albums)
def add_measurements(data):
    folder=root/'review/supplement';path=folder/'summary.json'
    if 'extras'not in data or not path.is_file():return
    d=read(path);ext=data['extras'];spec=d['spec']
    releases=dict(physical=data['release'],hardware=data['hardware']['lock'],detailed=ext['lock'])
    require(spec['releases']==releases and not d['formal'] and spec['modeling_only'] and
            d['roster']==sha(folder/'roster.json') and spec==read(folder/'roster.json') and
            spec['scores']==sha(root/'review/physical/summary.json') and spec['code']==sha(root/'src/paired4.py'),'supplement score identity')
    r=d['scopes']['all'];mine=data['summary']
    base=r['metrics']['original'];main=mine['metrics']['union'];full=read(root/'review/physical/summary.json')['summary']['metrics']['union']
    require(r['n']==len(data['rows'])and r['views']==mine['review']and base['pixels']==main['pixels'] and
            all(abs(base['mae2'][a]-full['mae2'][b])<1e-9 and round(full['mae2'][b],7)==main['mae2'][b] and
                base['near_counts'][a]==full['near_counts'][b]==main['near_counts'][b] for a,b in [(0,0),(1,1),(2,3)]),'common V4 denominator')
    require(set(ext['rows'])==set(d['rows']) and ext['classes']=={k:q['groups']for k,q in d['classes'].items()if k!='all'},'additional item coverage')
    counts={k:d['classes'][k]['trend']for k in d['classes']}
    n=0
    for k,unit in ext['rows'].items():
        source=d['rows'][k];require(list(source)==[u['id']for u in unit['extra']],'additional item index')
        for u in unit['extra']:
            row=source[u['id']]
            require(u['kind']==row['kind'],'type mismatch')
            m=row['score'];n+=m['pixels']
            u['diagnostic']=dict(pixels=m['pixels'],views=m['views'],effect=row['change'],mae=m.get('mae2',[])[3:5])
    require(n==d['classes']['all']['pooled']['pixels']==r['metrics']['extra']['pixels'],'nonadditive scores')
    data['paired']=dict(classes=d['classes'],all=r,wide=d['scopes']['wide'],subset=d['scopes']['extra'],digest=sha(path))
def add_replays(data):
    for tag,key in [('builtThree','pilayers'),('regenerated','alllayers')]:
        w=root/'work'/tag;f=w/'derivative_check.json'
        if not f.is_file():continue
        d=read(f);primary=read(w/'source_check.json')
        require(d['primary']==sha(w/'source_check.json')and primary['release']==data['release'] and d['cohort']==primary['cohort']and d['keys']==read(w/'requested_buildings.json'),'source replay')
        if key=='pilayers':
            log=[p for p in (root/'logs/pi'/tag).glob('run_*') if read(p/'request.json')['mode']=='full']
            require(len(log)==1 and read(log[0]/'request.json')['mode']=='full' and (log[0]/'exit').read_text().strip()=='0','Pi confirmation')
        for phase,main in [('hardware','hardware'),('detailed','extras')]:
            m=d['layers'][phase]
            require(m['release']==data[main]['lock'] and m['trial']==sha(w/'delivery'/phase/'locked.json')and m['same']+len(m['diffs'])==d['cohort'],'derivative replay')
        final=d['layers']['detailed']
        data[key]=dict(n=d['cohort'],same=len(d['same_all']),files=final['files'],groups=final['groups'],
            parts=final['parts'],requests=primary['reply_matches'],changed=final['changed_evidence'],
            diff=sorted(set(d['keys'])-set(d['same_all'])),targets=d['keys'] if key=='pilayers'else[])
def add_envelope(data):
    folder=root/'delivery/envelope';flags=root/'docs/views_envelope';scores=root/'review/envelope'
    if not(folder/'verified.json').exists() or not(flags/'rows.json').exists():return
    prior=data['extras'];stamp=read(folder/'verified.json');lock=read(folder/'locked.json')
    ledger=read(folder/'envelope.json');views=read(flags/'rows.json');diag=read(scores/'summary.json')
    require(stamp['source']==prior['lock']==ledger['parent']==lock['envelope_parent'] and sha(folder/'envelope.json')==lock['envelope_data'],'wrong parent')
    identity=sha(folder/'locked.json')
    require(stamp['lock']==identity==views['lock']==diag['spec']['releases']['envelope']and diag['spec']['releases']['detailed']==prior['lock'],'identity')
    require(views['source']==sha(root/'src/edgeviews4.py')and diag['spec']['code']==sha(root/'src/evalenv4.py')and
       diag['spec']['parent']==data['paired']['digest']and diag['spec']==read(scores/'roster.json')and diag['roster']==sha(scores/'roster.json'),'evidence identity')
    require(not (stamp['formal'] or diag['formal']or ledger['formal'])and stamp['primary_only']and ledger['modeling_only']and stamp['files']==data['verify']['count'],'scope')
    require(stamp['summary']==ledger['summary']==lock['exterior']and stamp['classes']==ledger['classes']and stamp['modes']==ledger['modes'],'volume inventory')
    rows=views['rows'];check=diag['scopes']['all'];size=stamp['summary'];info=check['metrics']['previous_expanded']
    require(check['n']==len(data['rows'])and check['views']==data['summary']['review']and info['pixels']==data['paired']['all']['metrics']['expanded']['pixels'],'denominator')
    require(set(rows)==set(stamp['rows'])==set(ledger['accepted'])==set(diag['rows']),'missing exterior entries')
    require(stamp['classes']=={k:c['groups']for k,c in diag['classes'].items() if k!='all'},'class mismatch')
    albums={};photos=0;px=0
    def take(item,tag,base=flags):
        p=base/(tag+'.webp')
        require(tag==item['file']and tag not in albums and p.is_file()and sha(p)==item['sha'],'proof link '+tag)
        albums[tag]=p
    for k,r in rows.items():
        require(r['key']==k and r['assembly']==lock['keys'][k]['assembly'] and r['code']==views['source'],'old context')
        require(len(r['extra'])==len(ledger['accepted'][k])==len(stamp['rows'][k]),'entry count')
        for u,entry,q in zip(r['extra'],ledger['accepted'][k],stamp['rows'][k]):
            require(all(u[a]==entry[a]for a in ('id','parts','mode','kind','frames')) and q['id']==u['id'] and q['inliers']==u['frames'],'component provenance')
            tag='e_'+k.replace('/','_')+'_'+u['id'];take(u['context'],tag+'_ctx');take(u['front'],tag+'_front');take(u['seat'],tag+'_seat')
            require(2<=len(u['photos'])==len(set(x['i']for x in u['photos']))<=3 and all(v['i']in u['frames']for v in u['photos']),'camera identity')
            for j,pic in enumerate(u['photos'],1):take(pic,tag+'_p'+str(j));photos+=1
            item=diag['rows'][k][u['id']];a=item['score'];px+=a['pixels']
            require(item['kind']==u['kind'],'diagnostic mismatch')
            u['diagnostic']=dict(pixels=a['pixels'],views=a['views'],effect=item['change'],mae=a.get('mae2',[])[4:6])
    require(px==check['metrics']['exterior']['pixels']==diag['classes']['all']['pooled']['pixels']and len(albums)==3*size['groups']+photos,'missing exterior media')
    added=[k for k,o in rows.items()if not o['base']]
    require(len(added)==size['new_buildings']and len(rows)==size['changed']and check['coverage']==size['covered'],'exterior coverage')
    obj=dict(lock=identity,summary=size,classes=stamp['classes'],modes=stamp['modes'],rows=rows,new=added,photos=photos,
      charts=stamp['charts'],inliers=stamp['inliers'],files=stamp['files'],perimeter=ledger['perimeter'],bays=ledger['bays'],
      scopes=diag['scopes'],diagnostics=diag['classes'],hash=sha(scores/'summary.json'))
    combined=root/'docs/combined'
    if (combined/'index.json').is_file():
        native=read(combined/'index.json');code=sha(root/'src/integrated4.py');num=native['counts']
        require(native['code']==code and native['lock']==identity and native['primary']==data['release'] and native['scores']==obj['hash'],'wrong view release')
        require(num['coverage']==check['coverage']and num['groups']==check['groups'] and num['parts']==check['parts']and
            num['pixels']==check['metrics']['expanded']['pixels'] and set(native['rows'])==set(lock['keys']),'overall coverage')
        n=0
        for t in data['rows']:
            k=t['key'];a=native['rows'][k];entry=lock['keys'][k]
            require(a['receipt']==sha(scores/k/'paired.json')and a['groups']==entry['active']and a['parts']==entry['parts'],'building totals')
            new=prior['rows'].get(k,{}).get('extra',[])+rows.get(k,{}).get('extra',[])
            require(len(new)+t['groups']==a['groups'],'wrong additions')
            if 'view'not in a:
                require(not new and t['parts']==a['parts'],'lost media');continue
            v=a['view'];n+=1
            require(v['assembly']==entry['assembly']and v['code']==code and v['picked']==t['pick']['i']and v['turns']==16 and
                  v['extra']==[dict(id=u['id'],kind=u['kind'])for u in new],'native comparison')
            require(set(v['media'])=={'full','thumb','plan','overlay','spin'},'missing image')
            for suffix,m in v['media'].items():take(m,'v_'+k.replace('/','_')+'_'+suffix,combined)
            for points in v['points'].values():require(all(0<=p[0]<a['groups']and 0<=p[1]<=1 and 0<=p[2]<=1 for p in points),'bad pin')
        require(n==num['changed']and n*5==num['media'],'view count')
        obj.update(combined=native['rows'],drawn=num)
    data['envelope']=obj;link_proofs(albums)
    print('EXTERIOR',size,photos,'photos',len(albums),'plates',flush=True)
def latest_runs(data):
    if not data.get('envelope'):return
    reports={}
    for tag in ['builtThree','edgeCase','regenerated']:
        w=root/'work'/tag;last=w/'envelope_check.json'
        if not last.is_file():continue
        d=read(last);result=d['final'];three=read(w/'derivative_check.json')
        require(d['previous']==sha(w/'derivative_check.json')and three['primary']==sha(w/'source_check.json') and
            d['keys']==three['keys']==read(w/'requested_buildings.json') and d['modeling_only']and not d['formal'],'rebuild scope')
        require(result['release']==data['envelope']['lock'] and result['trial']==sha(w/'delivery/envelope/locked.json')and result['same']+len(result['diffs'])==d['cohort'],'rebuild totals')
        require(d['same_all']==sorted(set(three['same_all'])-set(result['diffs']))and result['files']==read(w/'delivery/envelope/verified.json')['files'],'rebuild file count')
        if tag!='regenerated':
            expected=['full','envelope']if tag=='builtThree'else['full']
            logs=sorted((root/'logs/pi'/tag).glob('run_*'))
            require([read(p/'request.json')['mode']for p in logs]==expected and all((p/'exit').read_text().strip()=='0'for p in logs),'Pi sequence')
        reports[tag]=dict(n=d['cohort'],same=len(d['same_all']),files=result['files'],groups=result['groups'],parts=result['parts'],
            changed=result['changed_evidence'],fields=d['metadata']['counts'],requests=d['reply_matches'],diff=sorted(set(d['keys'])-set(d['same_all'])),
            targets=d['keys']if tag!='regenerated'else[])
    data['lastRuns']=reports
def supplement(data):
    require(data['release']==sha(root/'delivery/physical/locked.json'),'release drift')
    path=root/'delivery/hardware';flags=root/'docs/fittings';stamp=path/'verified.json'
    if stamp.is_file() and (flags/'views.json').is_file():
        stamp=read(stamp);ledger=read(path/'fittings.json');seal=read(path/'locked.json')
        views=read(flags/'views.json')
        base=read(root/'docs/contact_physical.json')
        require(stamp['source']==data['release']==base['release'] and
            stamp['lock']==sha(path/'locked.json')==views['source'] and seal['fittings']==sha(path/'fittings.json'),'hardware identity')
        require(stamp['unscored'] and stamp['counts']==ledger['summary'] and stamp['files']==data['verify']['count'],'file count')
        changed=ledger['rows']
        ids={r['key']:{i['id']for i in r['details']}for r in data['rows']}
        require(all(all(o['id']in ids[k]for o in vv) for k,vv in changed.items()),'missing parent')
        require(all(sha(flags/(kind+'.webp'))==ex['sha'] and any(u['id']==ex['id']for u in changed[ex['key']])for kind,ex in views['rows'].items()),'proof drift')
        data['hardware']=dict(original=base['summary'],counts=stamp['counts'],contact=stamp['contact'],files=stamp['files'],
            lock=stamp['lock'],changed=changed,examples=views['rows'])
        link_proofs({'mount_'+n:flags/(n+'.webp')for n in views['rows']})
    pi=root/'work/piTrial/source_check.json'
    if pi.is_file():
        ex=read(pi)
        require(ex['release']==data['release'] and ex['same']==ex['cohort']==1 and ex['rows'][0]['verified'],'pi')
        data['pirun']=dict(key=ex['rows'][0]['key'],reply=ex['reply_matches'],parts=ex['parts'],groups=ex['groups'])
    reset=root/'work/regenerated';proof=reset/'source_check.json'
    if proof.is_file():
        allrun=read(proof)
        require(allrun['release']==data['release']and allrun['trial']==sha(reset/'delivery/result/locked.json') and (reset/'.delivered').is_file(),'fresh version')
        require(allrun['cohort']==len(data['rows'])and allrun['same']+len(allrun['diffs'])==allrun['cohort'] and all(q['verified']for q in allrun['rows']),'fresh count')
        data['allrun']={k:v for k,v in allrun.items() if k not in ('rows','trial','release')}
        data['allrun']['changed_evidence']=sum(t['primary_metadata_changed'] for t in allrun['rows'])
    add_details(data)
    add_measurements(data)
    add_replays(data)
    add_envelope(data)
    latest_runs(data)
    return data
def quick():
    t=(report/'index.html').read_text()
    data=json.loads(t.split('<script id="dataset" type="application/json">',1)[1].split('</script>',1)[0])
    supplement(data)
    tpl=(root/'src/report.html').read_text()
    require(tpl.count('##DATA##')==1 and len(data['rows'])==180,'report template')
    write(report/'index.html',tpl.replace('##DATA##',packed(data)))
    print('AUXILIARY REPORTS',sorted(set(data)&{'pirun','hardware','allrun','extras'}),sha(report/'index.html'))
if __name__=='__main__':quick()
