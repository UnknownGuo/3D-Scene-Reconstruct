"""Autonomous finite job supervisor. Extra selection only at the second cap.
No model or prompt changes inside the versioned building worker.
"""
import os,sys,json,re,fcntl,time,subprocess,shlex,datetime,shutil
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'src'))
from isolate import read,write,sha
import bridge,media
os.umask(0o077)
os.chdir(root)

def require(ok,why):
    if not ok:raise ValueError(why)
def directory(name):
    require(re.fullmatch('[A-Za-z0-9][A-Za-z0-9_-]{0,62}',name),'invalid name')
    d=root/'runs'/name
    require(d.resolve()==d and (d/'job.json').is_file(),'missing job')
    return d
def signature():
    return {x:sha(root/x) for x in ['autonomous','extend','tools/supervise.py','tools/decision.mjs','tools/ui.ts']}
def event(d,kind,**fields):
    with (d/'events.jsonl').open('a') as f:
        print(json.dumps(dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),what=kind,**fields),ensure_ascii=False),file=f)
def history(d):
    return [json.loads(x) for x in (d/'actions.jsonl').read_text().splitlines() if x.strip()]
def eligible(hist):
    rows={}
    for x in hist:
        rev=x.get('rev','')
        if not x.get('ok') or not re.fullmatch(r'r\d{3}',rev):continue
        a=x['action']
        if a in ('script','patch'):
            rows[rev]=dict(rev=rev,edit=x.get('note','')[:500],pairs=[],orbits=[])
        if rev not in rows or not x.get('images'):continue
        if a=='compare' and x.get('mode')=='textured' and len(x['images'])==2:
            rows[rev]['pairs'].append(x)
        if a=='render' and x['view'].startswith(('orbit:','detail:')):
            rows[rev]['orbits'].append(x)
    return [v for v in rows.values() if v['pairs']]
def packet(d):
    # Use only the worker's own model-facing evidence and angles. Never read checks/.
    h=history(d)
    plans=[x['note'] for x in h if x['action']=='plan' and x['ok']]
    require(plans and any(x['action']=='photo' and x['ok'] for x in h),'no evidence or plan')
    rows=eligible(h)
    require(len(rows)>=2,'no compared iterations')
    angles=[x['view'] for r in rows for x in r['orbits'] if x['view'].startswith('orbit:')]
    data=dict(target=read(d/'job.json')['target'],plan=plans[-1][:600],candidates=[])
    for r in rows[-3:]:
        rev=r['rev'];audit=read(d/rev/'audit.json')
        if not audit['ok'] or not audit['visible_detail_count']:continue
        bridge.model(d,rev)
        angles_here=[x['view'] for x in r['orbits'] if x['view'].startswith('orbit:')]
        if not (angles_here or angles or r['orbits']):continue
        name=(angles_here or angles or [r['orbits'][0]['view']])[-1]
        pictures=[]
        for pair in r['pairs'][:2]:
            pictures.extend([[pair['view']+' 实拍',pair['images'][0]],[pair['view']+' 该版本同位渲染',pair['images'][1]]])
        for mode in ('textured','clay'):
            old=next((a for a in r['orbits'] if a['view']==name and a['mode']==mode),None)
            res=old or bridge.main(d,dict(action='render',mode=mode,rev=rev,view=name,note='独立选版阶段沿用建模 Agent 的视角，配齐同角度材质与灰模'))
            require(res['ok'],'could not render selection view')
            pictures.append([name+' '+mode,res['images'][-1]])
        for p in pictures:
            file=(d/p[1]).resolve()
            require(file.is_relative_to(d/'evidence') or file.is_relative_to(d/rev),'unapproved picture')
            p[1]=media.preview(p[1],d)
        data['candidates'].append(dict(rev=rev,edit=r['edit'],pictures=pictures,
            warnings=audit['warnings'][:4],replacement=audit['replacement'],parts=audit['visible_detail_count']))
    require(len(data['candidates'])>=2,'need multiple alternatives')
    return data

def close(d):
    with (d/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        s=read(d/'state.json')
        require(s['state']=='budget' and read(d/'job.json')['outputLimit']==180000 and (d/'cycle-one').is_dir(),'second checkpoint required')
        require(not (d/'delivery.json').exists() and not (d/'pause').exists(),'paused or finished')
        require(read(d/'signature.json')==bridge.signature(),'version mismatch')
        c=d/'closing';c.mkdir()
        write(c/'supervisor.json',signature())
        for file in ['state.json','actions.jsonl','job.json','events.jsonl','request.json','signature.json']:
            shutil.copyfile(d/file,c/('before-'+file))
        event(d,'closing-start',prior=s['tokensOut'],response_limit=16384)
        def status(**kwargs):
            s.update(updated=datetime.datetime.now(datetime.timezone.utc).isoformat(),**kwargs);write(d/'state.json',s)
        try:
            status(state='tool',last='selection',error='')
            packet_data=packet(d);write(c/'input.json',packet_data)
            if (d/'pause').exists():status(state='paused');return
            pref=read(d/'request.json');write(c/'model.json',pref)
            status(state='inferring',current=pref['model'],thinking=pref['thinking'],calls=s['calls']+1)
            event(d,'selection-request',call=s['calls'],**pref)
            with (c/'log').open('w') as f:
                subprocess.run(['node',str(root/'tools/decision.mjs')],cwd=d,stdout=f,stderr=f,timeout=1700,check=True)
            choice=read(c/'choice.json')
            event(d,'selection-response',call=s['calls'],usage=choice['usage'],stop=choice['stop'],rev=choice['rev'])
            status(tokensOut=s['tokensOut']+(choice['usage']['output'] or 0),state='tool')
            if (d/'pause').exists():status(state='paused');return
            require(choice['ok'],'no valid selection')
            if choice['rev']=='base':
                status(state='budget',reason='agent kept original',last='keep-base');return
            require(choice['rev'] in [r['rev'] for r in packet_data['candidates']],'unknown choice')
            status(last='finish')
            v=bridge.main(d,dict(action='finish',rev=choice['rev'],note=choice['note']))
            require(v.get('ok') and (d/'delivery.json').is_file(),'assembly failed')
            status(state='done',rev=v['rev'],reason='selection after modeling cap')
        except Exception as exc:
            event(d,'closing-stop',kind_of_error=type(exc).__name__)
            status(state='stopped',error='Selection stopped. See closing log. Original data retained.')
            raise

def verify(d):
    for tool in ('check','inspect_views'):
        subprocess.run([sys.executable,'-B',f'tools/{tool}.py',d.name,'selected'],check=True)
def supervise(d):
    with (d/'supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        info=d/'supervisor.json'
        if not info.exists():write(info,signature())
        require(read(info)==signature(),'supervisor changed')
        end=time.monotonic()+4*3600
        retries=0
        while time.monotonic()<end:
            if (d/'pause').exists():return
            if not (d/'state.json').is_file():time.sleep(2);continue
            s=read(d/'state.json')
            if s['state']=='done':return verify(d)
            if s['state']=='paused':return
            if s['state'] not in ('stopped','budget'):time.sleep(4);continue
            time.sleep(3)
            if (d/'pause').exists() or read(d/'state.json')!=s:continue
            require(read(info)==signature(),'supervisor changed')
            if (d/'closing').exists():return
            if s['state']=='budget':
                if read(d/'job.json')['outputLimit']==110000 and not (d/'cycle-one').exists():
                    subprocess.run(['./extend',d.name],check=True);time.sleep(6);continue
                close(d)
                if (d/'delivery.json').exists():verify(d)
                return
            err=s.get('error','')
            if retries>=2 or not re.search('CONNECTION|SOCKET|TIMEOUT|timed out|GOAWAY|fetch failed|ECONN|EPIPE|502 bad gateway|503 service unavailable',err,re.I):return
            retries+=1
            time.sleep(8*retries)
            if (d/'pause').exists() or read(d/'state.json')!=s:continue
            subprocess.run(['./agent','resume',d.name],check=True);time.sleep(6)

def main(args):
    if len(args)==2 and args[0]=='--worker':
        return supervise(directory(args[1]))
    if len(args)==2 and args[0]=='--checkpoint':
        d=directory(args[1]);require(read(d/'state.json')['state']=='budget','budget checkpoint only')
    else:
        require(1<=len(args)<=4 and not args[0].startswith('-'),'usage: ./autonomous site/batch:building [job [provider/model [thinking]]]')
        name=subprocess.check_output(['./agent','start',*args],text=True).strip()
        d=directory(name)
    require(not (d/'closing').exists() and not (d/'delivery.json').exists(),'already closed')
    cmd=shlex.join(['./autonomous','--worker',d.name])+' >> '+shlex.quote(str(d/'supervisor.log'))+' 2>&1'
    subprocess.run(['tmux','new-session','-d','-s','auto_'+d.name,'-c',str(root),cmd],check=True)
    print(d.name)
if __name__=='__main__':main(sys.argv[1:])
