"""Host side. Only structured arguments cross to the guest. No shell tool."""
import datetime, re, json, sys, os, shutil, hashlib, traceback
from pathlib import Path
from isolate import run, HOME, read, sha, write
import evidence as ev

def need(x, msg):
    if not x:raise ValueError(msg)

def signature():
    files=[p for p in (HOME/'src').iterdir() if p.is_file() and p.suffix in ('.py','.mjs','.md','.json')]
    files.extend(HOME/n for n in ('agent','package.json','package-lock.json'))
    hashes={str(f.relative_to(HOME)):sha(f) for f in sorted(files)}
    return dict(sha256=hashlib.sha256(json.dumps(hashes).encode()).hexdigest(),files=hashes)

def compact(a):
    return {k:v for k,v in a.items() if k not in ('parts','errors','warnings')} | dict(
        errors=a.get('errors',[])[:6],warnings=a.get('warnings',[])[:3])

def verified(folder,item):
    p=folder/item
    need(p.is_file(),f'no {item}')
    r=read(p)
    need(r['ok'],str(r['errors'][:6]))
    return r

def revision(job,rev):
    need(re.fullmatch('r[0-9]{3}',rev) and (job/rev/'script.py').is_file(),'specify existing rev r001 etc.')
    return job/rev

def model(job,rev):
    if rev=='base':
        d=job/'base'; p=d/'base.blend'; h=verified(d,'init.json')['base_sha256']
    else:
        d=revision(job,rev);p=d/'candidate.blend';h=verified(d,'audit.json')['candidate_sha256']
    need(sha(p)==h,'model digest mismatch')
    return p

def newdir(root,prefix):
    for i in range(1,1000):
        p=root/f'{prefix}{i:03d}'
        try:p.mkdir();return p
        except FileExistsError:continue
    raise ValueError('revision capacity')

def script(job,q):
    parent=q.get('parent') or 'base'
    if q['action']=='patch':
        d=revision(job,q['rev']); parent=read(d/'origin.json')['parent']
        code=(d/'script.py').read_text()
        need(q['old'] and code.count(q['old'])==1,'old must be a unique exact substring, inspect code first')
        code=code.replace(q['old'],q['new'],1)
    else:code=q['code']
    need(isinstance(code,str) and 0<len(code)<120000,'code length')
    src=model(job,parent)
    d=newdir(job,'r'); rev=d.name
    (d/'script.py').write_text(code)
    write(d/'origin.json',dict(parent=parent,patch_of=q.get('rev'),purpose=q.get('note'),digest=sha(d/'script.py')))
    try:
        tail=run('execute',job/'input',d,[],model=src,source=d/'script.py',photos=job/'evidence')
        need((d/'candidate.blend').exists(),'script did not return a model')
        run('scene',job/'input',d,['audit','/in','/model.blend','/out'],model=d/'candidate.blend')
        a=read(d/'audit.json')
        return dict(rev=rev,**compact(a),console=tail[-1960:])
    except Exception as ex:
        a=read(d/'audit.json') if (d/'audit.json').exists() else {}
        return dict(rev=rev,ok=False,errors=a.get('errors',[])[:6],failure=str(ex)[-1800:])

def view(job,asset,q):
    act=q['action'];rev=q['rev'];file=model(job,rev)
    mode=q.get('mode') or 'textured'
    name=q['view']
    need(mode in ('clay','textured','mask'),'mode clay / textured / mask')
    frames={v['name'] for v in asset['views'] if v['crop']}
    need(name in frames or (act=='render' and name.startswith(('detail:','orbit:'))),'invalid view, choose a crop-visible frame for compare')
    ident=hashlib.sha256(json.dumps([name,mode]).encode()).hexdigest()[:16]
    out=job/rev/('view-'+ident)
    if not (out/'render.json').exists() or not (out/'render.png').exists():
        work=newdir(job/rev,'render-')
        run('render',job/'input',work,['/in','/model.blend','/out',name,mode],model=file)
        need((work/'render.png').exists() and (work/'render.json').exists(),'render missing')
        work.rename(out)
    params=read(out/'render.json')
    need(params['view']==name and params['mode']==mode,'render conflict')
    imgs=[out/'render.png']
    if act=='compare':
        origin=ev.image(asset['target'],job,name,'crop')
        imgs.insert(0,Path(origin['path']))
    return dict(ok=True,rev=rev,view=name,mode=mode,order='photo crop, render (same field)' if len(imgs)>1 else 'render'),imgs

def deliver(job,a,rev,note,hist):
    d=revision(job,rev); file=model(job,rev)
    audit=verified(d,'audit.json')
    need(audit['visible_detail_count']>0 or audit['mode']=='replacement','no visible new geometry')
    def seen(test):
        return any(x.get('rev')==rev and x.get('ok') and x.get('images') and test(x) for x in hist)
    need(seen(lambda x:x['action']=='compare' and x['mode']=='textured'),'compare a real frame with textured selected rev')
    need(seen(lambda x:x['mode']=='clay'),'render selected rev in clay')
    need(seen(lambda x:x['view'].startswith(('orbit:','detail:')) and x['mode']=='textured'),'render a textured orbit or detail of selected rev')
    need(any(x.get('ok') and x['action']=='photo' for x in hist),'choose at least one source photo')
    need(any(x['action']=='plan' and x['ok'] for x in hist),'save a plan and decisions via plan')
    need(note and len(note)>15,'summarize observed, inferred and unresolved details')
    scene=ev.src(ev.target_root(a['target'])[0],'assembly/Scene.blend')
    need(sha(scene)==a['coarse_sha256'],'source scene changed')
    out=newdir(job,'assembly-')
    run('scene',job/'input',out,['assemble','/in','/model.blend','/scene.blend','/out'],stage=scene,model=file)
    report=verified(out,'assembly.json')
    shutil.copyfile(file,out/'Building.blend')
    need(sha(out/'Building.blend')==sha(file),'copy error')
    result=dict(ok=True,rev=rev,folder=out.name,model_decision=note,assembly_pass=True,
                independent_acceptance='pending',target=a['target'],sha256=sha(file),context_sha256=sha(out/'Context.blend'))
    write(job/'delivery.json',result)
    return result

def act(job,q,hist):
    i=job/'input'; a=read(i/'asset.json')
    action=q['action']; rev=q.get('rev',''); start=max(0,int(q.get('start',0)))
    if action=='survey':
        short={k:a[k] for k in ('target','bounds','polygon','notes','support_group','clipped','visibility','projection','samples','contact_frames')}
        root,label=ev.target_root(a['target'])
        import numpy as np
        mid=np.mean(a['bounds'],axis=0)[:2]
        inv=read(ev.src(root,'assembly/inventory.json'))
        adj=sorted([r for r in inv if r['id']!=label],key=lambda r: np.linalg.norm(mid-r['center']))
        short['neighbors']=[{k:r.get(k) for k in ('id','cls','center','bottom','height','polygon')} for r in adj[:5]]
        short['views']=[{k:v[k] for k in ('name','center','depth_support','foreground_fraction','crop')} for v in a['views'] if v['crop']][start:start+14]
        short['history']=hist[-8:]
        return short,[i/'contact.jpg']
    if action=='photo':
        data=ev.image(a['target'],job,q['view'],q.get('mode') or 'crop')
        p=Path(data.pop('path'))
        if q.get('rect'):
            from media import cut
            p=cut(p,q['rect'])
            data.update(region_in_requested_image=q['rect'],calibration='K and dimensions describe the parent image before rect')
        return dict(ok=True,guest_path='/photos/'+p.name,**data),[p]
    if action=='plan':
        need(q.get('note'),'give plan in note')
        return dict(ok=True,saved=True),[]
    if action in ('script','patch'):
        return script(job,q),[]
    if action=='inspect':
        if not rev:return dict(history=hist[-24:]),[]
        d=revision(job,rev)
        if q.get('mode')=='parts':
            audit=read(d/'audit.json')
            return dict(parts=audit['parts'][start:start+18],**compact(audit)),[]
        code=(d/'script.py').read_text().splitlines()
        return dict(origin=read(d/'origin.json'),lines=len(code),code='\n'.join(code[start:start+140])[:11000]),[]
    if action in ('render','compare'):return view(job,a,q)
    if action=='finish':return deliver(job,a,rev,q.get('note'),hist),[]
    raise ValueError('unknown action')

def main(job,q):
    fingerprint=signature()
    if q['action']=='prepare':
        if (job/'signature.json').exists():need(read(job/'signature.json')==fingerprint,'version changed')
        else:write(job/'signature.json',fingerprint)
        if not (job/'ready.json').exists():
            p=ev.prepare(q['target'],job)
            data=read(job/'input/asset.json')
            base=job/'base'
            if not (base/'init.json').exists():
                run('scene',job/'input',base,['init','/in','/out'])
            model(job,'base');(job/'evidence').mkdir(exist_ok=True)
            write(job/'ready.json',dict(target=q['target'],input_sha256=sha(job/'input/asset.json'),views=p['views'],frames=p['frames']))
        return read(job/'ready.json')
    need(read(job/'signature.json')==fingerprint,'version changed, use a new job')
    ready=read(job/'ready.json')
    need(ready['input_sha256']==sha(job/'input/asset.json'),'input changed')
    if (job/'delivery.json').exists():return read(job/'delivery.json')
    h=job/'actions.jsonl'
    hist=[json.loads(line) for line in h.read_text().splitlines()] if h.exists() else []
    try:res,images=act(job,q,hist)
    except Exception as ex:
        with (job/'errors.log').open('a') as f:traceback.print_exc(file=f)
        res,images=dict(ok=False,failure=str(ex)[-1900:]),[]
    res['images']=[str(p.relative_to(job)) for p in images]
    rec={k:q[k] for k in ('action','view','mode','note','parent','rev','rect') if k in q}
    rec.update({k:res[k] for k in ('images','rev','view','mode','failure') if k in res})
    rec.update(time=datetime.datetime.now().isoformat(),ok=res.get('ok',True))
    with h.open('a') as f:print(json.dumps(rec,ensure_ascii=False),file=f)
    return res

if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='--hash':print(signature()['sha256']);sys.exit()
    need(ev.KEY.fullmatch(sys.argv[1]),'bad job id')
    job=HOME/'runs'/sys.argv[1]
    need(job.resolve()==job and job.is_dir(),'invalid job')
    print(json.dumps(main(job,json.load(sys.stdin)),ensure_ascii=False,allow_nan=False))
