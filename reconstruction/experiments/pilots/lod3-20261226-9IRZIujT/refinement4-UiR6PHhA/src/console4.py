"""Small control surface shared by the Pi extension and the terminal. No prompts or model tokens."""
import os,sys,re,json,subprocess,hashlib,time,fcntl,datetime
from pathlib import Path
base=Path(__file__).resolve().parents[1]
def load(p):return json.loads(p.read_text())
def sha(p):
    with open(p,'rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check(ok,why):
    if not ok:raise ValueError(why)
def tagname(tag):
    check(re.fullmatch('[A-Za-z0-9][A-Za-z0-9_-]{0,60}',tag),'运行名只能由英文字母、数字、短横线和下划线组成。')
    return tag
def keys():return list(load(base/'inventory/cohort.json')['rows'])
def members(items):
    allowed=set(keys())
    check(items and len(set(items))==len(items) and all(k in allowed for k in items),'需要一个或多个已登记且互不重复的 场景/B楼号。')
    return items
def list_cases(args):
    sites=sorted({k.split('/')[0]for k in keys()})
    check(len(args)<=1 and (not args or args[0]in sites),'请使用已登记场景名。')
    return '\n'.join(s+'  '+' '.join(k.split('/')[1]for k in keys()if k.startswith(s+'/')) for s in (args or sites))
def ext_info(main,record,key=None):
    where=main.parent/'detailed'
    if not (where/'verified.json').is_file():return ''
    seal=load(where/'locked.json');stamp=load(where/'verified.json');aux=stamp['summary']
    check(stamp['lock']==sha(where/'locked.json') and stamp['source']==seal['hardware_parent'] and
          seal['parent_lock']==sha(main/'locked.json') and not stamp['formal'] and stamp['primary_only'] and
          set(record['keys'])==set(seal['keys']),'扩展版与主版不符。')
    if not key:
        return '\n另有屋面扩展版，%d 栋有构件，%d 组、%d 件。'%(aux['covered'],aux['total_groups'],aux['total_parts'])
    target=where/key/'Building.blend';entry=seal['keys'][key]
    check(entry['assembly']==sha(target.parent/'assembly.json') and sha(target)==load(target.with_suffix('.verified.json'))['sha'],'扩展模型摘要不符。')
    additional=entry['active']-record['keys'][key]['active']
    text='\n扩展版共 %d 组、%d 件，另增屋面细部 %d 组。'%(entry['active'],entry['parts'],additional)
    if additional:
        unit=stamp['rows'][key];check(len(unit)==additional,'附加构件数不符。')
        types=dict(rooflight='采光框',raised_hood='高位带盖构件',low_hood='低矮风帽',ridge_cover='屋脊盖板')
        count={}
        for q in unit:count[q['kind']]=count.get(q['kind'],0)+1
        text+='推断候选包括'+'、'.join(types[n]+' '+str(v)+' 组'for n,v in count.items())+'。'
        text+='\n'+str(base/'report/index.html')+'#extra/'+key
    return text+'\n'+str(target)
def envelope_info(main,record,key=None):
    dest=main.parent/'envelope'
    if not (dest/'verified.json').exists():return ''
    stamp=load(dest/'verified.json');lock=load(dest/'locked.json');count=stamp['summary']
    check(stamp['lock']==sha(dest/'locked.json')and stamp['source']==lock['envelope_parent']==sha(dest.parent/'detailed/locked.json')and
          stamp['primary_only']and not stamp['formal']and set(lock['keys'])==set(record['keys'])and lock['parent_lock']==sha(main/'locked.json'),'外部细节版本不符。')
    if key is None:
        return '\n最新外部细节版 %d 栋有构件，共 %d 组，%d 件。用 /lod3-build 新运行名 场景/B楼号 复跑四版。'%(count['covered'],count['total_groups'],count['total_parts'])
    f=dest/key/'Building.blend';e=lock['keys'][key];r=load(f.with_suffix('.verified.json'))
    check(load(f.with_suffix('.receipt.json'))['lock']==stamp['lock'] and r['sha']==sha(f)and e['assembly']==sha(f.parent/'assembly.json'),'外部细节模型摘要不符。')
    rows=stamp['rows'].get(key,[])
    text='\n外部细节版共 %d 组、%d 件。'%(e['active'],e['parts'])
    if rows:
        types={'roof_upstand':'屋边压顶','framed_window':'外装窗框','service_panel':'门板与导轨'}
        text+='新增推断构件包括'+'、'.join(u['id']+' '+types[u['kind']]for u in rows)+'。\n'+str(base/'report/index.html')+'#edge/'+key
    return text+'\n'+str(f)
def query(args):
    out=base/'delivery/physical';record=load(out/'locked.json')
    if not args:
        return 'V4 项目内核查，覆盖 %d 栋，%d 栋有构件，共 %d 组。\n用 /lod3-list 找楼号，用 /lod3 village_farm/B082 查看一栋。'%(len(record['keys']),record['status']['candidate'],sum(record['kinds'].values()))+ext_info(out,record)+envelope_info(out,record)
    check(len(args)==1,'一次请查一栋。')
    k=members(args)[0];data=record['keys'][k];m=out/k/'Building.blend'
    check(data['assembly']==sha(m.parent/'assembly.json')and sha(m)==load(m.with_suffix('.verified.json'))['sha'],'模型摘要不符。')
    a=load(m.parent/'assembly.json');score=load(base/'review/physical'/k/'assessment.json')
    check(score['release']==sha(out/'locked.json'),'评分与模型版本不匹配。')
    n=score['metrics']['union']
    text='V3 到 V4 变化区的截断平均深度误差 %.3f → %.3f m，%d 个有效像素。'%(n['mae2'][1],n['mae2'][3],n['pixels']) if n['pixels']else '没有可评分的变化像素。'
    classes='、'.join(x+' '+str(num)for x,num in a['kinds'].items())or'仅保留主体'
    return '%s　%d 组，%d 个可编辑子件。%s\n%s\n建模资料开发结果，非正式验收。\n%s\n%s#%s'%(k,a['group_count'],a['parts'],classes,text,m,base/'report/index.html',k)+ext_info(out,record,k)+envelope_info(out,record,k)
def work(tag):return base/'work'/tagname(tag)
def session(tag):return 'lod3u4_'+tagname(tag)
def has_session(tag):
    return subprocess.run(['tmux','has-session','-t','='+session(tag)],capture_output=True).returncode==0
def jobfolder(tag):return base/'logs'/'pi'/tagname(tag)
def active(tag):
    if has_session(tag):return True
    # An offline/fresh command launched directly need not run inside a named tmux session.
    for name in ('.agent.lock','.finish.lock','.detail.lock','.envelope.lock'):
        lock=work(tag)/name
        if not lock.exists()or lock.is_symlink():continue
        try:
            with lock.open('rb')as f:
                try:fcntl.flock(f,fcntl.LOCK_SH | fcntl.LOCK_NB)
                except BlockingIOError:return True
        except FileNotFoundError:pass
    return False
def progress(args):
    check(len(args)==1,'请给一个运行名。')
    tag=tagname(args[0]);where=work(tag);path=jobfolder(tag)
    check(where.is_dir() or path.is_dir(),'未找到该运行。')
    running=active(tag)
    if (where/'.delivered').is_file():
        p=where/'delivery/result'
        rec=load(p/'locked.json')
        word='%s 已完成 Blender 回读。%d 栋，%d 组。\n%s'%(tag,rec['denominator'],sum(rec['kinds'].values()),p)
        dest=where/'delivery/hardware';stamp=dest/'verified.json'
        if stamp.exists():
            proof=load(stamp)
            check(proof['source']==sha(p/'locked.json') and proof['lock']==sha(dest/'locked.json'),'补件版本不匹配。')
            word+='\n补件版已回读，共 %d 件。\n%s'%(proof['counts']['parts'],dest)
        new=where/'delivery/detailed';signed=new/'verified.json'
        if signed.is_file():
            cert=load(signed)
            check(cert['source']==sha(dest/'locked.json') and cert['lock']==sha(new/'locked.json'),'扩展版本不匹配。')
            word+='\n扩展版回读完成。%d 栋有构件，共 %d 组，%d 件。\n%s'%(cert['summary']['covered'],cert['summary']['total_groups'],cert['summary']['total_parts'],new)
        ext=where/'delivery/envelope';signed4=ext/'verified.json'
        if signed4.is_file():
            cert=load(signed4)
            check(cert['source']==sha(new/'locked.json')and cert['lock']==sha(ext/'locked.json'),'外部细节版本不符。')
            word+='\n外部细节版回读完成。%d 栋有构件，共 %d 组，%d 件。\n%s'%(cert['summary']['covered'],cert['summary']['total_groups'],cert['summary']['total_parts'],ext)
        elif running:word+='\n衍生任务运行中。'
        elif path.is_dir():
            recent=max(path.glob('run_*'),key=lambda t:t.name,default=None)
            if recent and (recent/'exit').exists() and (recent/'exit').read_text().strip()!='0':
                word+='\n上次追加操作中断，请查看 '+str(recent/'output.log')
        return word
    total=where/'requested_buildings.json'
    done=len(list((where/'survey').glob('*/*/survey_receipt.json')))
    plan=len(list((where/'runs/solution').glob('*/*/plan.json')))
    latest=max((where/'logs').glob('*.done'),key=lambda p:p.stat().st_mtime,default=None)
    status='运行中' if running else '尚未完成回读'
    if path.exists() and not running:
        at=max(path.glob('run_*'),key=lambda t:t.name,default=None)
        if at and (at/'exit').exists()and (at/'exit').read_text().strip()!='0':
            status='中断，请查看 '+str(at/'output.log')
    return '%s　%s\n登记 %s 栋，完成基础观测 %d 栋，已拟合 %d 栋。最近完成步骤 %s。'%(tag,status,len(load(total))if total.exists()else '待确认',done,plan,latest.stem if latest else '尚无')
def delivered_keys(where):
    report=load(where/'delivery/result/locked.json')
    roster=where/'inventory/cohort.json'
    check(report['modeling_only'] and not report['formal'] and report['cohort']==sha(roster),'建模绑定不符。')
    pre=load(roster);entries=list(pre['rows'])
    check(set(entries)==set(report['keys']),'工作区登记楼号不符。')
    if (where/'requested_buildings.json').exists():check(load(where/'requested_buildings.json')==entries,'运行清单有变动。')
    return members(entries)
def launch(mode,args):
    check(mode in ['fresh','resume','offline','finish','full','detail','envelope']and args,'需要给出运行名和楼号。')
    tag=tagname(args[0]);where=work(tag)
    check(not active(tag),'同名任务正在执行。')
    continue_all=False
    if mode=='resume' and jobfolder(tag).is_dir():
        prior=sorted(jobfolder(tag).glob('run_*/request.json'))
        if prior and load(prior[0])['mode']=='full':
            if (where/'.delivered').is_file():
                check(not args[1:] or list(args[1:])==delivered_keys(where),'楼号与原始清单不符。')
                args=args[:1];mode='envelope'if(where/'delivery/detailed/verified.json').exists()else'detail';continue_all=mode=='detail'
            else:continue_all=True
    if mode in ('finish','detail','envelope'):
        check(len(args)==1 and not where.is_symlink()and (where/'.delivered').is_file(),'需指定已完成回读的运行名。')
        destination={'finish':'hardware','detail':'detailed','envelope':'envelope'}[mode]
        if mode=='envelope':check((where/'delivery/detailed/verified.json').is_file(),'请先完成屋面扩展版回读。')
        check(not(where/'delivery'/destination/'verified.json').exists(),'该版本已经完成。')
        k=delivered_keys(where)
    elif mode=='resume':
        check(where.is_dir()and not where.is_symlink()and not(where/'.delivered').exists(),'任务不存在或已完成。')
        k=members(args[1:]or load(where/'requested_buildings.json'))
        if (where/'requested_buildings.json').exists():check(load(where/'requested_buildings.json')==k,'原始楼号和顺序不可变化。')
    else:
        k=members(keys()if args[1:]==['all']and mode in ('full','offline')else args[1:]);check(not where.exists()and not jobfolder(tag).exists(),'运行名已使用，请换新名称。')
    path=jobfolder(tag)/('run_'+str(time.time_ns()))
    path.mkdir(parents=True,exist_ok=False)
    rec=dict(mode=mode,tag=tag,keys=k,continue_all=continue_all,created=datetime.datetime.now().isoformat(timespec='seconds'))
    (path/'request.json').write_text(json.dumps(rec))
    # Pass an argv vector to tmux. Only the local worker path and validated, alphanumeric identifiers.
    cmd=['tmux','new-session','-d','-s',session(tag),'-c',str(base),sys.executable,str(Path(__file__).resolve()),'_worker',tag,path.name]
    subprocess.run(cmd,check=True,capture_output=True)
    return '已启动 %s，共 %d 栋。使用 /lod3-status %s 查看进度。\n%s'%(tag,len(k),tag,path/'output.log')
def worker(args):
    check(len(args)==2 and re.fullmatch(r'run_[0-9]+',args[1]),'运行记录名无效。')
    tag=tagname(args[0]);path=jobfolder(tag)/args[1];rec=load(path/'request.json')
    check(rec['mode']in ['fresh','offline','resume','finish','full','detail','envelope']and rec['tag']==tag,'运行记录不符。')
    k=members(rec['keys']);code=99
    try:
        if rec['mode']in ('finish','detail','envelope'):
            check(k==delivered_keys(work(tag)),'补件楼号不符。')
            k=[]
        with (path/'output.log').open('xb')as log:
            code=subprocess.call([str(base/'agent'),rec['mode'],tag,*k],cwd=base,stdout=log,stderr=log)
            if code==0 and rec['mode']=='resume' and rec.get('continue_all'):
                code=subprocess.call([str(base/'agent'),'detail',tag],cwd=base,stdout=log,stderr=log)
            if code==0 and rec['mode']in ('resume','detail') and rec.get('continue_all'):
                code=subprocess.call([str(base/'agent'),'envelope',tag],cwd=base,stdout=log,stderr=log)
    finally:(path/'exit').write_text(str(code)+'\n')
    raise SystemExit(code)
def command(args):
    op,*rest=args
    if op=='_worker':return worker(rest)
    if op=='show':return query(rest)
    if op=='locations':return list_cases(rest)
    if op=='status':return progress(rest)
    if op=='launch':
        check(rest,'请指定运行方式。')
        return launch(rest[0],rest[1:])
    raise ValueError('不支持的指令。')
if __name__=='__main__':
    os.umask(0o077)
    try:print(command(sys.argv[1:]))
    except (ValueError,OSError,subprocess.CalledProcessError,KeyError) as e:
        print('无法执行。'+str(e),file=sys.stderr);sys.exit(2)
